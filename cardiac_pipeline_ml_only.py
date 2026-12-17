#!/usr/bin/env python3
"""
Wearable cardiac-risk ML training pipeline -- classical-ML version (no deep learning).

Implements the "Proposed Methodology" of the survey paper on SDDB-style records
(.dat/.hea/.atr/.ari):

  1) raw ECG load            2) band-pass 0.5-40 Hz denoising
  3) Pan-Tompkins R-peaks    4) clinical features (HRV, QRS, QT/QTc, PR, ST, T, morphology)
  5a) Branch A: XGBoost on clinical features
  5b) Branch B: tree model on waveform-derived features (median-beat template,
      spectral, Hjorth, beat-to-beat variability)  <- stands in for the 1D-CNN
  6) risk fusion (stacked logistic regression) -> single cardiac risk score

IMPROVED VERSION  (same labels, same cross-validation splits, same metrics as the original script)
  * The ORIGINAL pipeline (XGBoost on clinical features + ExtraTrees on waveform features + Platt fusion) is re-run as the
    baseline. Every new candidate is scored on exactly the same out-of-fold splits and rows, and a no-regression gate
    only lets a candidate replace the original if it does not lose on ROC-AUC, PR-AUC, best-F1 or Brier.
    Worst case the script keeps the original model.
  * FUSION FIX: the original fits a separate Platt calibration in every outer fold, so pooled out-of-fold scores
    from different folds sit on different scales (the fused AUC can end up BELOW its own branches). New fusion modes use
    one common scale: "logit_avg" (inner-CV weight, no per-fold calibration) and "avg" (plain mean).
  * NEW BASE LEARNERS (more regularised, generalise across patients better): shallow XGBoost, regularised ExtraTrees on
    the clinical features, regularised ExtraTrees on the waveform features; combined as plain probability averages
    (no inner CV needed, so they are cheap).
  * OPTIONAL (--try-new-features): reference-template features (every beat compared with the patient's own recent normal
    beat), ectopy-burden history and own-baseline deviations. They are only used if they pass the same gate.
  * Per-record feature cache (--cache) and parallel extraction (--jobs).
  * predict_with_package(pkg, views) scores new windows with the saved models.joblib.

Usage:
  python cardiac_pipeline_ml_improved.py --record-dir dataset --start-record 30 --end-record 52 --out results --jobs 2
  python cardiac_pipeline_ml_improved.py ... --try-new-features     # also test the new feature groups (slower)
  python cardiac_pipeline_ml_improved.py ... --no-baseline          # skip re-running the original (faster; no safety check)

LABELS
  default  ("ectopy_future"): window = 1 if >= K ventricular-ectopic beats (V/F/E in the
           .atr annotations) occur from the window start to H seconds after its end (--future-only: after only). Features use signal only.
  --vf-onset-sec S: window = 1 if the window ends within H seconds before VF onset (sample/fs).
"""
import argparse, json, os, warnings
from collections import deque
import numpy as np
import pandas as pd
import wfdb
from scipy.signal import butter, sosfiltfilt, find_peaks, welch
from scipy.ndimage import uniform_filter1d
from scipy.stats import skew, kurtosis
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
                             precision_recall_curve, roc_curve, f1_score)
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")
GATE_TOL = dict(pr_auc=0.005, best_f1=0.005, brier=0.01)     # no-regression tolerances; set all to 0.0 for a strict gate
BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ?")
ECTOPIC = set("VFE")


# ----------------------------------------------------------------------------- 1-2. LOAD + FILTER
def bandpass(x, fs, lo, hi, order=4):
    sos = butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="band", output="sos")
    return sosfiltfilt(sos, x)


def load_record(path):
    rec = wfdb.rdrecord(path)
    sig = rec.p_signal.astype(np.float64)               # (n, 2) in mV
    sig = np.nan_to_num(sig)
    clean = np.column_stack([bandpass(sig[:, k], rec.fs, 0.5, 40) for k in range(sig.shape[1])])
    return rec.fs, sig, clean


# ----------------------------------------------------------------------------- 3. PAN-TOMPKINS
def pan_tompkins(raw, clean, fs):
    """ECG -> bandpass(5-15) -> derivative -> squaring -> moving-window integration -> R peaks."""
    fs = int(round(fs))
    bp = bandpass(raw, fs, 5, 15)
    k = np.array([1, 2, 0, -2, -1]) * fs / 8.0
    der = np.convolve(bp, k, mode="same")
    mwi = uniform_filter1d(der ** 2, int(0.15 * fs))
    cand, _ = find_peaks(mwi, distance=int(0.2 * fs))
    h = mwi[cand]
    slope = np.abs(der)
    w = int(0.075 * fs)

    init = mwi[: int(5 * fs)]
    spki, npki = 0.25 * init.max(), 0.5 * init.mean()
    thr = npki + 0.25 * (spki - npki)
    acc, acc_slope, rr_hist = [], [], []
    for i, p in enumerate(cand):
        sl = slope[max(p - w, 0): p + w].max()
        if acc:
            # search-back for a missed beat
            if rr_hist and (p - acc[-1]) > 1.66 * np.mean(rr_hist[-8:]):
                m = (cand > acc[-1] + int(0.2 * fs)) & (cand < p)
                if m.any():
                    j = np.where(m)[0][np.argmax(h[m])]
                    if h[j] > 0.5 * thr:
                        acc.append(cand[j]); acc_slope.append(slope[max(cand[j] - w, 0): cand[j] + w].max())
                        rr_hist.append(acc[-1] - acc[-2]); spki = 0.25 * h[j] + 0.75 * spki
        if h[i] > thr:
            # T-wave discrimination
            if acc and (p - acc[-1]) < int(0.36 * fs) and sl < 0.5 * acc_slope[-1]:
                npki = 0.125 * h[i] + 0.875 * npki
            else:
                if acc:
                    rr_hist.append(p - acc[-1])
                acc.append(p); acc_slope.append(sl)
                spki = 0.125 * h[i] + 0.875 * spki
        else:
            npki = 0.125 * h[i] + 0.875 * npki
        thr = npki + 0.25 * (spki - npki)

    # refine to true R on the 0.5-40 Hz ECG
    r = []
    for p in acc:
        a, b = max(p - int(0.12 * fs), 0), min(p + int(0.04 * fs), len(clean))  # MWI lags the R
        r.append(a + int(np.argmax(np.abs(clean[a:b] - np.median(clean[a:b])))))
    r = np.unique(np.array(r, dtype=int))
    keep = np.concatenate([[True], np.diff(r) > int(0.2 * fs)])
    return r[keep]


def evaluate_detector(peaks, ann, fs, tol=0.15):
    ref = np.array([s for s, c in zip(ann.sample, ann.symbol) if c in BEAT_SYMBOLS])
    tp = 0
    j = 0
    for s in ref:
        k = np.searchsorted(peaks, s)
        near = [peaks[x] for x in (k - 1, k) if 0 <= x < len(peaks)]
        if near and min(abs(n - s) for n in near) <= tol * fs:
            tp += 1
    fn, fp = len(ref) - tp, max(len(peaks) - tp, 0)
    return dict(ref_beats=int(len(ref)), detected=int(len(peaks)), sensitivity=tp / len(ref),
                ppv=tp / max(len(peaks), 1), FN=int(fn), FP=int(fp))


# ----------------------------------------------------------------------------- 4. CLINICAL FEATURES
def hrv_features(rr):
    """rr in seconds."""
    f = {}
    d = np.diff(rr)
    f["hr_mean"] = 60 / rr.mean()
    f["hr_std"] = np.std(60 / rr)
    f["rr_mean"] = rr.mean()
    f["rr_std"] = rr.std()
    f["sdnn"] = rr.std(ddof=1) if len(rr) > 1 else np.nan
    f["rmssd"] = np.sqrt(np.mean(d ** 2)) if len(d) else np.nan
    f["pnn50"] = 100 * np.mean(np.abs(d) > 0.05) if len(d) else np.nan
    f["sd1"] = np.std(d) / np.sqrt(2) if len(d) > 1 else np.nan
    f["sd2"] = np.sqrt(max(2 * rr.std() ** 2 - 0.5 * np.std(d) ** 2, 0)) if len(d) > 1 else np.nan
    med = np.median(rr)
    f["premature_frac"] = np.mean(rr < 0.80 * med)                  # early beats (PAC/PVC-like)
    f["pause_frac"] = np.mean(rr > 1.20 * med)                      # compensatory pauses
    f["rr_max_min_ratio"] = rr.max() / rr.min()
    f["rr_cv"] = rr.std() / rr.mean()
    return f


def delineate(tpl, fs, pre, rr_mean):
    """QRS/P/T/ST delineation on a (median) beat template, R at index `pre`."""
    out = {k: np.nan for k in ["qrs_ms", "qt_ms", "qtc_ms", "pr_ms", "st_dev", "st_slope", "t_amp",
                               "t_width_ms", "t_polarity", "t_sym", "p_amp", "r_amp", "s_amp", "q_amp",
                               "rs_ratio", "qrs_area", "qrs_peaks", "qrs_polarity"]}
    n = len(tpl)
    x = uniform_filter1d(tpl, 3)
    base = np.median(x[pre - int(0.08 * fs): pre - int(0.04 * fs)])
    x = x - base
    lo, hi = pre - int(0.04 * fs), pre + int(0.04 * fs)
    sign = 1.0 if abs(x[lo:hi].max()) >= abs(x[lo:hi].min()) else -1.0
    x = sign * x
    out["qrs_polarity"] = sign
    d = np.gradient(x)
    dmax = np.abs(d[pre - int(0.06 * fs): pre + int(0.06 * fs)]).max()
    if dmax <= 0:
        return out
    thr = 0.12 * dmax
    i = pre
    while i > pre - int(0.12 * fs) and (abs(d[i]) > thr or i > pre - int(0.02 * fs)):
        i -= 1
    j = pre
    while j < min(pre + int(0.14 * fs), n - 1) and (abs(d[j]) > thr or j < pre + int(0.02 * fs)):
        j += 1
    qrs_on, qrs_off = i, j
    out["qrs_ms"] = (qrs_off - qrs_on) / fs * 1000
    seg = x[qrs_on:qrs_off + 1]
    out["r_amp"] = x[pre]
    out["q_amp"] = min(x[qrs_on:pre + 1].min(), 0)
    out["s_amp"] = min(x[pre:qrs_off + 1].min(), 0)
    out["rs_ratio"] = x[pre] / (abs(out["s_amp"]) + 1e-3)
    out["qrs_area"] = np.trapezoid(np.abs(seg)) / fs
    prom = 0.05 * max(abs(x[pre]), 1e-3)
    out["qrs_peaks"] = len(find_peaks(seg, prominence=prom)[0]) + len(find_peaks(-seg, prominence=prom)[0])

    # ST segment
    a, b = qrs_off + int(0.06 * fs), qrs_off + int(0.08 * fs)
    if b < n:
        out["st_dev"] = sign * x[a]                           # mV, signed vs baseline (original polarity)
        out["st_slope"] = sign * (x[b] - x[qrs_off]) / (0.08 * fs / fs)
    # T wave
    ts, te = qrs_off + int(0.05 * fs), min(pre + int(0.50 * fs), n - 1)
    if te - ts > int(0.08 * fs):
        xs = uniform_filter1d(x, 7)
        tp = ts + int(np.argmax(np.abs(xs[ts:te])))
        tamp = xs[tp]
        out["t_amp"], out["t_polarity"] = sign * tamp, float(np.sign(tamp) * sign)
        half = 0.5 * abs(tamp)
        l = tp
        while l > ts and abs(xs[l]) > half and np.sign(xs[l]) == np.sign(tamp):
            l -= 1
        r_ = tp
        while r_ < te and abs(xs[r_]) > half and np.sign(xs[r_]) == np.sign(tamp):
            r_ += 1
        out["t_width_ms"] = (r_ - l) / fs * 1000
        dd = np.gradient(xs)
        w2 = slice(tp, min(tp + int(0.12 * fs), n - 1))
        if w2.stop - w2.start > 2:
            k = tp + int(np.argmax(-np.sign(tamp) * dd[w2]))
            if abs(dd[k]) > 1e-6:
                tend = k + (xs[k]) / (-dd[k])             # tangent intersection with baseline
                if tp < tend < tp + 0.25 * fs:
                    out["qt_ms"] = (tend - qrs_on) / fs * 1000
                    out["qtc_ms"] = out["qt_ms"] / np.sqrt(rr_mean)          # Bazett (eq. 5)
        lft = np.abs(xs[qrs_off:tp]).sum()
        rgt = np.abs(xs[tp:min(tp + (tp - qrs_off), n)]).sum()
        out["t_sym"] = lft / (rgt + 1e-6)
    # P wave / PR
    pa, pb = pre - int(0.30 * fs), qrs_on - int(0.02 * fs)
    if pa >= 0 and pb - pa > int(0.04 * fs):
        xs = uniform_filter1d(x, 5)
        pp = pa + int(np.argmax(np.abs(xs[pa:pb])))
        pamp = xs[pp]
        out["p_amp"] = sign * pamp
        k = pp
        while k > pa and abs(xs[k]) > 0.15 * abs(pamp):
            k -= 1
        out["pr_ms"] = (qrs_on - k) / fs * 1000
    return out


PRE_S, POST_S = 0.30, 0.50


def _z(a):
    a = np.asarray(a, float)
    return (a - a.mean(axis=-1, keepdims=True)) / (a.std(axis=-1, keepdims=True) + 1e-9)


def _res48(beats):
    L = beats.shape[1]
    pos = np.linspace(0, L - 1, 48)
    i0 = np.floor(pos).astype(int); i1 = np.minimum(i0 + 1, L - 1); w = pos - i0
    return beats[:, i0] * (1 - w) + beats[:, i1] * w


def extract_window(clean, r_idx, fs, t0, t1, nbeats_min=15, ref=None):
    """Features for window [t0,t1) samples. Returns (clinical dict, waveform dict) or None."""
    r = r_idx[(r_idx >= t0) & (r_idx < t1)]
    if len(r) < nbeats_min:
        return None
    rr = np.diff(r) / fs
    rr_ok = rr[(rr > 0.25) & (rr < 2.5)]
    if len(rr_ok) < nbeats_min - 2:
        return None
    pre, post = int(PRE_S * fs), int(POST_S * fs)
    r = r[(r - pre >= 0) & (r + post < len(clean))]
    clin, wave = hrv_features(rr_ok), {}
    clin["n_beats"] = len(r)
    sqis = []
    for ch in range(clean.shape[1]):
        beats = np.stack([clean[x - pre: x + post, ch] for x in r])
        tpl = np.median(beats, axis=0)
        corr = np.array([np.corrcoef(b, tpl)[0, 1] for b in beats])
        corr = np.nan_to_num(corr)
        sqis.append(corr)
        feats = delineate(tpl, fs, pre, rr_ok.mean())
        for k, v in feats.items():
            clin[f"l{ch}_{k}"] = v
        clin[f"l{ch}_corr_mean"] = corr.mean()
        clin[f"l{ch}_corr_min"] = corr.min()
        clin[f"l{ch}_morph_outlier_frac"] = np.mean(corr < 0.90)     # ectopic/aberrant beats
        ramp = np.ptp(beats[:, pre - 5: pre + 5], axis=1)
        clin[f"l{ch}_ramp_cv"] = ramp.std() / (ramp.mean() + 1e-6)

        # ---- NEW: compare every beat with the patient's own recent NORMAL template (not just this window's median)
        if ref is not None:
            b48, t48 = _z(_res48(beats)), _z(_res48(tpl[None, :]))[0]
            hist = ref[ch]
            if len(hist) >= 10:
                rt = _z(np.median(np.stack(hist), axis=0))
                cr = b48 @ rt / 48.0
                outl = cr < 0.90
                run = best = 0
                for v in outl:
                    run = run + 1 if v else 0
                    best = max(best, run)
                clin[f"l{ch}_ref_corr_mean"], clin[f"l{ch}_ref_corr_min"] = float(cr.mean()), float(cr.min())
                clin[f"l{ch}_ref_out_frac"], clin[f"l{ch}_ref_out_run"] = float(outl.mean()), float(best)
                clin[f"l{ch}_tpl_ref_corr"] = float(t48 @ rt / 48.0)
            if float(np.mean(corr < 0.90)) < 0.30 or len(hist) < 5:     # only "mostly normal" windows update the reference
                hist.append(t48)

        # ---- waveform branch (Branch B) features
        res = np.interp(np.linspace(0, len(tpl) - 1, 48), np.arange(len(tpl)), tpl)
        for k, v in enumerate(res):
            wave[f"l{ch}_tpl{k:02d}"] = v
        sd = beats.std(axis=0)
        for k, v in enumerate(np.interp(np.linspace(0, len(sd) - 1, 16), np.arange(len(sd)), sd)):
            wave[f"l{ch}_tplsd{k:02d}"] = v
        seg = clean[t0:t1, ch]
        f_, p_ = welch(seg, fs, nperseg=4 * fs)
        tot = p_[(f_ >= 0.5) & (f_ <= 40)].sum() + 1e-12
        for lo_, hi_ in [(0.5, 3), (3, 8), (8, 15), (15, 25), (25, 40)]:
            wave[f"l{ch}_bp_{lo_}_{hi_}"] = p_[(f_ >= lo_) & (f_ < hi_)].sum() / tot
        pn = p_[(f_ >= 0.5) & (f_ <= 40)] / tot
        wave[f"l{ch}_spec_entropy"] = -(pn * np.log(pn + 1e-12)).sum()
        wave[f"l{ch}_skew"], wave[f"l{ch}_kurt"] = skew(seg), kurtosis(seg)
        d1, d2 = np.diff(seg), np.diff(seg, 2)
        wave[f"l{ch}_hj_act"] = seg.var()
        wave[f"l{ch}_hj_mob"] = np.sqrt(d1.var() / (seg.var() + 1e-12))
        wave[f"l{ch}_hj_cmp"] = np.sqrt(d2.var() / (d1.var() + 1e-12)) / (wave[f"l{ch}_hj_mob"] + 1e-12)
    corr_all = np.mean(sqis, axis=0)
    clin["sqi"] = float(np.mean(corr_all > 0.8))
    return clin, wave


def build_features(clean, r_idx, fs, win_s=60):
    W = int(win_s * fs)
    rows_c, rows_w, meta = [], [], []
    ref = {ch: deque(maxlen=30) for ch in range(clean.shape[1])}      # per-record reference templates (causal)
    for w, t0 in enumerate(range(0, len(clean) - W + 1, W)):
        out = extract_window(clean, r_idx, fs, t0, t0 + W, ref=ref)
        if out is None:
            continue
        rows_c.append(out[0]); rows_w.append(out[1]); meta.append((w, t0 / fs, (t0 + W) / fs))
    meta = pd.DataFrame(meta, columns=["win", "t_start", "t_end"])
    return meta, pd.DataFrame(rows_c), pd.DataFrame(rows_w)


# ----------------------------------------------------------------------------- LABELS
def make_labels(meta, ann, fs, horizon_s, k_events, vf_onset_sec=None, include_current=True):
    if vf_onset_sec is not None:
        return ((meta.t_end >= vf_onset_sec - horizon_s) & (meta.t_end <= vf_onset_sec)).astype(int).values, np.zeros(len(meta))
    ect = np.array([s for s, c in zip(ann.sample, ann.symbol) if c in ECTOPIC]) / fs
    cnt_future = np.array([((ect > (ts if include_current else te)) & (ect <= te + horizon_s)).sum()
                           for ts, te in zip(meta.t_start, meta.t_end)])
    cnt_now = np.array([((ect >= ts) & (ect < te)).sum() for ts, te in zip(meta.t_start, meta.t_end)])
    return (cnt_future >= k_events).astype(int), cnt_now


# ----------------------------------------------------------------------------- MODELS / FUSION
def make_branch_a(pos_w):
    return XGBClassifier(n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.7, min_child_weight=3, reg_lambda=2.0,
                         scale_pos_weight=pos_w, eval_metric="logloss", n_jobs=4, random_state=0)


def make_branch_b():
    return make_pipeline(SimpleImputer(strategy="median"),
                         ExtraTreesClassifier(n_estimators=300, min_samples_leaf=3, max_features="sqrt",
                                              class_weight="balanced_subsample", n_jobs=4, random_state=0))


CTX_COLS = ["hr_mean", "sdnn", "rmssd", "premature_frac", "pause_frac", "rr_cv", "l0_morph_outlier_frac",
            "l1_morph_outlier_frac", "l0_qrs_ms", "l0_qtc_ms", "l0_st_dev", "l0_corr_mean"]


def add_context(CF, k=5):
    """Causal (past-only) rolling context: mean of last k windows and deviation from the previous-k baseline."""
    out = CF.copy()
    for c in CTX_COLS:
        if c in CF:
            roll = CF[c].rolling(k, min_periods=1).mean()
            out[c + "_r5"] = roll
            out[c + "_d"] = CF[c] - CF[c].shift(1).rolling(k, min_periods=1).mean()
    return out


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


class RiskFusion:
    """Risk fusion: z = w*logit(pA) + (1-w)*logit(pB), w in [0,1] chosen on out-of-fold scores (AUC),
    then monotone Platt calibration (slope forced > 0) -> single cardiac risk score in [0,1]."""
    def fit(self, pa, pb, y):
        la, lb = logit(pa), logit(pb)
        grid = np.linspace(0, 1, 11)
        aucs = [roc_auc_score(y, w * la + (1 - w) * lb) for w in grid]
        self.w = float(grid[int(np.argmax(aucs))])
        z = (self.w * la + (1 - self.w) * lb).reshape(-1, 1)
        lr = LogisticRegression(C=1.0).fit(z, y)
        self.a, self.b = (float(lr.coef_[0, 0]), float(lr.intercept_[0])) if lr.coef_[0, 0] > 0 else (1.0, 0.0)
        return self

    def predict(self, pa, pb):
        z = self.w * logit(pa) + (1 - self.w) * logit(pb)
        return 1 / (1 + np.exp(-(self.a * z + self.b)))


BURDEN_COLS = ["l0_morph_outlier_frac", "l1_morph_outlier_frac", "l0_ref_out_frac", "l1_ref_out_frac",
               "premature_frac", "pause_frac", "l0_ref_out_run", "l1_ref_out_run"]
REL_CF = ["hr_mean", "sdnn", "rmssd", "rr_cv", "l0_qrs_ms", "l0_qtc_ms", "l0_st_dev", "l0_t_amp", "l0_corr_mean",
          "l1_corr_mean", "l0_r_amp", "l0_pr_ms", "l0_qrs_area", "l0_ref_corr_mean", "l1_ref_corr_mean",
          "l0_tpl_ref_corr", "l1_tpl_ref_corr"]
WAVE_REL_KEYS = ("_bp_", "spec_entropy", "_skew", "_kurt", "_hj_", "_tplsd")


def add_context_plus(CF, WF, lag=45, win=180):
    """NEW causal (past-only) features, computed inside ONE record: ectopy-burden history and deviations from the
    patient's own short-term (previous 60 windows) and long-term (windows t-lag-win .. t-lag) baselines."""
    ca, wa = {}, {}
    for c in BURDEN_COLS:
        if c in CF:
            sr = CF[c]
            for k in (5, 15, 60):
                ca[f"{c}_m{k}"] = sr.rolling(k, min_periods=1).mean()
            ca[f"{c}_mx15"] = sr.rolling(15, min_periods=1).max()
    flag = ((CF["premature_frac"] > 0.10).to_numpy() |
            ((CF["l0_ref_out_frac"] > 0.10).to_numpy() if "l0_ref_out_frac" in CF else False) |
            (CF["l0_morph_outlier_frac"] > 0.10).to_numpy())
    idx = np.arange(len(CF))
    last = np.maximum.accumulate(np.where(flag, idx, -1))
    ca["windows_since_ectopy"] = np.where(last >= 0, np.minimum(idx - last, 200), 200).astype(float)
    for c in REL_CF:
        if c in CF:
            sr = CF[c]
            ca["rel_" + c] = sr - sr.shift(1).rolling(60, min_periods=10).median()
            ca["lrel_" + c] = sr - sr.shift(lag).rolling(win, min_periods=20).median()
    for c in [c for c in WF.columns if any(k in c for k in WAVE_REL_KEYS)]:
        sr = WF[c]
        wa["wrel_" + c] = sr - sr.shift(1).rolling(60, min_periods=10).median()
        wa["wlrel_" + c] = sr - sr.shift(lag).rolling(win, min_periods=20).median()
    return (pd.concat([CF, pd.DataFrame(ca, index=CF.index)], axis=1),
            pd.concat([WF, pd.DataFrame(wa, index=WF.index)], axis=1))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


class RiskFusion2:
    """Fusion with a COMMON scale across folds.  mode: 'platt' (original RiskFusion), 'logit_avg', 'avg'."""
    def __init__(self, mode="logit_avg"):
        self.mode = mode

    def fit(self, pa, pb, y):
        if self.mode == "platt":
            self.base = RiskFusion().fit(pa, pb, y); self.w = self.base.w
        elif self.mode == "logit_avg":
            la, lb = logit(pa), logit(pb)
            grid = np.linspace(0, 1, 11)
            self.w = float(grid[int(np.argmax([roc_auc_score(y, w * la + (1 - w) * lb) for w in grid]))])
        else:
            self.w = 0.5
        return self

    def predict(self, pa, pb):
        if self.mode == "platt":
            return self.base.predict(pa, pb)
        if self.mode == "logit_avg":
            return sigmoid(self.w * logit(pa) + (1 - self.w) * logit(pb))
        return (pa + pb) / 2


FUSION_MODES = ("platt", "logit_avg", "avg")


def nested_group_cv2(XA, XB, y, groups, k_outer=8, k_inner=4):
    """Identical splits / skip rules / base models to nested_group_cv, but returns one fused vector per fusion mode."""
    n = len(y)
    pa, pb = np.full(n, np.nan), np.full(n, np.nan)
    pf = {m: np.full(n, np.nan) for m in FUSION_MODES}
    outer = GroupKFold(n_splits=min(k_outer, len(np.unique(groups))))
    for fold, (tr, te) in enumerate(outer.split(XA, y, groups)):
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            print(f"  skipping outer fold {fold} (one class)")
            continue
        ia, ib, iy = [], [], []
        inner = GroupKFold(n_splits=min(k_inner, len(np.unique(groups[tr]))))
        for itr_l, ite_l in inner.split(XA.iloc[tr], y[tr], groups[tr]):
            itr, ite = tr[itr_l], tr[ite_l]
            if len(np.unique(y[itr])) < 2 or len(np.unique(y[ite])) < 2:
                continue
            _, _, a_, b_ = fit_predict_branches(XA, XB, y, itr, ite)
            ia.append(a_); ib.append(b_); iy.append(y[ite])
        if not ia:
            continue
        ia, ib, iy = np.concatenate(ia), np.concatenate(ib), np.concatenate(iy)
        if len(np.unique(iy)) < 2:
            continue
        _, _, a_te, b_te = fit_predict_branches(XA, XB, y, tr, te)
        pa[te], pb[te] = a_te, b_te
        for m in FUSION_MODES:
            pf[m][te] = RiskFusion2(m).fit(ia, ib, iy).predict(a_te, b_te)
        print(f"  fold {fold + 1} done (test windows={len(te)}, positives={int(y[te].sum())})", flush=True)
    return pa, pb, pf


def purged_blocks(times, idx, k, gap):
    idx = np.sort(idx)
    for chunk in np.array_split(idx, k):
        if len(chunk) == 0:
            continue
        vmin, vmax = times[chunk].min(), times[chunk].max()
        tr = idx[(times[idx] < vmin - gap) | (times[idx] > vmax + gap)]
        yield tr, chunk


def fit_predict_branches(XA, XB, y, tr, te):
    pos_w = max((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1), 1)
    a = make_branch_a(pos_w).fit(XA.iloc[tr], y[tr])
    b = make_branch_b().fit(XB.iloc[tr], y[tr])
    return a, b, a.predict_proba(XA.iloc[te])[:, 1], b.predict_proba(XB.iloc[te])[:, 1]

def nested_group_cv(XA, XB, y, groups, k_outer=8, k_inner=4):
    """
    Group-based nested CV.
    All windows from one ECG record remain in the same fold.
    """

    n = len(y)

    pa = np.full(n, np.nan)
    pb = np.full(n, np.nan)
    pf = np.full(n, np.nan)

    outer = GroupKFold(n_splits=min(k_outer, len(np.unique(groups))))

    for fold, (tr, te) in enumerate(
        outer.split(XA, y, groups)
    ):

        if len(np.unique(y[tr])) < 2:
            continue

        if len(np.unique(y[te])) < 2:
            print(f"Skipping outer fold {fold}: test has one class")
            continue

        print(
            f"\nOuter fold {fold + 1}: "
            f"train={len(tr)}, test={len(te)}"
        )

        # Inner OOF predictions for fusion training
        ia, ib, iy = [], [], []

        inner = GroupKFold(
            n_splits=min(k_inner, len(np.unique(groups[tr])))
        )

        for itr_local, ite_local in inner.split(
            XA.iloc[tr], y[tr], groups[tr]
        ):

            itr = tr[itr_local]
            ite = tr[ite_local]

            if len(np.unique(y[itr])) < 2:
                continue

            if len(np.unique(y[ite])) < 2:
                continue

            _, _, a_pred, b_pred = fit_predict_branches(
                XA, XB, y, itr, ite
            )

            ia.append(a_pred)
            ib.append(b_pred)
            iy.append(y[ite])

        if not ia:
            print("Skipping fold: insufficient inner predictions")
            continue

        ia = np.concatenate(ia)
        ib = np.concatenate(ib)
        iy = np.concatenate(iy)

        if len(np.unique(iy)) < 2:
            continue

        # Train fusion model using inner OOF predictions
        fusion = RiskFusion().fit(ia, ib, iy)

        # Train branches on complete outer training set
        _, _, a_te, b_te = fit_predict_branches(
            XA, XB, y, tr, te
        )

        pa[te] = a_te
        pb[te] = b_te
        pf[te] = fusion.predict(a_te, b_te)

        print(
            f"Completed fold {fold + 1}: "
            f"test positives={int(y[te].sum())}"
        )

    return pa, pb, pf


def nested_blocked_cv(XA, XB, y, times, gap, k_outer=8, k_inner=4):
    n = len(y)
    pa, pb, pf = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    for tr, te in purged_blocks(times, np.arange(n), k_outer, gap):
        if y[tr].sum() < 3 or y[te].size == 0:
            continue
        # inner OOF -> meta learner
        ia, ib, iy = [], [], []
        for itr, ite in purged_blocks(times, tr, k_inner, gap):
            if y[itr].sum() < 2:
                continue
            _, _, a_, b_ = fit_predict_branches(XA, XB, y, itr, ite)
            ia.append(a_); ib.append(b_); iy.append(y[ite])
        ia, ib, iy = map(np.concatenate, (ia, ib, iy))
        fuse = RiskFusion().fit(ia, ib, iy)
        _, _, a_te, b_te = fit_predict_branches(XA, XB, y, tr, te)
        pa[te], pb[te] = a_te, b_te
        pf[te] = fuse.predict(a_te, b_te)
        print(f"  outer fold done: train={len(tr)} test={len(te)} test_pos={int(y[te].sum())}")
    return pa, pb, pf


def metrics(y, p, name):
    m = ~np.isnan(p)
    yy, pp = y[m], p[m]
    prec, rec, th = precision_recall_curve(yy, pp)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    best = int(np.nanargmax(f1[:-1]))
    return dict(model=name, roc_auc=roc_auc_score(yy, pp), pr_auc=average_precision_score(yy, pp),
                brier=brier_score_loss(yy, np.clip(pp, 0, 1)), best_f1=float(f1[best]),
                thr_at_best_f1=float(th[best]), precision=float(prec[best]), recall=float(rec[best]),
                prevalence=float(yy.mean()))


# ----------------------------------------------------------------------------- MAIN
def process_record(rec_id, args):
    """Load + features + labels for ONE record (cached on disk). Returns a dict (or {'error': ...})."""
    path = os.path.join(args.record_dir, str(rec_id))
    cache = os.path.join(args.cache, f"rec{rec_id}_w{args.win}_v2.pkl") if args.cache else None
    try:
        ann = wfdb.rdann(path, args.ann)
        if cache and os.path.exists(cache):
            meta, CF, WF, det, fs = pd.read_pickle(cache)
        else:
            fs, raw, clean = load_record(path)
            r_idx = pan_tompkins(raw[:, 0], clean[:, 0], fs)
            det = evaluate_detector(r_idx, ann, fs)
            meta, CF, WF = build_features(clean, r_idx, fs, args.win)
            del raw, clean
            if cache:
                os.makedirs(args.cache, exist_ok=True)
                pd.to_pickle((meta, CF, WF, det, fs), cache)
        if len(meta) == 0:
            return dict(rec=str(rec_id), error="no valid windows")
        y, cnt_now = make_labels(meta, ann, fs, args.horizon, args.k_events, None, not args.future_only)
        meta = meta.copy(); meta["record"] = str(rec_id); meta["ectopic_in_window"] = cnt_now
        return dict(rec=str(rec_id), meta=meta, CF=CF.copy(), WF=WF.copy(), y=y, det=det)
    except Exception as e:                                   # noqa: BLE001
        return dict(rec=str(rec_id), error=str(e))


def build_sets(CF, WF, groups, with_plus=False):
    """orig   : exactly the original script's clinical features (+ its context columns) and waveform features.
       plus   : (only with --try-new-features) orig + new causal features (reference-template, burden history,
                own-baseline deviations) for the clinical and the waveform branch."""
    p0, p1, pw = [], [], []
    new_cols = [c for c in CF.columns if "_ref_" in c]            # reference-template features are NEW -> not in 'orig'
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        cf_full = CF.iloc[idx].reset_index(drop=True)
        cf = add_context(cf_full.drop(columns=new_cols)).copy()   # == the original script's clinical features
        cf.index = idx; p0.append(cf)
        if with_plus:
            cfp, wfp = add_context_plus(add_context(cf_full), WF.iloc[idx].reset_index(drop=True))
            cfp, wfp = cfp.copy(), wfp.copy(); cfp.index = idx; wfp.index = idx; p1.append(cfp); pw.append(wfp)
    cat = lambda lst: pd.concat(lst).sort_index().astype(float)
    clean_ = lambda d: d.replace([np.inf, -np.inf], np.nan)
    return (cat(p0), clean_(cat(p1)), clean_(cat(pw))) if with_plus else (cat(p0), None, None)


# ----------------------------------------------------------------------------- NEW base learners (more regularised)
def make_xgb_shallow(pos_w):
    return XGBClassifier(n_estimators=250, max_depth=2, learning_rate=0.05, subsample=0.7, colsample_bytree=0.5,
                         min_child_weight=10, reg_lambda=10.0, scale_pos_weight=pos_w, eval_metric="logloss",
                         n_jobs=4, random_state=0)


def make_et_reg(trees=300):
    return make_pipeline(SimpleImputer(strategy="median"),
                         ExtraTreesClassifier(n_estimators=trees, min_samples_leaf=10, max_features=0.3,
                                              class_weight="balanced_subsample", n_jobs=4, random_state=0))


#   name        view    factory (receives positive-class weight)
SPECS = {
    "A_xgb":     ("clin", lambda pw: make_branch_a(pw)),        # original clinical branch
    "B_et":      ("wave", lambda pw: make_branch_b()),          # original waveform branch
    "A_xgb_sh":  ("clin", make_xgb_shallow),
    "A_et_reg":  ("clin", lambda pw: make_et_reg()),
    "B_et_reg":  ("wave", lambda pw: make_et_reg()),
    "A_xgb_sh+": ("clin+", make_xgb_shallow),                   # '+' = with the new features (opt-in)
    "A_et_reg+": ("clin+", lambda pw: make_et_reg()),
    "B_et_reg+": ("wave+", lambda pw: make_et_reg()),
}
ENSEMBLES = {                                                    # plain probability averages (one common scale)
    "E2 mean(A_xgb_sh, B_et_reg)": ["A_xgb_sh", "B_et_reg"],
    "E3 mean(A_xgb_sh, A_et_reg, B_et_reg)": ["A_xgb_sh", "A_et_reg", "B_et_reg"],
    "E4 mean(all 5 base models)": ["A_xgb", "B_et", "A_xgb_sh", "A_et_reg", "B_et_reg"],
    "E5 mean(A_xgb_sh+, A_et_reg+, B_et_reg+)": ["A_xgb_sh+", "A_et_reg+", "B_et_reg+"],
    "E6 mean(A_xgb_sh, A_et_reg, B_et_reg, A_xgb_sh+, A_et_reg+, B_et_reg+)":
        ["A_xgb_sh", "A_et_reg", "B_et_reg", "A_xgb_sh+", "A_et_reg+", "B_et_reg+"],
}


def cv_models(views, y, groups, names, k_outer=8):
    """Out-of-fold predictions of several base models on the SAME outer GroupKFold splits (and skip rule) as the
    original script. No inner CV is needed because the ensembles are plain averages."""
    out = {n: np.full(len(y), np.nan) for n in names}
    outer = GroupKFold(n_splits=min(k_outer, len(np.unique(groups))))
    for fold, (tr, te) in enumerate(outer.split(views["clin"], y, groups)):
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        pw = max((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1), 1)
        for n in names:
            view, make = SPECS[n]
            X = views[view]
            out[n][te] = make(pw).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
        print(f"  fold {fold + 1} done ({len(names)} models)", flush=True)
    return out


def predict_with_package(pkg, views):
    """Score new windows with a saved package. views = {'clin': context-augmented clinical df, 'wave': waveform df,
    ('clin+', 'wave+' if the package uses the new features)}. Returns risk in [0, 1]."""
    if pkg["kind"] == "fused_branches":
        pa = pkg["models"]["A_xgb"].predict_proba(views["clin"][pkg["model_cols"]["A_xgb"]])[:, 1]
        pb = pkg["models"]["B_et"].predict_proba(views["wave"][pkg["model_cols"]["B_et"]])[:, 1]
        return pkg["fusion"].predict(pa, pb)
    ps = [m.predict_proba(views[pkg["views"][n]][pkg["model_cols"][n]])[:, 1] for n, m in pkg["models"].items()]
    return np.mean(ps, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record-dir", default=".", help="Directory containing WFDB records")
    ap.add_argument("--start-record", type=int, default=30)
    ap.add_argument("--end-record", type=int, default=52)
    ap.add_argument("--out", default="new_outputs")
    ap.add_argument("--ann", default="atr")
    ap.add_argument("--win", type=int, default=60)
    ap.add_argument("--horizon", type=int, default=300)
    ap.add_argument("--k-events", type=int, default=3)
    ap.add_argument("--future-only", action="store_true")
    ap.add_argument("--try-new-features", action="store_true",
                    help="also test the NEW feature groups (reference-template / burden / own-baseline deviations); slower")
    ap.add_argument("--no-baseline", action="store_true",
                    help="skip re-running the original pipeline (faster, but then there is no 'never worse than original' check)")
    ap.add_argument("--jobs", type=int, default=1, help="parallel workers for feature extraction (each loads a whole record; 2 is safe)")
    ap.add_argument("--cache", default=None, help="folder for per-record feature cache (default: <out>/cache)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    args.cache = args.cache or os.path.join(args.out, "cache")

    print("\n========== MULTI-RECORD ECG TRAINING (improved) ==========")
    ids = list(range(args.start_record, args.end_record + 1))
    if args.jobs > 1:
        from joblib import Parallel, delayed
        outs = Parallel(n_jobs=args.jobs)(delayed(process_record)(i, args) for i in ids)
    else:
        outs = []
        for i in ids:
            print(f"Processing ECG record {i} ...", flush=True)
            outs.append(process_record(i, args))
    all_meta, all_CF, all_WF, all_labels, all_groups, detector_results = [], [], [], [], [], {}
    for o in outs:
        if "error" in o:
            print(f"  record {o['rec']}: skipped ({o['error']})"); continue
        detector_results[o["rec"]] = o["det"]
        all_meta.append(o["meta"]); all_CF.append(o["CF"]); all_WF.append(o["WF"]); all_labels.append(o["y"])
        all_groups.append(np.full(len(o["y"]), o["rec"]))
        print(f"  record {o['rec']}: windows={len(o['y'])}, positive={int(o['y'].sum())}, "
              f"R-peak sens={o['det']['sensitivity']:.3f} ppv={o['det']['ppv']:.3f}")
    if not all_meta:
        raise RuntimeError("No ECG records were successfully processed.")
    meta = pd.concat(all_meta, ignore_index=True)
    CF = pd.concat(all_CF, ignore_index=True)
    WF = pd.concat(all_WF, ignore_index=True)
    y = np.concatenate(all_labels)
    groups = np.concatenate(all_groups)
    print("\n========== COMBINED DATASET ==========")
    print("Total records:", len(np.unique(groups)), "| windows:", len(y), "| positive:", int(y.sum()), "| negative:", int(len(y) - y.sum()))
    if len(np.unique(y)) < 2:
        raise RuntimeError("Combined dataset must contain both classes.")
    pd.to_pickle((meta, CF, WF, y, groups), os.path.join(args.out, "combined_features.pkl"))

    CFx0, CFx1, WFx1 = build_sets(CF, WF, groups, with_plus=args.try_new_features)
    views = {"clin": CFx0, "wave": WF}
    if args.try_new_features:
        views["clin+"], views["wave+"] = CFx1, WFx1
    print(f"Feature sets: orig = {CFx0.shape[1]} clinical + {WF.shape[1]} waveform" +
          (f" | new = {CFx1.shape[1]} clinical + {WFx1.shape[1]} waveform" if args.try_new_features else ""))

    P = {}                                                    # out-of-fold probabilities of every base model
    print("\n========== TRAINING ML MODELS (group CV, identical splits for every candidate) ==========")
    fused = {}
    if not args.no_baseline:
        print("\n--- ORIGINAL pipeline (XGBoost clinical + ExtraTrees waveform, Platt fusion) ---", flush=True)
        pa, pb, pf0 = nested_group_cv2(CFx0, WF, y, groups, k_outer=8, k_inner=4)
        P["A_xgb"], P["B_et"] = pa, pb
        fused = {f"ORIGINAL Fused (platt)": pf0["platt"], "orig Fused (logit_avg)": pf0["logit_avg"], "orig Fused (avg)": pf0["avg"]}
    todo = [n for n in SPECS if n not in P and (args.try_new_features or not n.endswith("+"))
            and (n in {m for e in ENSEMBLES.values() for m in e} or n in ("A_xgb", "B_et"))]
    todo = [n for n in todo if args.try_new_features or n in ("A_xgb", "B_et", "A_xgb_sh", "A_et_reg", "B_et_reg")]
    print(f"\n--- new base learners: {todo} ---", flush=True)
    P.update(cv_models(views, y, groups, todo, k_outer=8))
    for ename, members in ENSEMBLES.items():
        if all(m in P for m in members):
            fused[ename] = np.mean([P[m] for m in members], axis=0)

    # ------------------------------------------------------------------ metrics on rows every candidate has predictions for
    common = np.ones(len(y), bool)
    for v in list(P.values()) + list(fused.values()):
        common &= ~np.isnan(v)
    if common.sum() == 0 or len(np.unique(y[common])) < 2:
        raise RuntimeError("No valid out-of-fold predictions were generated.")
    rows = [metrics(y[common], v[common], f"base | {n}") for n, v in P.items()]
    rows += [metrics(y[common], v[common], f"FUSED | {n}") for n, v in fused.items()]
    results_df = pd.DataFrame(rows)
    print("\n========== MODEL PERFORMANCE (same rows, same splits) ==========")
    print(results_df.round(4).to_string(index=False))
    results_df.to_csv(os.path.join(args.out, "model_metrics.csv"), index=False)

    # ------------------------------------------------------------------ choose the best FUSED candidate
    cand = results_df[results_df.model.str.startswith("FUSED")].sort_values(["roc_auc", "pr_auc"], ascending=False)
    base_key = "FUSED | ORIGINAL Fused (platt)"
    if base_key in set(results_df.model):
        # NO-REGRESSION GATE: a candidate may replace the original only if it does not lose on ANY headline metric
        # (ROC-AUC must not drop; PR-AUC, best-F1 and Brier within GATE_TOL, default 0.005 / 0.005 / 0.01). The original itself always passes.
        b0 = results_df[results_df.model == base_key].iloc[0]
        ok_ = ((cand.roc_auc >= b0.roc_auc) & (cand.pr_auc >= b0.pr_auc - GATE_TOL["pr_auc"]) &
               (cand.best_f1 >= b0.best_f1 - GATE_TOL["best_f1"]) & (cand.brier <= b0.brier + GATE_TOL["brier"]))
        print(f"\nNo-regression gate: {int(ok_.sum())} of {len(cand)} fused candidates are at least as good as the original on every metric")
        cand = cand[ok_]
    best_name = cand.iloc[0].model.replace("FUSED | ", "")
    print("\n========== SELECTION ==========")
    if base_key in set(results_df.model):
        b, c = results_df[results_df.model == base_key].iloc[0], cand.iloc[0]
        print(f"ORIGINAL pipeline : ROC-AUC {b.roc_auc:.4f} | PR-AUC {b.pr_auc:.4f} | best F1 {b.best_f1:.4f} | Brier {b.brier:.4f}")
        print(f"SELECTED          : ROC-AUC {c.roc_auc:.4f} | PR-AUC {c.pr_auc:.4f} | best F1 {c.best_f1:.4f} | Brier {c.brier:.4f}   <- {best_name}")
        print(f"CHANGE            : ROC-AUC {c.roc_auc - b.roc_auc:+.4f} | PR-AUC {c.pr_auc - b.pr_auc:+.4f} | best F1 {c.best_f1 - b.best_f1:+.4f}")
    else:
        print("SELECTED:", best_name)
    psel = fused[best_name]

    # extra diagnostics (do not change the headline metric)
    drows = []
    for g in np.unique(groups):
        m = common & (groups == g)
        if m.sum() and 0 < y[m].sum() < m.sum():
            drows.append(dict(record=g, windows=int(m.sum()), positives=int(y[m].sum()), roc_auc=roc_auc_score(y[m], psel[m])))
    if drows:
        diag = pd.DataFrame(drows); diag.to_csv(os.path.join(args.out, "per_record_auc.csv"), index=False)
        print(f"Per-record ROC-AUC of the selected model: median {diag.roc_auc.median():.3f}, mean {diag.roc_auc.mean():.3f}")
    rk = pd.Series(psel[common]).groupby(groups[common]).rank(pct=True).to_numpy()
    print(f"Record-normalised pooled ROC-AUC (scores ranked within each record): {roc_auc_score(y[common], rk):.4f}")

    # ------------------------------------------------------------------ final models on ALL records
    print("\n========== FINAL MODEL TRAINING ==========")
    pos_w = max((y == 0).sum() / max((y == 1).sum(), 1), 1)
    import joblib
    if best_name in ENSEMBLES:
        members = ENSEMBLES[best_name]
        models = {n: SPECS[n][1](pos_w).fit(views[SPECS[n][0]], y) for n in members}
        package = {"kind": "ensemble", "ensemble": best_name, "models": models, "views": {n: SPECS[n][0] for n in members},
                   "model_cols": {n: list(views[SPECS[n][0]].columns) for n in members}, "fusion": "mean"}
    else:                                                      # original two branches with a (fixed) fusion
        mode = {"ORIGINAL Fused (platt)": "platt", "orig Fused (logit_avg)": "logit_avg", "orig Fused (avg)": "avg"}[best_name]
        fusion = RiskFusion2(mode).fit(P["A_xgb"][common], P["B_et"][common], y[common])
        models = {"A_xgb": make_branch_a(pos_w).fit(CFx0, y), "B_et": make_branch_b().fit(WF, y)}
        package = {"kind": "fused_branches", "models": models, "views": {"A_xgb": "clin", "B_et": "wave"},
                   "model_cols": {"A_xgb": list(CFx0.columns), "B_et": list(WF.columns)}, "fusion": fusion}
    package.update({"window_seconds": args.win, "prediction_horizon": args.horizon, "records_used": list(np.unique(groups)),
                    "feature_context": CTX_COLS, "selected": best_name,
                    "cols_a": list(CFx0.columns), "cols_b": list(WF.columns)})
    model_path = os.path.join(args.out, "models.joblib")
    joblib.dump(package, model_path)
    print("Selected:", best_name)
    print("\n========================================")
    print("FINAL MODEL SAVED SUCCESSFULLY")
    print("Model:", model_path, "   (score new windows with predict_with_package)")
    print("========================================")

    # ------------------------------------------------------------------ outputs
    output = meta.copy()
    output["label"] = y
    for n, v in P.items():
        output[f"p_{n}"] = v
    for n, v in fused.items():
        output["p_fused_" + n.split(" ")[0] + "_" + str(len(output.columns))] = v
    output["p_selected"] = psel
    output.to_csv(os.path.join(args.out, "oof_predictions.csv"), index=False)
    pd.concat([CF, WF], axis=1).assign(record=groups).to_csv(os.path.join(args.out, "features.csv"), index=False)
    try:
        first = next(m for m in package["models"].values() if hasattr(m, "get_booster"))
        pd.Series(first.get_booster().get_score(importance_type="gain")).sort_values(ascending=False).to_csv(os.path.join(args.out, "feature_importance.csv"))
    except StopIteration:
        pass
    report = {"records_used": list(np.unique(groups)), "total_windows": int(len(y)), "positive_windows": int(y.sum()),
              "negative_windows": int(len(y) - y.sum()), "detector_results": detector_results,
              "model_metrics": rows, "selected": best_name,
              "label_configuration": {"horizon": args.horizon, "k_events": args.k_events, "future_only": args.future_only}}
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=float)
    print("\n========== TRAINING COMPLETE ==========")
    print("Records:", len(np.unique(groups)), "| Windows:", len(y), "| Output directory:", args.out)


if __name__ == "__main__":
    main()