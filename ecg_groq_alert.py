#!/usr/bin/env python3
"""
ECG real-time alert monitor: ML model + Groq explainer running at the same time.

How it works
  * The main thread plays the ECG record back window by window (like a live feed), extracts the same features
    as the training pipeline and scores every window with the saved models.joblib.
  * When the risk score reaches ALERT_THRESHOLD:
        - ONE short beep is played,
        - the alert is printed immediately,
        - the alert is handed to a Groq worker thread, which explains the reason from the wave changes
          (QRS, PR, QTc, ST level, T wave, P wave, heart rate, beat shape ...) versus the patient's own recent
          normal baseline. The ML model keeps scoring the next windows while Groq is still answering.
  * At the end the total number of alerts is printed.

Setup
  pip install groq joblib wfdb numpy pandas scipy scikit-learn xgboost
  export GROQ_API_KEY="gsk_..."            (Windows PowerShell:  $env:GROQ_API_KEY="gsk_...")
  Put this file next to your training script, edit the USER SETTINGS below, then:  python ecg_groq_realtime_alert.py
"""
import importlib.util
import os
import subprocess
import sys
import threading
import time
import warnings
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# =============================================================================== USER SETTINGS
ECG_FILE = "dataset/46"                              # <-- ECG record to monitor (path WITHOUT extension; .dat/.hea are fine too)
MODEL_PATH = "results/models.joblib"                 # model saved by the training script
PIPELINE_FILE = "cardiac_pipeline_ml_only.py"   # the training script (its feature code is reused)
ALERT_THRESHOLD = 0.58                           # risk score (0-1) at or above which an alert is raised
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")         # or paste the key here (not recommended)
GROQ_MODEL = "qwen/qwen3.8-27b"               # check console.groq.com/docs/models if Groq retires it
GROQ_FALLBACK_MODEL = "qwen/qwen3.8-27b"
STREAM_DELAY_SEC = 0.0                               # pause per window to mimic a live feed (e.g. 1.0); 0 = as fast as possible
PROGRESS_EVERY = 25                                  # print progress after this many scored windows
BASELINE_WINDOWS = 30                                # how many recent normal windows form the patient's baseline
GROQ_WORKERS = 2                                     # parallel Groq requests
MAX_HISTORY = 300                                    # windows kept for the rolling context features
ANN_EXT = "atr"                                      # annotation file holding the real VF onset (SDDB: atr)
VF_ONSET_SEC = None                                  # set a number of seconds here to override the annotation-based VF time
# ===============================================================================

print_lock = threading.Lock()


def say(msg=""):
    with print_lock:
        print(msg, flush=True)


# ------------------------------------------------------------------------------- beep
def _beep_once():
    try:
        if sys.platform.startswith("win"):
            import winsound
            winsound.Beep(1000, 180)
        elif sys.platform == "darwin":
            subprocess.run(["afplay", "/System/Library/Sounds/Ping.aiff"], check=False,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            r = subprocess.run(["paplay", "/usr/share/sounds/freedesktop/stereo/bell.oga"], check=False,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if r.returncode != 0:
                raise RuntimeError
    except Exception:                                  # noqa: BLE001  terminal bell as the universal fallback
        sys.stdout.write("\a")
        sys.stdout.flush()


def beep():
    """One short beep, played in the background so scoring is never blocked."""
    threading.Thread(target=_beep_once).start()


# ------------------------------------------------------------------------------- wave-change evidence
# key, readable name, unit, minimum scale (avoids huge z-scores on tiny numbers), measured per ECG channel?
FEATURES = [
    ("hr_mean", "Heart rate", "bpm", 2.0, False),
    ("sdnn", "Heart-rate variability (SDNN)", "s", 0.01, False),
    ("rmssd", "Beat-to-beat variability (RMSSD)", "s", 0.01, False),
    ("premature_frac", "Share of premature beats", "", 0.02, False),
    ("pause_frac", "Share of pauses (long RR gaps)", "", 0.02, False),
    ("pr_ms", "PR interval", "ms", 4.0, True),
    ("qrs_ms", "QRS duration", "ms", 4.0, True),
    ("qtc_ms", "QTc interval", "ms", 10.0, True),
    ("st_dev", "ST-segment level", "mV", 0.03, True),
    ("st_slope", "ST-segment slope", "mV/s", 0.1, True),
    ("p_amp", "P-wave amplitude", "mV", 0.03, True),
    ("r_amp", "R-wave amplitude", "mV", 0.1, True),
    ("t_amp", "T-wave amplitude", "mV", 0.05, True),
    ("t_width_ms", "T-wave width", "ms", 10.0, True),
    ("t_polarity", "T-wave polarity (+1 upright, -1 inverted)", "", 0.5, True),
    ("qrs_peaks", "QRS notches/peaks", "", 1.0, True),
    ("morph_outlier_frac", "Share of beats with abnormal shape", "", 0.05, True),
    ("corr_mean", "Beat-shape similarity to the template", "", 0.03, True),
]


def fmt(v):
    return f"{v:.3g}"


def wave_changes(cur, baseline_rows, n_channels):
    """Compare this window with the patient's own recent normal windows (robust z-score). Sorted, biggest change first."""
    out = []
    if len(baseline_rows) < 3:
        return out
    for key, label, unit, floor, per_lead in FEATURES:
        cols = [f"l{ch}_{key}" for ch in range(n_channels)] if per_lead else [key]
        for col in cols:
            v = cur.get(col)
            if v is None or not np.isfinite(v):
                continue
            base = np.array([r.get(col, np.nan) for r in baseline_rows], float)
            base = base[np.isfinite(base)]
            if len(base) < 3:
                continue
            med = float(np.median(base))
            mad = 1.4826 * float(np.median(np.abs(base - med)))
            z = (v - med) / max(mad, 0.05 * abs(med), floor)
            name = label + (f" (ECG channel {int(col[1]) + 1})" if per_lead else "")
            out.append(dict(name=name, unit=unit, cur=float(v), base=med, delta=float(v) - med, z=float(z)))
    out.sort(key=lambda d: -abs(d["z"]))
    return out


def snapshot(cur):
    keys = [("hr_mean", "Heart rate", "bpm"), ("l0_qrs_ms", "QRS duration", "ms"), ("l0_qtc_ms", "QTc", "ms"),
            ("l0_st_dev", "ST level", "mV"), ("l0_t_amp", "T-wave amplitude", "mV")]
    return [f"- {n}: {fmt(cur[k])} {u}" for k, n, u in keys if k in cur and np.isfinite(cur[k])]


def pick_top(changes):
    strong = [c for c in changes if abs(c["z"]) >= 2.0][:6]
    return strong if strong else changes[:3]


def evidence_lines(top):
    return [f"- {c['name']}: now {fmt(c['cur'])} {c['unit']} vs baseline {fmt(c['base'])} {c['unit']} "
            f"(change {c['delta']:+.3g}, {c['z']:+.1f} robust SDs)" for c in top]


def rule_based_reason(top):
    """Used only if Groq is unreachable, so every alert still gets a reason."""
    if not top:
        return "Risk score crossed the threshold; no earlier baseline yet to compare wave changes."
    parts = [f"{c['name']} {'rose' if c['delta'] > 0 else 'fell'} from {fmt(c['base'])} to {fmt(c['cur'])} {c['unit']}"
             for c in top[:3]]
    return "; ".join(parts) + "."


# ------------------------------------------------------------------------------- Groq agent
SYSTEM_PROMPT = (
    "You are an ECG monitoring assistant. A machine-learning model has raised an alert for elevated risk of "
    "ventricular ectopy / arrhythmia in the coming minutes. You are given measured wave and rhythm changes of the "
    "current 60-second window compared with the same patient's own recent normal baseline. In 2-3 short plain-English "
    "sentences, explain the most likely reason for the alert. Name the affected part of the ECG (P wave, QRS, ST segment, "
    "T wave, QT, rhythm/RR) and the direction of change. Use ONLY the numbers provided; do not invent values and do not "
    "give a diagnosis or treatment advice."
)


def make_groq_client():
    if not GROQ_API_KEY:
        say("[warning] GROQ_API_KEY is not set -> alerts will use a simple rule-based reason instead of Groq.")
        return None
    try:
        from groq import Groq
        return Groq(api_key=GROQ_API_KEY, timeout=30)
    except Exception as e:                              # noqa: BLE001
        say(f"[warning] Groq client unavailable ({e}) -> using rule-based reasons.")
        return None


def explain_alert(client, n, t_start, t_end, risk, top, cur):
    """Runs in a worker thread: asks Groq for the reason and prints it."""
    if top:
        evidence = "Wave/rhythm changes vs baseline:\n" + "\n".join(evidence_lines(top))
    else:
        evidence = "No baseline available yet (start of recording). Current values:\n" + "\n".join(snapshot(cur))
    user_msg = (f"Alert #{n} | window {t_start}-{t_end} | model risk score {risk:.2f} (threshold {ALERT_THRESHOLD:.2f}).\n"
                f"{evidence}\n\nExplain the likely reason for this alert.")
    reason, source = None, "rule-based"
    if client is not None:
        for model in (GROQ_MODEL, GROQ_FALLBACK_MODEL):
            try:
                resp = client.chat.completions.create(
                    model=model, temperature=0.2, max_tokens=220,
                    messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}])
                reason, source = resp.choices[0].message.content.strip(), f"Groq/{model}"
                break
            except Exception as e:                      # noqa: BLE001
                last_err = str(e)[:120]
                continue
        if reason is None:
            say(f"   [Groq error on alert #{n}: {last_err}] using rule-based reason")
    if reason is None:
        reason = rule_based_reason(top)
    say(f"   >> REASON for alert #{n} [{source}]: {reason}")


# ------------------------------------------------------------------------------- ML side
def load_pipeline(path):
    path = os.path.abspath(path)
    if not os.path.exists(path):
        sys.exit(f"Training script not found: {path}  (edit PIPELINE_FILE)")
    spec = importlib.util.spec_from_file_location("cardiac_pipeline", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cardiac_pipeline"] = mod
    spec.loader.exec_module(mod)
    return mod


def load_model(pipe):
    if not os.path.exists(MODEL_PATH):
        sys.exit(f"Model not found: {MODEL_PATH}  (run the training script first, or edit MODEL_PATH)")
    # The fusion classes were pickled from the training script; make them findable when loading from here.
    main_mod = sys.modules["__main__"]
    for cls in ("RiskFusion", "RiskFusion2"):
        if hasattr(pipe, cls):
            setattr(main_mod, cls, getattr(pipe, cls))
    return joblib.load(MODEL_PATH)


def build_views(pipe, pkg, cf_hist, wf_hist):
    """Same feature construction as training (causal context), returning only the newest window for each view."""
    CF, WF = pd.DataFrame(cf_hist), pd.DataFrame(wf_hist)
    ref_cols = [c for c in CF.columns if "_ref_" in c]
    views = {"clin": pipe.add_context(CF.drop(columns=ref_cols)), "wave": WF}
    if any(v.endswith("+") for v in pkg["views"].values()):
        views["clin+"], views["wave+"] = pipe.add_context_plus(pipe.add_context(CF), WF)
    needed = {}
    for name, view in pkg["views"].items():
        cols = needed.setdefault(view, [])
        cols.extend(c for c in pkg["model_cols"][name] if c not in cols)
    last = {}
    for view, cols in needed.items():
        df = views[view].astype(float).replace([np.inf, -np.inf], np.nan)
        last[view] = df.reindex(columns=cols).iloc[[-1]]
    return last


def find_vf_onset(record, fs):
    """Actual VF onset in seconds from the start of the record.
    Order: 1) VF_ONSET_SEC override, 2) header comment '#vfon: HH:MM:SS' (SDDB stores it there),
           3) '(VF' rhythm marker or '[' symbol in the annotation file."""
    if VF_ONSET_SEC is not None:
        return float(VF_ONSET_SEC)
    try:
        import re
        import wfdb
        for c in (wfdb.rdheader(record).comments or []):
            m = re.search(r"vfon\s*:\s*(\d+):(\d+):(\d+)", c, re.I)
            if m:
                h, mi, se = map(int, m.groups())
                return h * 3600 + mi * 60 + se
        ann = wfdb.rdann(record, ANN_EXT)
        notes = list(ann.aux_note) if getattr(ann, "aux_note", None) is not None else [""] * len(ann.sample)
        for smp, sym, note in zip(ann.sample, ann.symbol, notes):
            if str(note).strip().startswith("(VF") or sym == "[":
                return float(smp) / fs
    except Exception:                                   # noqa: BLE001
        pass
    return None


def clock(sec):
    sec = int(sec)
    return f"{sec // 3600:02d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"


def main():
    record = ECG_FILE
    if os.path.splitext(record)[1].lower() in (".dat", ".hea", ".atr", ".ari"):
        record = os.path.splitext(record)[0]

    pipe = load_pipeline(PIPELINE_FILE)
    pkg = load_model(pipe)
    client = make_groq_client()
    win_s = int(pkg.get("window_seconds", 60))

    say("=" * 70)
    say(f"ECG record : {record}")
    say(f"Model      : {pkg.get('selected', pkg.get('kind'))} | window {win_s}s | alert threshold {ALERT_THRESHOLD:.2f}")
    say("Loading and filtering ECG, detecting R-peaks ...")
    fs, raw, clean = pipe.load_record(record)
    r_idx = pipe.pan_tompkins(raw[:, 0], clean[:, 0], fs)
    n_ch = clean.shape[1]
    W = int(win_s * fs)
    vf_sec = find_vf_onset(record, fs)
    say(f"Signal     : {len(clean) / fs / 3600:.2f} h, {n_ch} channels, {len(r_idx)} beats")
    say(f"ACTUAL VF ONSET: {clock(vf_sec) + f' ({vf_sec:.0f} s)' if vf_sec is not None else 'not found in annotations'}")
    say(f"Monitoring started (progress every {PROGRESS_EVERY} scored windows) ...")
    say("=" * 70)

    ref = {ch: deque(maxlen=30) for ch in range(n_ch)}     # patient's own recent normal beat templates (as in training)
    cf_hist, wf_hist = [], []
    recent_all = deque(maxlen=BASELINE_WINDOWS)            # previous windows (any)
    recent_normal = deque(maxlen=BASELINE_WINDOWS)         # previous windows that did NOT alert
    pool = ThreadPoolExecutor(max_workers=GROQ_WORKERS)
    alerts = scored = skipped = 0
    alert_times = []                                       # (alert no, window start s, window end s, risk)

    try:
        for w, t0 in enumerate(range(0, len(clean) - W + 1, W)):
            ts, te = clock(t0 / fs), clock((t0 + W) / fs)
            out = pipe.extract_window(clean, r_idx, fs, t0, t0 + W, ref=ref)
            if out is None:
                skipped += 1
                continue
            clin, wave = out
            cf_hist.append(clin); wf_hist.append(wave)
            cf_hist, wf_hist = cf_hist[-MAX_HISTORY:], wf_hist[-MAX_HISTORY:]

            risk = float(pipe.predict_with_package(pkg, build_views(pipe, pkg, cf_hist, wf_hist))[-1])
            scored += 1
            if scored % PROGRESS_EVERY == 0:
                say(f"Progress: {scored} windows scored | latest {ts}-{te} risk={risk:.2f}")

            if risk >= ALERT_THRESHOLD:
                alerts += 1
                alert_times.append((alerts, t0 / fs, (t0 + W) / fs, risk))
                beep()                                                  # one beep per alert
                baseline = list(recent_normal) if len(recent_normal) >= 3 else list(recent_all)
                top = pick_top(wave_changes(clin, baseline, n_ch))
                say(f"!! ALERT #{alerts} [{ts}-{te}] window {w:4d} risk={risk:.2f}")
                pool.submit(explain_alert, client, alerts, ts, te, risk, top, dict(clin))   # Groq works in parallel
            else:
                recent_normal.append(clin)
            recent_all.append(clin)

            if STREAM_DELAY_SEC > 0:
                time.sleep(STREAM_DELAY_SEC)
    except KeyboardInterrupt:
        say("\nStopped by user.")
    finally:
        pool.shutdown(wait=True)                                        # let Groq finish any pending explanations

    say("=" * 70)
    say(f"Windows scored: {scored} | skipped: {skipped}")
    say(f"ACTUAL VF ONSET: {clock(vf_sec) if vf_sec is not None else 'not found in annotations'}")
    say("PREDICTED (alert) TIME STAMPS:")
    for n, a, b, r in alert_times:
        lead = ""
        if vf_sec is not None:
            d = (vf_sec - b) / 60
            lead = f" | {d:.1f} min before VF" if d >= 0 else f" | {-d:.1f} min after VF onset"
        say(f"  #{n:<3d} {clock(a)} - {clock(b)} | risk {r:.2f}{lead}")
    if not alert_times:
        say("  (none)")
    say(f"TOTAL NUMBER OF ALERTS: {alerts}")
    say("=" * 70)


if __name__ == "__main__":
    main()