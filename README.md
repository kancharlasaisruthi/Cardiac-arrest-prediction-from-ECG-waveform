# ECG Ventricular Ectopy and VF Risk Analysis

This project provides a machine-learning workflow for analyzing multi-channel ECG recordings:

- Extracts clinical and waveform features from WFDB ECG records.
- Uses group cross-validation to train and compare classical ML models.
- Saves a selected model and out-of-fold predictions.
- Produces comprehensive evaluation plots and metrics.
- Monitors an ECG record window by window and raises configurable risk alerts.
- Can optionally use Groq to explain the strongest ECG changes associated with an alert.

The default training labels are **future ventricular-ectopy labels**, not confirmed ventricular-fibrillation labels. A VF-specific ground truth must be explicitly configured before VF prediction is claimed.

## Project structure

```text
.
|-- cardiac_pipeline_ml_only.py          # Training, feature extraction, cross-validation, model selection
|-- ecg_groq_alert.py                    # Real-time-style monitoring and alert explanations
|-- ecg_vf_comprehensive_evaluation.ipynb
|                                       # Detailed OOF evaluation and ECG plot generation
|-- dataset/                             # WFDB records (.hea, .dat, .atr)
|-- results/                             # Trained models, predictions, and metrics
|-- evaluation_results/                  # Notebook reports, plots, and threshold analysis
|-- monitor_log.csv                      # Saved monitor event log, if generated
```

## Current results

The existing `results/` artifacts contain 12,253 60-second windows from records 30, 31, 32, 34, 35, 36, 41, 45, 46, 49, 51, and 52.

The selected ensemble, **E2 mean(A_xgb_sh, B_et_reg)**, reported:

| Metric | Value |
|---|---:|
| ROC-AUC | 0.8101 |
| PR-AUC | 0.7763 |
| Brier score | 0.1833 |
| F1 at a 0.61 threshold | 0.7140 |
| Accuracy | 0.7889 |

These metrics describe ectopy-future window labels from the default pipeline. They do not establish ventricular-fibrillation prediction unless VF-specific labels are used.

## Requirements

- Python 3.10 or later
- A virtual environment (included `.mp/` is a local Windows environment and should not be committed)
- Jupyter Notebook or VS Code support for the `.ipynb` file

Python packages used by the project include:

```text
numpy
pandas
scipy
scikit-learn
xgboost
wfdb
joblib
matplotlib
groq
```

## Setup

download the dataset from kaggle

https://www.kaggle.com/datasets/engdhay/holter

place the dataset in folder named as dataset

From the project root in PowerShell:

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy pandas scipy scikit-learn xgboost wfdb joblib matplotlib groq jupyter
```

Place WFDB record files in `dataset/`. A record is identified by its base name, for example `30` with:

```text
dataset/30.hea
dataset/30.dat
dataset/30.atr
```

## Train a model

The default command processes records 30 through 52 and writes artifacts to `results/`:

```powershell
python cardiac_pipeline_ml_only.py --record-dir dataset --start-record 30 --end-record 52 --out results --jobs 2
```

Useful options:

```text
--ann atr             Annotation extension
--win 60              ECG window length in seconds
--horizon 300         Future label horizon in seconds
--k-events 3          Required ectopic-event count in the horizon
--future-only         Label only events after the window
--try-new-features    Test additional reference and baseline features
--no-baseline         Skip the original-pipeline no-regression comparison
--jobs 2              Parallel records
--cache <folder>      Per-record feature cache
```

Example:

```powershell
python cardiac_pipeline_ml_only.py --record-dir dataset --start-record 30 --end-record 52 --out results --jobs 2 --try-new-features
```

Training writes:

```text
results/models.joblib
results/oof_predictions.csv
results/model_metrics.csv
results/metrics.json
results/per_record_auc.csv
results/features.csv
results/feature_importance.csv
results/combined_features.pkl
```

## Evaluate predictions

Open [ecg_vf_comprehensive_evaluation.ipynb](ecg_vf_comprehensive_evaluation.ipynb) in Jupyter or VS Code.

The notebook defaults to:

```text
PREDICTIONS_CSV = results/oof_predictions.csv
WFDB_RECORD_DIR = dataset
OUTPUT_DIR = evaluation_results
CLASSIFICATION_THRESHOLD = 0.61
LABEL_SEMANTICS = ectopy_future
```

Run all cells to generate:

- ROC and precision-recall curves
- Confusion matrix and threshold plots
- Calibration and score-distribution plots
- Per-record metrics
- Actual-versus-predicted event plots
- A CSV/JSON summary in `evaluation_results/`

## Run the real-time monitor

Set the record and model in `ecg_groq_alert.py`, or keep the defaults:

```python
ECG_FILE = "dataset/46"
MODEL_PATH = "results/models.joblib"
ALERT_THRESHOLD = 0.58
```

Optional Groq setup:

```powershell
$env:GROQ_API_KEY="your_api_key"
python ecg_groq_alert.py
```

Without `GROQ_API_KEY`, the monitor still scores windows and uses rule-based explanations.

For the monitor to find an actual VF onset, the WFDB record should provide timing in the header or an annotation rhythm marker recognized by the script. A known onset can also be set directly with `VF_ONSET_SEC` in `ecg_groq_alert.py`.

## Label semantics and safety

The default `make_labels()` behavior creates a window label when at least three `V/F/E` ectopic events occur within the configured horizon. It does not, by itself, create confirmed VF onset labels.

For VF research:

1. Obtain VF-specific ground-truth times or labels.
2. Align those labels to the same records and window boundaries.
3. Verify the annotation source and sampling rate.
4. Retrain with confirmed VF onset labels.
5. Update `LABEL_SEMANTICS` in the evaluation notebook.

This software is a research and educational prototype. It is not a medical device and must not be used alone for diagnosis or treatment decisions.
