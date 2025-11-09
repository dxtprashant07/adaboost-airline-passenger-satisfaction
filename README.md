# ML Assignment 4 — Pipeline

This repository trains and evaluates an AdaBoost pipeline for the Airline Passenger Satisfaction dataset, saves evaluation reports, and generates SHAP explanation plots.

## What’s included
- `main.py` — run end-to-end (train, save model, evaluate, SHAP explanations).
- `src/` — project modules:
  - `data_preprocessing.py` — load & split data
  - `model_pipeline.py` — scikit-learn pipeline (preprocessing + classifier)
  - `train_model.py` — training + save
  - `evaluate_model.py` — evaluation, metrics, SHAP analysis
  - `utils.py` — helper functions
  - `log.py` — centralized logging helper (configure logging and `save_special()`)
- `generate_shap_plots.py` — standalone script to (re)compute SHAP plots without changing repo code (uses scalar-wrapper for stable SHAP shapes)
- `reports/` — output folder for logs, metrics, and plots (created at runtime)
- `models/` — saved pipelines
- `archive/` — contains the dataset CSV files (train/test)

## Quick setup
1. Create a Python environment (recommended) and install requirements:

PowerShell

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Verify dataset files exist at `archive/train.csv` and `archive/test.csv`.

## Run the full pipeline
This runs training, evaluation and SHAP explanation generation (SHAP can be slow).

PowerShell

```powershell
python main.py
```

Outputs go to `reports/` and models to `models/`.

Notes:
- SHAP KernelExplainer is computationally expensive. To speed up, edit `nsamples` in `src/evaluate_model.py` or use `generate_shap_plots.py` and set a smaller `nsamples`.

## Logging behavior
Two logs are used to keep things tidy:

- `reports/run.log` — concise log file (default saves WARNING and above). This prevents verbose library INFO messages from flooding the file.
- `reports/special.log` — for short, explicit "special" entries you want persisted (model saves, audit entries, short summaries).

How to write special entries from code:

```python
from src.log import save_special
save_special('MODEL_SAVED: models/adaboost_pipeline.joblib')
```

Or use the special logger directly:

```python
import logging
special = logging.getLogger('special')
special.info('MODEL_SAVED: ...')
```

## Reproduce SHAP plots (no repo edits)
If you want to recompute SHAP plots without changing `evaluate_model.py`, run the standalone script which uses a scalar wrapper for predict_proba to guarantee matching shapes:

PowerShell

```powershell
python generate_shap_plots.py
```

This will save:
- `reports/shap_summary_dots.png`
- `reports/shap_summary_bars.png`

## Troubleshooting
- Unicode path errors on Windows: ensure file paths use raw strings (e.g., `r"C:\path\to\file.csv"`). The project already uses raw paths in `main.py`.
- If `main.py` errors with SHAP shape mismatches, use `generate_shap_plots.py` or ensure `src/evaluate_model.py` initializes KernelExplainer with a scalar-wrapper (this project already applies that fix).
- SHAP performance: reduce `nsamples` or sample fewer rows (the scripts sample a subset already).

## Notes
- The project intentionally separates noisy library logging from short, meaningful records using the `special.log` file. Use `save_special()` for things you want recorded persistently.

If you want, I can:
- Add a small `Makefile` or PowerShell script to automate setup & run steps.
- Add a short example of how to call `save_special()` inside `train_model.py` after model save.

Happy to adjust the README to include anything else you'd like visible up front.