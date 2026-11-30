# Regulatory Reporting Fault Prediction

A machine-learning project that estimates the likelihood of faults in regulatory reports using report characteristics, application dependencies, operational stability, data quality, control maturity and processing complexity.

## Project structure

```text
regulatory-reporting-fault-prediction/
├── data/
│   ├── raw/                 # Input master CSV files (not included)
│   └── processed/           # Generated modelling dataset
├── notebooks/
│   ├── 01_data_build_and_target_creation_original.ipynb
│   └── 02_modular_project_walkthrough.ipynb
├── src/
│   ├── config.py            # Paths, column names, seeds, risk-band thresholds
│   ├── pipeline.py          # End-to-end orchestration
│   ├── data_loading.py
│   ├── feature_engineering.py
│   ├── target_creation.py
│   ├── preprocessing.py
│   ├── modeling.py
│   ├── evaluation.py
│   ├── explainability.py
│   └── risk_scoring.py
├── outputs/
├── tests/
├── run_pipeline.py          # CLI entry point
├── pyproject.toml           # pytest configuration
├── requirements.txt
└── README.md
```

## Input data

Place these three source files in `data/raw/`:

- `report_master_150.csv`
- `application_master_500.csv`
- `report_dependency_1350.csv`

These files were referenced by the supplied notebook but were not part of the upload, so they are not fabricated or bundled here.

## Setup

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## Run

```bash
python run_pipeline.py
# or with custom locations (data dir must contain raw/):
python run_pipeline.py --data-dir path/to/data --output-dir path/to/outputs
```

Paths are resolved relative to the project root, so the pipeline can be run from any working directory.

The pipeline rebuilds the report-level modelling dataset, creates the synthetic fault target, compares Logistic Regression, Random Forest and XGBoost using stratified 5-fold cross-validation on the training set, selects the model with the best mean cross-validated score, fits it, evaluates it on the holdout set, and generates report-level risk scores with it.

The ranking metric is `SELECTION_METRIC` in `src/config.py` (default `ROC_AUC`; also `PR_AUC`, `F1`, `Precision` or `Recall`). The selected model is saved to `outputs/models/final_model_pipeline.joblib`, and its name and score are written to `outputs/metrics/selected_model.json`. Selection uses only cross-validation on the training data, so the holdout test metrics remain an unbiased estimate for the chosen model.

## Tests

```bash
pytest -q
```

Tests use small synthetic in-memory datasets with the same schema as the source files, including an end-to-end pipeline run, so they do not require the real CSVs.

## Important modelling note

The supplied notebook constructs `Fault_Risk_Score`, converts it into `Fault_Probability`, and samples `Faulty_Report` from that probability. Therefore, `Faulty_Report` is a synthetic target generated from engineered risk assumptions, not an independently observed historical outcome. The resulting model learns patterns in this simulated target. Its metrics should not be interpreted as validated real-world regulatory-report fault prediction performance.

The notebook's `Fault_Risk_Score` and `Fault_Probability` columns are excluded from model features to avoid direct target leakage from those generated columns.

## Reproducibility

Random seeds from the original notebook are retained (using local random generators rather than the global NumPy seed) in target creation and model configuration. Model hyperparameters and risk-band cut-offs are also retained. Because the final model is now chosen by cross-validated score rather than fixed to XGBoost, results differ from the notebook whenever another model scores higher.
