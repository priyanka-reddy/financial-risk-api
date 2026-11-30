# Regulatory Reporting Fault Prediction

A machine-learning project that estimates the likelihood of faults in regulatory reports using report characteristics, application dependencies, operational stability, data quality, control maturity and processing complexity.

## Project structure

```text
regulatory-reporting-fault-prediction/
├── data/
│   ├── raw/                 # Input master CSV files (not included)
│   └── processed/           # Generated modelling dataset
├── notebooks/
│   └── 01_data_build_and_target_creation_original.ipynb
├── src/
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
├── run_pipeline.py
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
```

The pipeline rebuilds the report-level modelling dataset, creates the synthetic fault target, compares Logistic Regression, Random Forest and XGBoost using stratified cross-validation, fits XGBoost (the model selected in the original notebook), evaluates the holdout set, and generates report-level risk scores.

## Tests

```bash
pytest -q
```

## Important modelling note

The supplied notebook constructs `Fault_Risk_Score`, converts it into `Fault_Probability`, and samples `Faulty_Report` from that probability. Therefore, `Faulty_Report` is a synthetic target generated from engineered risk assumptions, not an independently observed historical outcome. The resulting model learns patterns in this simulated target. Its metrics should not be interpreted as validated real-world regulatory-report fault prediction performance.

The notebook's `Fault_Risk_Score` and `Fault_Probability` columns are excluded from model features to avoid direct target leakage from those generated columns.

## Reproducibility

Random seeds from the original notebook are retained in target creation and model configuration. Model hyperparameters and risk-band cut-offs are also retained.
