# Financial Reporting Risk API

A FastAPI service that predicts the likelihood of faults in regulatory reports with a machine-learning model, trained on a reproducible synthetic dataset of reports, applications and their dependencies.

## Overview

Regulatory reports depend on many upstream applications, data transformations, reconciliations and manual steps. Weaknesses in any of these (unstable applications, poor data quality, immature controls, heavy manual processing) raise the chance that a report is submitted with errors.

The project has three parts:

1. **Synthetic data generation** (`src/data_generation/`, `generate_data.py`): simulates a report master (150 reports), an application master (500 applications) and report-to-application dependencies (1,350 links). Anyone can regenerate exactly the same data, or adapt the logic for their own synthetic scenarios.
2. **ML pipeline** (`src/`, `run_pipeline.py`): builds report-level features from the three datasets, simulates the fault target, compares Logistic Regression, Random Forest and XGBoost with stratified cross-validation, trains the best one, evaluates it on a holdout set and scores every report.
3. **API** (`main.py`): loads the trained model and serves predictions for new reports and for reports in the dataset.

**Note:** Both the data and the fault target are synthetic (see [Modelling Note](#modelling-note)). Predictions are illustrative and are not a validated financial or regulatory risk model.

## Features

- Reproducible synthetic data generation with documented business rules and fixed seeds
- Report-level feature engineering: dependency counts, transformations, reconciliations, manual touchpoints, application incidents, availability, data quality, control maturity and more
- Automatic model selection: the candidate with the best cross-validated score is trained and served
- REST API built with FastAPI, with input validation using Pydantic
- Fault probability, predicted fault class and Low / Medium / High risk level per report
- The same feature engineering is used for training and for API requests
- Clear `503` responses and a `degraded` health status when no trained model is available
- Automated tests with pytest for data generation, the pipeline and the API

## Technology Stack

- Python 3.11+
- FastAPI, Pydantic, Uvicorn
- pandas, NumPy, scikit-learn, XGBoost
- pytest, HTTPX

## Quick Start

```bash
pip install -r requirements.txt
python generate_data.py              # 1. create the synthetic datasets in data/raw/
python run_pipeline.py               # 2. train, evaluate and save the best model
python -m uvicorn main:app --reload  # 3. serve predictions
```

Then open `http://127.0.0.1:8000/docs` to try the API.

## Project Structure

```text
financial-risk-api/
├── main.py                  # FastAPI app
├── generate_data.py         # Generate the synthetic source datasets (CLI)
├── run_pipeline.py          # Train / evaluate / score (CLI)
├── src/
│   ├── data_generation/     # Report, application and dependency generators
│   ├── config.py            # Paths, column names, seeds, selection metric, risk bands
│   ├── pipeline.py          # End-to-end training pipeline
│   ├── inference.py         # Model loading and prediction for the API
│   ├── data_loading.py
│   ├── feature_engineering.py
│   ├── target_creation.py   # Synthetic fault target
│   ├── preprocessing.py
│   ├── modeling.py
│   ├── evaluation.py
│   ├── explainability.py    # Feature importance and SHAP helpers
│   └── risk_scoring.py
├── data/
│   ├── reference/           # report_catalogue.csv: the 150 report definitions (committed)
│   ├── raw/                 # Generated source CSVs (not committed)
│   └── processed/           # Generated modelling dataset (not committed)
├── outputs/                 # Trained model, metrics, predictions (not committed)
├── notebooks/
│   ├── 02_modular_project_walkthrough.ipynb  # Step-by-step walkthrough; calls src/ only
│   └── archive/             # Original exploratory notebook (reference only; not run)
├── tests/
├── pyproject.toml           # pytest configuration
├── requirements.txt
└── README.md
```

All the logic that runs lives in `src/`: `generate_data.py`, `run_pipeline.py`, the API (`main.py`) and the tests all use it. The walkthrough notebook only calls `src/` functions. The original notebook in `notebooks/archive/` is kept for reference; nothing runs it, and it no longer matches current behaviour.

## Setup and Installation

Create and activate an environment, then install the requirements. With Conda:

```bash
conda create -n financial-risk-api python=3.11
conda activate financial-risk-api
pip install -r requirements.txt
```

Or with a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

## Generate the Data

```bash
python generate_data.py
# or: python generate_data.py --output-dir path/to/data/raw
```

This writes three CSVs to `data/raw/`:

| File | Rows | How it is built |
| --- | --- | --- |
| `report_master_150.csv` | 150 | Report identities (ID, name, report type, regulator, domain, business segment, frequency, criticality) come from `data/reference/report_catalogue.csv`. SLA hours depend on frequency and criticality; data-element counts on domain, criticality and segment; historical fault rate on all of these plus noise. |
| `application_master_500.csv` | 500 | Application type, regulatory role and criticality are drawn from weighted distributions. Incidents grow with age, criticality and regulatory role; availability falls with incidents and change volume; data quality falls with incidents, manual processing and age, and rises with control maturity. |
| `report_dependency_1350.csv` | 1,350 | Each report gets 3–18 dependencies based on its complexity, totalling exactly 1,350. Applications are sampled with a preference for types relevant to the report's domain and for core/critical applications; each report includes a Regulatory Reporting application. Dependency type, transformations, reconciliations and manual touchpoints follow the application type and manual-processing level. |

Each generator has a fixed seed (reports 42, applications 43, dependencies 44), so the output is identical on every run. To create a different synthetic scenario, change the seeds, the distributions in `src/data_generation/`, or the report catalogue.

## Train the Model

```bash
python run_pipeline.py
# or with custom locations (data dir must contain raw/):
python run_pipeline.py --data-dir path/to/data --output-dir path/to/outputs
```

The pipeline:

1. Aggregates the dependency and application data into one row of features per report.
2. Simulates the fault target (`Faulty_Report`) from engineered risk signals.
3. Splits the reports 80/20 into training and holdout sets, stratified by the target.
4. Compares the three candidate models with 5-fold stratified cross-validation on the training set.
5. Trains the model with the best mean cross-validated score and evaluates it on the holdout set.
6. Scores all reports and assigns risk bands.

The ranking metric is `SELECTION_METRIC` in `src/config.py` (default `ROC_AUC`; also `PR_AUC`, `F1`, `Precision` or `Recall`). Selection uses only the training data, so the holdout metrics remain an unbiased estimate for the chosen model.

Outputs:

| Path | Contents |
| --- | --- |
| `outputs/models/final_model_pipeline.joblib` | The trained model (preprocessing + estimator) |
| `outputs/metrics/selected_model.json` | Name and cross-validated score of the selected model |
| `outputs/metrics/cross_validation_results.csv` | Cross-validated scores for all candidates |
| `outputs/metrics/test_metrics.csv`, `classification_report.txt` | Holdout performance of the selected model |
| `outputs/metrics/risk_by_domain.csv`, `risk_band_summary.csv` | Risk summaries |
| `outputs/predictions/reg_reporting_fault_predictions_scored.csv` | Every report with predicted probability and risk band |
| `outputs/predictions/top_risky_reports.csv` | The 25 highest-risk reports |
| `data/processed/report_modeling_dataset_rebuilt.csv` | The report-level modelling dataset |

## Model Results

With the default seeds, 57 of the 150 generated reports (38%) are faulty. Cross-validated results on the 120 training reports:

| Model | ROC AUC | PR AUC | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| **Random Forest** (selected) | **0.759** | 0.665 | 0.672 | 0.436 | 0.504 |
| Logistic Regression | 0.703 | 0.607 | 0.587 | 0.547 | 0.548 |
| XGBoost | 0.700 | 0.615 | 0.609 | 0.482 | 0.524 |

Selected model on the 30-report holdout set: ROC AUC 0.679, PR AUC 0.588, accuracy 0.700, precision 0.667, recall 0.364, F1 0.471. With only 30 holdout reports, these figures carry considerable uncertainty.

Results are deterministic for a given environment, but can differ slightly across library versions.

## Run the API

Train the model first, then from the project directory run:

```bash
python -m uvicorn main:app --reload
```

The API will be available at `http://127.0.0.1:8000`, with interactive documentation at `http://127.0.0.1:8000/docs`.

The model is loaded once at startup; restart the API after retraining. To serve a model trained into non-default locations, set `RISK_API_DATA_DIR` and/or `RISK_API_OUTPUT_DIR` to the same directories passed to `run_pipeline.py`.

## Endpoints

| Method | Path | Description |
| --- | --- | --- |
| GET | `/` | Service status message |
| GET | `/health` | Health check; reports whether the model is loaded and which model it is |
| POST | `/report` | Predict fault risk for a report from its attributes and application dependencies |
| GET | `/reports/{report_id}/risk` | Predict fault risk for a report in the dataset (`R001`–`R150`) |

### Predict a New Report

`POST /report`. The fields `report_id`, `base_report_type`, `regulator` and `business_segment` are optional. Each `application_id` must exist in the application master (`A001`–`A500`); the API looks up that application's incident, availability, data-quality and control attributes, and builds the same features used in training.

```json
{
  "report_id": "R151",
  "report_name": "LCR Daily Return",
  "domain": "Liquidity",
  "frequency": "Daily",
  "criticality": "High",
  "sla_hours": 6,
  "number_of_data_elements": 1800,
  "historical_fault_rate": 0.06,
  "regulator": "Reserve Bank of India",
  "dependencies": [
    {"application_id": "A036", "dependency_type": "Source", "transformation_count": 2, "reconciliation_checks": 2, "manual_touchpoints": 1},
    {"application_id": "A015", "dependency_type": "Processing", "transformation_count": 6, "reconciliation_checks": 4, "manual_touchpoints": 2},
    {"application_id": "A023", "dependency_type": "Reporting", "transformation_count": 3, "reconciliation_checks": 2, "manual_touchpoints": 3}
  ]
}
```

Response from the model trained with the default seeds:

```json
{
  "report_id": "R151",
  "report_name": "LCR Daily Return",
  "fault_probability": 0.1886,
  "predicted_faulty": false,
  "risk_level": "Low",
  "model": "RandomForest"
}
```

Validation: `frequency` is one of `Daily`, `Weekly`, `Monthly`, `Quarterly`, `Annual`; `criticality` is `High`, `Medium` or `Low`; `dependency_type` is `Source`, `Processing` or `Reporting`; `sla_hours` is positive; counts are non-negative; `historical_fault_rate` is between 0 and 1; at least one dependency is required. Invalid input or an unknown application ID returns `422`.

### Look Up a Report in the Dataset

`GET /reports/R001/risk`:

```json
{
  "report_id": "R001",
  "report_name": "Capital Adequacy (CRAR) Return – Retail Bank",
  "fault_probability": 0.2971,
  "predicted_faulty": false,
  "risk_level": "Low",
  "model": "RandomForest"
}
```

An unknown report ID returns `404`.

### Risk Levels

`risk_level` is `High` for probability ≥ 0.70, `Medium` for ≥ 0.40, otherwise `Low`. `predicted_faulty` is the model's class prediction (probability above 0.5).

### Health Check

`GET /health`:

```json
{
  "status": "healthy",
  "service": "financial-reporting-risk-api",
  "version": "2.0.0",
  "model_loaded": true,
  "model": "RandomForest"
}
```

If no trained model is found, `status` is `degraded`, `detail` explains what is missing, and the prediction endpoints return `503`.

## Run Tests

```bash
python -m pytest -v
```

The tests need no prepared data: they generate their own datasets in temporary folders. They cover data generation (reproducibility and generation rules), feature engineering, target simulation, model selection, end-to-end pipeline runs on small and fully generated data, and the API: successful predictions, consistency between `POST /report` and the training features, invalid input, unknown reports and applications, and behaviour when no model is trained.

## Modelling Note

All source data is synthetic. On top of it, `src/target_creation.py` combines engineered risk signals (complexity, frequency, criticality, SLA pressure, application stability, data quality, manual processing, control weakness, dependency complexity and fault history) into `Fault_Risk_Score`, converts it into `Fault_Probability`, and samples `Faulty_Report` from that probability. `Faulty_Report` is therefore a simulated outcome, not an observed historical one. The model learns patterns in this simulated target, and its metrics should not be read as validated real-world fault prediction performance.

`Fault_Risk_Score` and `Fault_Probability` are excluded from model features to avoid target leakage.

## Reproducibility

Every random step uses a fixed seed and its own random generator, so the whole chain from data to model is reproducible:

| Step | Seed |
| --- | --- |
| Report master | 42 |
| Application master | 43 |
| Report dependencies | 44 |
| Target noise / target sampling | 46 / 101 |
| Train/test split, cross-validation folds, models | 42 |

## Future Improvements

- Train on observed historical fault outcomes instead of a simulated target.
- Add structured logging and improved error handling.
- Introduce persistent storage for report metrics and risk assessments.
- Containerize the application with Docker.
- Add API authentication and deployment configuration.

## Disclaimer

This project is for educational and portfolio purposes. The data, model and predictions are illustrative and should not be used to make actual financial, regulatory, or operational risk decisions.
