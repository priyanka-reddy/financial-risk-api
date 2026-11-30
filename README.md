# Financial Reporting Risk API

A REST API built with Python and FastAPI that predicts the likelihood of faults in regulatory reports using a trained machine-learning model.

## Overview

Regulatory reports depend on many upstream applications, data transformations, reconciliations and manual steps. Weaknesses in any of these (unstable applications, poor data quality, immature controls, heavy manual processing) raise the chance that a report is submitted with errors.

The project has two parts:

1. **ML pipeline** (`src/`, `run_pipeline.py`): builds report-level features from report, application and dependency master data; compares Logistic Regression, Random Forest and XGBoost with stratified cross-validation; trains the best model; evaluates it on a holdout set; and scores every report.
2. **API** (`main.py`): loads the trained model and serves predictions for new reports and for reports already in the source data.

**Note:** The model is trained on a *synthetic* fault target (see [Modelling Note](#modelling-note)). Its predictions are illustrative and are not a validated financial or regulatory risk model.

## Features

- REST API built with FastAPI, with input validation using Pydantic
- Fault probability, predicted fault class and Low / Medium / High risk level per report
- Automatic model selection: the candidate with the best cross-validated score is served
- The same feature engineering is used for training and for API requests
- Clear `503` responses and a `degraded` health status when no trained model is available
- Automated pipeline, model and API tests using pytest, on synthetic data

## Technology Stack

- Python 3.11
- FastAPI, Pydantic, Uvicorn
- pandas, NumPy, scikit-learn, XGBoost
- pytest, HTTPX

## Project Structure

```text
financial-risk-api/
├── main.py                  # FastAPI app
├── run_pipeline.py          # Train / evaluate / score (CLI)
├── src/
│   ├── config.py            # Paths, column names, seeds, selection metric, risk bands
│   ├── pipeline.py          # End-to-end training pipeline
│   ├── inference.py         # Model loading and prediction for the API
│   ├── data_loading.py
│   ├── feature_engineering.py
│   ├── target_creation.py
│   ├── preprocessing.py
│   ├── modeling.py
│   ├── evaluation.py
│   ├── explainability.py
│   └── risk_scoring.py
├── data/
│   ├── raw/                 # Input master CSV files (not committed)
│   └── processed/           # Generated modelling dataset
├── outputs/                 # Trained model, metrics, predictions (not committed)
├── notebooks/
├── tests/
├── pyproject.toml           # pytest configuration
├── requirements.txt
└── README.md
```

## Setup and Installation

Activate the Conda environment and install the requirements:

```bash
conda activate financial-risk-api
pip install -r requirements.txt
```

## Input Data

Place these three source files in `data/raw/`:

- `report_master_150.csv`
- `application_master_500.csv`
- `report_dependency_1350.csv`

They are not included in the repository.

## Train the Model

```bash
python run_pipeline.py
# or with custom locations (data dir must contain raw/):
python run_pipeline.py --data-dir path/to/data --output-dir path/to/outputs
```

This writes the trained model to `outputs/models/final_model_pipeline.joblib`, the selected model's name and score to `outputs/metrics/selected_model.json`, plus cross-validation and test metrics, and scored predictions.

The ranking metric is `SELECTION_METRIC` in `src/config.py` (default `ROC_AUC`; also `PR_AUC`, `F1`, `Precision` or `Recall`). Selection uses only cross-validation on the training data, so the holdout test metrics remain an unbiased estimate for the chosen model.

## Run the API

Train the model first, then from the project directory run:

```bash
python -m uvicorn main:app --reload
```

The API will be available at `http://127.0.0.1:8000`, with interactive documentation at `http://127.0.0.1:8000/docs`.

To serve a model trained into non-default locations, set `RISK_API_DATA_DIR` and/or `RISK_API_OUTPUT_DIR` to the same directories passed to `run_pipeline.py`.

## Endpoints

| Method | Path | Description |
| --- | --- | --- |
| GET | `/` | Service status message |
| GET | `/health` | Health check; reports whether the model is loaded and which model it is |
| POST | `/report` | Predict fault risk for a report from its attributes and application dependencies |
| GET | `/reports/{report_id}/risk` | Predict fault risk for a report that is in the source data |

### Example Request

`POST /report`. The fields `report_id`, `base_report_type`, `regulator` and `business_segment` are optional. Each `application_id` must exist in the application master file; the API looks up that application's incident, availability, data-quality and control attributes.

```json
{
  "report_id": "R151",
  "report_name": "LCR Daily Return",
  "domain": "Liquidity",
  "frequency": "Daily",
  "criticality": "High",
  "sla_hours": 12,
  "number_of_data_elements": 1800,
  "historical_fault_rate": 0.06,
  "regulator": "Reserve Bank of India",
  "dependencies": [
    {
      "application_id": "A047",
      "dependency_type": "Source",
      "transformation_count": 4,
      "reconciliation_checks": 2,
      "manual_touchpoints": 1
    }
  ]
}
```

Validation: `frequency` is one of `Daily`, `Weekly`, `Monthly`, `Quarterly`, `Annual`; `criticality` is `High`, `Medium` or `Low`; `dependency_type` is `Source`, `Processing` or `Reporting`; counts are non-negative; `historical_fault_rate` is between 0 and 1; at least one dependency is required. Invalid input or an unknown application ID returns `422`.

### Example Response

```json
{
  "report_id": "R151",
  "report_name": "LCR Daily Return",
  "fault_probability": 0.5402,
  "predicted_faulty": true,
  "risk_level": "Medium",
  "model": "RandomForest"
}
```

`risk_level` is `High` for probability ≥ 0.70, `Medium` for ≥ 0.40, otherwise `Low`.

## Run Tests

```bash
python -m pytest -v
```

The tests generate small synthetic datasets with the same schema as the source files, so they do not need the real CSVs. They cover feature engineering, target simulation, model selection, an end-to-end pipeline run, and the API: successful predictions, consistency between `POST /report` and the training features, invalid input, unknown reports and applications, and behaviour when no model is trained.

## Modelling Note

The original notebook constructs `Fault_Risk_Score`, converts it into `Fault_Probability`, and samples `Faulty_Report` from that probability. `Faulty_Report` is therefore a synthetic target generated from engineered risk assumptions, not an independently observed historical outcome. The model learns patterns in this simulated target, and its metrics should not be read as validated real-world fault prediction performance.

`Fault_Risk_Score` and `Fault_Probability` are excluded from model features to avoid target leakage.

## Reproducibility

Random seeds from the original notebook are retained (using local random generators rather than the global NumPy seed) in target creation and model configuration. Model hyperparameters and risk-band cut-offs are also retained.

## Future Improvements

- Train on observed historical fault outcomes instead of a simulated target.
- Add structured logging and improved error handling.
- Introduce persistent storage for report metrics and risk assessments.
- Containerize the application with Docker.
- Add API authentication and deployment configuration.

## Disclaimer

This project is for educational and portfolio purposes. The model and its predictions are illustrative and should not be used to make actual financial, regulatory, or operational risk decisions.
