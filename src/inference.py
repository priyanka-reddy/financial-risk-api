"""Load the trained pipeline and score reports for the API.

Request data goes through the same feature engineering used in training
(:func:`src.feature_engineering.build_features`), so predictions for an API
request match what the training pipeline would produce for the same report.
"""
import json
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd

from src.config import SOURCE_FILES, ProjectPaths
from src.feature_engineering import build_features
from src.pipeline import FINAL_MODEL_FILE, SELECTED_MODEL_FILE
from src.preprocessing import DROP_COLUMNS
from src.risk_scoring import assign_risk_band

PROCESSED_DATASET_FILE = "report_modeling_dataset_rebuilt.csv"


class ModelNotAvailableError(RuntimeError):
    """The trained model or the data it needs is missing; run ``python run_pipeline.py`` first."""


class UnknownApplicationError(ValueError):
    def __init__(self, application_ids):
        self.application_ids = sorted(application_ids)
        super().__init__(f"Unknown application IDs: {', '.join(self.application_ids)}")


@dataclass
class Prediction:
    fault_probability: float
    predicted_faulty: bool
    risk_level: str


class FaultRiskPredictor:
    """Wraps the fitted pipeline plus the reference data needed to build features."""

    def __init__(self, model, applications, known_reports, model_name):
        self.model = model
        self.applications = applications
        self.known_reports = known_reports.set_index("Report_ID", drop=False)
        self.model_name = model_name
        self.feature_columns = list(model.feature_names_in_)

    @classmethod
    def load(cls, paths=None):
        paths = paths or ProjectPaths.from_root()
        required = {
            "trained model": paths.models / FINAL_MODEL_FILE,
            "application master": paths.raw_data / SOURCE_FILES["applications"],
            "processed modelling dataset": paths.processed_data / PROCESSED_DATASET_FILE,
        }
        missing = [f"{label} ({path})" for label, path in required.items() if not path.exists()]
        if missing:
            raise ModelNotAvailableError(
                "Missing " + "; ".join(missing) + ". Run `python run_pipeline.py` to train the model."
            )
        metadata_path = paths.metrics / SELECTED_MODEL_FILE
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
        return cls(
            model=joblib.load(required["trained model"]),
            applications=pd.read_csv(required["application master"]),
            known_reports=pd.read_csv(required["processed modelling dataset"]),
            model_name=metadata.get("selected_model", "unknown"),
        )

    def _predict(self, features):
        X = features.reindex(columns=self.feature_columns)
        probability = float(self.model.predict_proba(X)[0, 1])
        return Prediction(
            fault_probability=probability,
            predicted_faulty=bool(self.model.predict(X)[0]),
            risk_level=assign_risk_band(probability),
        )

    def predict_report(self, report, dependencies):
        """Score one report.

        ``report`` maps report-master column names to values (``None`` for unknown);
        ``dependencies`` is a list of dicts with dependency-file column names.
        """
        unknown = {d["Application_ID"] for d in dependencies} - set(self.applications["Application_ID"])
        if unknown:
            raise UnknownApplicationError(unknown)
        report_df = pd.DataFrame([{k: (np.nan if v is None else v) for k, v in report.items()}])
        dep_df = pd.DataFrame(dependencies).assign(Report_ID=report["Report_ID"])
        return self._predict(build_features(report_df, self.applications, dep_df))

    def predict_known_report(self, report_id):
        """Score a report already in the processed modelling dataset; ``None`` if it is not there."""
        if report_id not in self.known_reports.index:
            return None
        row = self.known_reports.loc[[report_id]]
        return row["Report_Name"].iloc[0], self._predict(row.drop(columns=DROP_COLUMNS, errors="ignore"))
