"""Financial Reporting Risk API, serving the regulatory-report fault prediction model."""
import logging
import os
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import ProjectPaths
from src.inference import FaultRiskPredictor, ModelNotAvailableError, UnknownApplicationError

API_VERSION = "2.0.0"
logger = logging.getLogger(__name__)


class DependencyInput(BaseModel):
    application_id: str
    dependency_type: Literal["Source", "Processing", "Reporting"]
    transformation_count: int = Field(ge=0)
    reconciliation_checks: int = Field(ge=0)
    manual_touchpoints: int = Field(ge=0)


class ReportInput(BaseModel):
    report_id: str = "NEW"
    report_name: str
    domain: str
    frequency: Literal["Daily", "Weekly", "Monthly", "Quarterly", "Annual"]
    criticality: Literal["High", "Medium", "Low"]
    sla_hours: float = Field(gt=0)
    number_of_data_elements: int = Field(ge=0)
    historical_fault_rate: float = Field(ge=0, le=1)
    base_report_type: Optional[str] = None
    regulator: Optional[str] = None
    business_segment: Optional[str] = None
    dependencies: list[DependencyInput] = Field(min_length=1)

    def to_report_record(self):
        return {
            "Report_ID": self.report_id,
            "Report_Name": self.report_name,
            "Base_Report_Type": self.base_report_type,
            "Regulator": self.regulator,
            "Domain": self.domain,
            "Business_Segment": self.business_segment,
            "Frequency": self.frequency,
            "Criticality": self.criticality,
            "SLA_Hours": self.sla_hours,
            "Number_of_Data_Elements": self.number_of_data_elements,
            "Historical_Fault_Rate": self.historical_fault_rate,
        }

    def to_dependency_records(self):
        return [
            {
                "Application_ID": d.application_id,
                "Dependency_Type": d.dependency_type,
                "Transformation_Count": d.transformation_count,
                "Reconciliation_Checks": d.reconciliation_checks,
                "Manual_Touchpoints": d.manual_touchpoints,
            }
            for d in self.dependencies
        ]


class RiskPrediction(BaseModel):
    report_id: str
    report_name: str
    fault_probability: float
    predicted_faulty: bool
    risk_level: Literal["Low", "Medium", "High"]
    model: str


def _default_paths():
    return ProjectPaths.from_root(
        data_dir=os.environ.get("RISK_API_DATA_DIR"),
        output_dir=os.environ.get("RISK_API_OUTPUT_DIR"),
    )


def create_app(paths=None):
    """Build the API. If the trained model is missing, the app still starts and reports it."""
    app = FastAPI(title="Financial Reporting Risk API", version=API_VERSION)
    try:
        predictor = FaultRiskPredictor.load(paths or _default_paths())
        load_error = None
    except ModelNotAvailableError as exc:
        predictor, load_error = None, str(exc)
        logger.warning("Model not loaded: %s", load_error)

    def require_predictor():
        if predictor is None:
            raise HTTPException(status_code=503, detail=load_error)
        return predictor

    def to_response(report_id, report_name, prediction):
        return RiskPrediction(
            report_id=report_id,
            report_name=report_name,
            fault_probability=round(prediction.fault_probability, 4),
            predicted_faulty=prediction.predicted_faulty,
            risk_level=prediction.risk_level,
            model=predictor.model_name,
        )

    @app.get("/")
    def home():
        return {"message": "Financial Reporting Risk API is running", "status": "success"}

    @app.get("/health")
    def health_check():
        body = {
            "status": "healthy" if predictor else "degraded",
            "service": "financial-reporting-risk-api",
            "version": API_VERSION,
            "model_loaded": predictor is not None,
        }
        if predictor:
            body["model"] = predictor.model_name
        else:
            body["detail"] = load_error
        return body

    @app.post("/report", response_model=RiskPrediction)
    def evaluate_report(report: ReportInput):
        """Predict fault risk for a report described by its attributes and application dependencies."""
        model = require_predictor()
        try:
            prediction = model.predict_report(report.to_report_record(), report.to_dependency_records())
        except UnknownApplicationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return to_response(report.report_id, report.report_name, prediction)

    @app.get("/reports/{report_id}/risk", response_model=RiskPrediction)
    def known_report_risk(report_id: str):
        """Predict fault risk for a report that is in the source data."""
        result = require_predictor().predict_known_report(report_id)
        if result is None:
            raise HTTPException(status_code=404, detail=f"Report {report_id!r} not found")
        report_name, prediction = result
        return to_response(report_id, report_name, prediction)

    return app


app = create_app()
