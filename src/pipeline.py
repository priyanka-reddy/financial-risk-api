"""End-to-end pipeline: build features, simulate target, compare models, then evaluate and score with the best."""
import json
import logging
from dataclasses import dataclass

import joblib
import pandas as pd

from src.config import SELECTION_METRIC, ProjectPaths
from src.data_loading import load_source_data
from src.evaluation import EvaluationResult, evaluate_model
from src.feature_engineering import build_features
from src.modeling import build_models, cross_validate_models, select_best_model
from src.preprocessing import prepare_features
from src.risk_scoring import build_risk_summaries, score_reports
from src.target_creation import create_fault_target

logger = logging.getLogger(__name__)

FINAL_MODEL_FILE = "final_model_pipeline.joblib"
SELECTED_MODEL_FILE = "selected_model.json"


@dataclass
class PipelineResult:
    selected_model: str
    cv_results: pd.DataFrame
    evaluation: EvaluationResult


def build_modeling_dataset(paths):
    """Load source data, engineer report-level features and add the synthetic target."""
    report_df, app_df, dep_df = load_source_data(paths.raw_data)
    model_df = create_fault_target(build_features(report_df, app_df, dep_df))
    model_df.to_csv(paths.processed_data / "report_modeling_dataset_rebuilt.csv", index=False)
    return model_df


def train_and_evaluate(model_df, paths):
    """Cross-validate all candidates, fit the best one on the training set and evaluate it on the holdout set."""
    features = prepare_features(model_df)
    models = build_models(features.numeric_cols, features.categorical_cols)

    cv_results = cross_validate_models(models, features.X_train, features.y_train, rank_by=SELECTION_METRIC)
    cv_results.to_csv(paths.metrics / "cross_validation_results.csv", index=False)

    selected_name = select_best_model(cv_results)
    score_col = f"{SELECTION_METRIC}_Mean"
    logger.info("Selected %s (cross-validated %s = %.4f)", selected_name, score_col, cv_results[score_col].iloc[0])

    final_model = models[selected_name]
    final_model.fit(features.X_train, features.y_train)
    evaluation = evaluate_model(final_model, features.X_test, features.y_test)
    evaluation.metrics.to_csv(paths.metrics / "test_metrics.csv")
    (paths.metrics / "classification_report.txt").write_text(evaluation.report, encoding="utf-8")
    (paths.metrics / SELECTED_MODEL_FILE).write_text(json.dumps({
        "selected_model": selected_name,
        "selection_metric": score_col,
        "cv_score": float(cv_results[score_col].iloc[0]),
    }, indent=2), encoding="utf-8")
    joblib.dump(final_model, paths.models / FINAL_MODEL_FILE)
    return final_model, features, PipelineResult(selected_name, cv_results, evaluation)


def score_and_summarise(final_model, features, model_df, paths):
    """Score every report and write the risk summaries."""
    results_df = score_reports(final_model, features.X, model_df)
    top_reports, domain_summary, band_summary = build_risk_summaries(results_df)
    results_df.to_csv(paths.predictions / "reg_reporting_fault_predictions_scored.csv", index=False)
    top_reports.to_csv(paths.predictions / "top_risky_reports.csv", index=False)
    domain_summary.to_csv(paths.metrics / "risk_by_domain.csv")
    band_summary.to_csv(paths.metrics / "risk_band_summary.csv")
    return results_df


def run_pipeline(paths=None):
    """Run every stage and return a :class:`PipelineResult`."""
    paths = paths or ProjectPaths.from_root()
    paths.create_output_dirs()

    logger.info("Building modelling dataset from %s", paths.raw_data)
    model_df = build_modeling_dataset(paths)

    logger.info("Comparing candidate models")
    final_model, features, result = train_and_evaluate(model_df, paths)

    logger.info("Scoring reports with %s", result.selected_model)
    score_and_summarise(final_model, features, model_df, paths)
    return result
