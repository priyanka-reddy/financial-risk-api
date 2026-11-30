from pathlib import Path
import joblib

from src.data_loading import load_source_data
from src.feature_engineering import aggregate_application_dependencies, build_report_modeling_dataset
from src.target_creation import create_fault_target
from src.preprocessing import prepare_features, build_preprocessors
from src.modeling import build_models, cross_validate_models
from src.evaluation import evaluate_model
from src.risk_scoring import score_reports, build_risk_summaries

def main():
    for folder in ["data/processed", "outputs/models", "outputs/metrics", "outputs/predictions"]:
        Path(folder).mkdir(parents=True, exist_ok=True)

    report_df, app_df, dep_df = load_source_data()
    _, report_agg, extra_features = aggregate_application_dependencies(app_df, dep_df)
    model_df = build_report_modeling_dataset(report_df, report_agg, extra_features)
    model_df = create_fault_target(model_df)
    model_df.to_csv("data/processed/report_modeling_dataset_rebuilt.csv", index=False)

    X, y, X_train, X_test, y_train, y_test, numeric_cols, categorical_cols = prepare_features(model_df)
    preprocessor_lr, preprocessor_tree = build_preprocessors(numeric_cols, categorical_cols)
    models = build_models(preprocessor_lr, preprocessor_tree)

    cv_results = cross_validate_models(models, X_train, y_train)
    cv_results.to_csv("outputs/metrics/cross_validation_results.csv", index=False)

    # The original notebook selected XGBoost as its final model.
    final_model = models["XGBoost"]
    final_model.fit(X_train, y_train)
    metrics, y_pred, y_prob, confusion, report = evaluate_model(final_model, X_test, y_test)
    metrics.to_csv("outputs/metrics/test_metrics.csv")
    Path("outputs/metrics/classification_report.txt").write_text(report, encoding="utf-8")
    joblib.dump(final_model, "outputs/models/final_xgboost_pipeline.joblib")

    results_df = score_reports(final_model, X, model_df)
    top_reports, domain_summary, band_summary = build_risk_summaries(results_df)
    results_df.to_csv("outputs/predictions/reg_reporting_fault_predictions_scored.csv", index=False)
    top_reports.to_csv("outputs/predictions/top_risky_reports.csv", index=False)
    domain_summary.to_csv("outputs/metrics/risk_by_domain.csv")
    band_summary.to_csv("outputs/metrics/risk_band_summary.csv")
    print("Pipeline completed.")
    print("Cross-validation results:\n", cv_results.to_string(index=False))
    print("Test metrics:\n", metrics.to_string())

if __name__ == "__main__":
    main()
