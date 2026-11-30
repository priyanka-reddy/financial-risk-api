import json

import joblib
import pandas as pd

from src.config import ProjectPaths
from src.explainability import get_feature_importance
from src.feature_engineering import build_features
from src.modeling import build_models, select_best_model
from src.pipeline import run_pipeline
from src.preprocessing import prepare_features
from src.target_creation import create_fault_target


def test_models_do_not_share_preprocessors(source_data):
    features = prepare_features(create_fault_target(build_features(*source_data)))
    models = build_models(features.numeric_cols, features.categorical_cols)
    preprocessors = [m.named_steps["preprocessor"] for m in models.values()]
    assert len({id(p) for p in preprocessors}) == len(preprocessors)


def test_leakage_columns_are_not_features(source_data):
    features = prepare_features(create_fault_target(build_features(*source_data)))
    for col in ["Fault_Risk_Score", "Fault_Probability", "Faulty_Report", "Report_ID", "Report_Name"]:
        assert col not in features.X.columns


def test_select_best_model_picks_top_ranked():
    cv_results = pd.DataFrame({"Model": ["A", "B", "C"], "ROC_AUC_Mean": [0.6, 0.8, 0.8]})
    ranked = cv_results.sort_values("ROC_AUC_Mean", ascending=False, kind="stable")
    assert select_best_model(ranked) == "B"  # tie with C resolved by candidate order


def test_end_to_end_pipeline_trains_best_model(tmp_path, raw_data_dir):
    paths = ProjectPaths.from_root(data_dir=raw_data_dir.parent, output_dir=tmp_path / "outputs")
    result = run_pipeline(paths)

    assert set(result.cv_results["Model"]) == {"LogisticRegression", "RandomForest", "XGBoost"}
    best = result.cv_results.loc[result.cv_results["ROC_AUC_Mean"].idxmax(), "Model"]
    assert result.selected_model == best
    assert type(joblib.load(paths.models / "final_model_pipeline.joblib").named_steps["model"]).__name__ == {
        "LogisticRegression": "LogisticRegression", "RandomForest": "RandomForestClassifier",
        "XGBoost": "XGBClassifier",
    }[best]
    assert json.loads((paths.metrics / "selected_model.json").read_text())["selected_model"] == best
    assert set(result.evaluation.metrics.index) == {"Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC"}
    expected = [
        paths.processed_data / "report_modeling_dataset_rebuilt.csv",
        paths.models / "final_model_pipeline.joblib",
        paths.metrics / "cross_validation_results.csv",
        paths.metrics / "test_metrics.csv",
        paths.metrics / "classification_report.txt",
        paths.metrics / "risk_by_domain.csv",
        paths.metrics / "risk_band_summary.csv",
        paths.predictions / "reg_reporting_fault_predictions_scored.csv",
        paths.predictions / "top_risky_reports.csv",
    ]
    assert [p for p in expected if not p.exists()] == []


def test_feature_importance_names_align(source_data):
    features = prepare_features(create_fault_target(build_features(*source_data)))
    model = build_models(features.numeric_cols, features.categorical_cols)["XGBoost"]
    model.fit(features.X_train, features.y_train)
    importance = get_feature_importance(model)
    assert len(importance) == model.named_steps["model"].n_features_in_
    assert "Domain_AML" in set(importance["Feature"])
