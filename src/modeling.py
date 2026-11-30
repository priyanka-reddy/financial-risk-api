import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import RANDOM_STATE, SELECTION_METRIC
from src.preprocessing import build_preprocessor

CV_SCORING = {
    "ROC_AUC": "roc_auc",
    "Precision": "precision",
    "Recall": "recall",
    "F1": "f1",
    "PR_AUC": "average_precision",
}


def _estimators():
    """Candidate estimators and whether each needs scaled numeric inputs."""
    return {
        "LogisticRegression": (
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
            True,
        ),
        "RandomForest": (
            RandomForestClassifier(
                n_estimators=300, max_depth=6, min_samples_leaf=3, random_state=RANDOM_STATE
            ),
            False,
        ),
        "XGBoost": (
            XGBClassifier(
                n_estimators=300, max_depth=4, learning_rate=0.05,
                subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
                random_state=RANDOM_STATE, eval_metric="logloss",
            ),
            False,
        ),
    }


def build_models(numeric_cols, categorical_cols):
    """Build one preprocessing + estimator pipeline per candidate model."""
    return {
        name: Pipeline([
            ("preprocessor", build_preprocessor(numeric_cols, categorical_cols, scale_numeric=scale)),
            ("model", estimator),
        ])
        for name, (estimator, scale) in _estimators().items()
    }


def cross_validate_models(models, X_train, y_train, n_splits=5, rank_by=SELECTION_METRIC):
    """Stratified k-fold comparison of models, best first by mean ``rank_by`` score.

    Ties keep the order in which the candidates were defined.
    """
    if rank_by not in CV_SCORING:
        raise ValueError(f"Unknown selection metric {rank_by!r}; choose one of {list(CV_SCORING)}")
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, model in models.items():
        scores = cross_validate(model, X_train, y_train, cv=cv, scoring=CV_SCORING, n_jobs=-1)
        rows.append({"Model": name, **{f"{metric}_Mean": scores[f"test_{metric}"].mean() for metric in CV_SCORING}})
    return (
        pd.DataFrame(rows)
        .sort_values(f"{rank_by}_Mean", ascending=False, kind="stable")
        .reset_index(drop=True)
    )


def select_best_model(cv_results):
    """Name of the top-ranked model in :func:`cross_validate_models` output."""
    return cv_results["Model"].iloc[0]
