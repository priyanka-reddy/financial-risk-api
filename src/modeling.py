from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
import pandas as pd

def build_models(preprocessor_lr, preprocessor_tree):
    return {
        "LogisticRegression": Pipeline([
            ("preprocessor", preprocessor_lr),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
        ]),
        "RandomForest": Pipeline([
            ("preprocessor", preprocessor_tree),
            ("model", RandomForestClassifier(
                n_estimators=300, max_depth=6, min_samples_leaf=3, random_state=42
            ))
        ]),
        "XGBoost": Pipeline([
            ("preprocessor", preprocessor_tree),
            ("model", XGBClassifier(
                n_estimators=300, max_depth=4, learning_rate=0.05,
                subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
                random_state=42, eval_metric="logloss"
            ))
        ])
    }


def cross_validate_models(models, X_train, y_train):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "roc_auc": "roc_auc", "precision": "precision", "recall": "recall",
        "f1": "f1", "pr_auc": "average_precision"
    }
    rows = []
    for name, model in models.items():
        scores = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        rows.append({
            "Model": name,
            "ROC_AUC_Mean": scores["test_roc_auc"].mean(),
            "Precision_Mean": scores["test_precision"].mean(),
            "Recall_Mean": scores["test_recall"].mean(),
            "F1_Mean": scores["test_f1"].mean(),
            "PR_AUC_Mean": scores["test_pr_auc"].mean()
        })
    return pd.DataFrame(rows).sort_values("ROC_AUC_Mean", ascending=False)
