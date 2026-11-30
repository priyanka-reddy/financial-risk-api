from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)


@dataclass
class EvaluationResult:
    metrics: pd.DataFrame
    y_pred: np.ndarray
    y_prob: np.ndarray
    confusion: np.ndarray
    report: str


def evaluate_model(model, X_test, y_test):
    """Score a fitted classifier on a holdout set."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1": f1_score(y_test, y_pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_test, y_prob),
        "PR_AUC": average_precision_score(y_test, y_prob),
    }
    return EvaluationResult(
        metrics=pd.DataFrame(metrics, index=["Test_Set"]).T,
        y_pred=y_pred,
        y_prob=y_prob,
        confusion=confusion_matrix(y_test, y_pred),
        report=classification_report(y_test, y_pred, zero_division=0),
    )
