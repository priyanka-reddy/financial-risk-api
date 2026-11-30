import numpy as np

from src.config import DEFAULT_RISK_BAND, RISK_BANDS, TARGET, TOP_N_RISKY_REPORTS

TOP_REPORT_COLUMNS = [
    "Report_ID", "Report_Name", "Domain", "Frequency", "Criticality",
    "Predicted_Fault_Probability", "Risk_Band", TARGET,
]
BAND_SUMMARY_COLUMNS = [
    "Number_of_Dependent_Applications", "Total_Transformation_Count",
    "Total_Reconciliation_Checks", "Total_Manual_Touchpoints",
    "Avg_App_Incident_Count", "Avg_Data_Quality_Score", "Avg_Control_Maturity",
]


def assign_risk_band(probability):
    """Risk band label for one probability."""
    for threshold, label in RISK_BANDS:
        if probability >= threshold:
            return label
    return DEFAULT_RISK_BAND


def assign_risk_bands(probabilities):
    """Vectorised :func:`assign_risk_band` for an array or Series of probabilities."""
    probabilities = np.asarray(probabilities)
    return np.select(
        [probabilities >= threshold for threshold, _ in RISK_BANDS],
        [label for _, label in RISK_BANDS],
        default=DEFAULT_RISK_BAND,
    )


def score_reports(model, X, model_df):
    """Attach predicted probability, class and risk band to each report."""
    results = model_df.copy()
    results["Predicted_Fault_Probability"] = model.predict_proba(X)[:, 1]
    results["Predicted_Fault_Class"] = model.predict(X)
    results["Risk_Band"] = assign_risk_bands(results["Predicted_Fault_Probability"])
    return results


def build_risk_summaries(results_df, top_n=TOP_N_RISKY_REPORTS):
    """Return ``(top_risky_reports, risk_by_domain, risk_band_summary)``."""
    top_risky_reports = (
        results_df.sort_values("Predicted_Fault_Probability", ascending=False)[TOP_REPORT_COLUMNS].head(top_n)
    )
    risk_by_domain = results_df.groupby("Domain").agg(
        Avg_Predicted_Risk=("Predicted_Fault_Probability", "mean"),
        Fault_Rate=(TARGET, "mean"),
        Report_Count=("Report_ID", "count"),
    ).sort_values("Avg_Predicted_Risk", ascending=False)
    risk_band_summary = results_df.groupby("Risk_Band")[BAND_SUMMARY_COLUMNS].mean()
    return top_risky_reports, risk_by_domain, risk_band_summary
