import pandas as pd

def assign_risk_band(probability):
    if probability >= 0.70:
        return "High"
    if probability >= 0.40:
        return "Medium"
    return "Low"


def score_reports(model, X, model_df):
    results = model_df.copy()
    results["Predicted_Fault_Probability"] = model.predict_proba(X)[:, 1]
    results["Predicted_Fault_Class"] = model.predict(X)
    results["Risk_Band"] = results["Predicted_Fault_Probability"].apply(assign_risk_band)
    return results


def build_risk_summaries(results_df):
    top_risky_reports = results_df.sort_values(
        "Predicted_Fault_Probability", ascending=False
    )[[
        "Report_ID", "Report_Name", "Domain", "Frequency", "Criticality",
        "Predicted_Fault_Probability", "Risk_Band", "Faulty_Report"
    ]].head(25)
    risk_by_domain = results_df.groupby("Domain").agg(
        Avg_Predicted_Risk=("Predicted_Fault_Probability", "mean"),
        Fault_Rate=("Faulty_Report", "mean"),
        Report_Count=("Report_ID", "count")
    ).sort_values("Avg_Predicted_Risk", ascending=False)
    summary_cols = [
        "Number_of_Dependent_Applications", "Total_Transformation_Count",
        "Total_Reconciliation_Checks", "Total_Manual_Touchpoints",
        "Avg_App_Incident_Count", "Avg_Data_Quality_Score", "Avg_Control_Maturity"
    ]
    risk_band_summary = results_df.groupby("Risk_Band")[summary_cols].mean()
    return top_risky_reports, risk_by_domain, risk_band_summary
