import numpy as np
import pandas as pd

def zscore(series):
    s = series.astype(float)
    std = s.std(ddof=0)
    if std == 0:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - s.mean()) / std


def create_fault_target(model_df):
    """
    Reproduce the notebook's synthetic fault-risk score, probability and binary
    target. The target is simulated from engineered risk signals, not observed
    historical fault outcomes.
    """
    model_df = model_df.copy()

    complexity_score = (
        0.30 * zscore(model_df["Number_of_Data_Elements"])
        + 0.20 * zscore(model_df["Number_of_Dependent_Applications"])
        + 0.20 * zscore(model_df["Total_Transformation_Count"])
        + 0.15 * zscore(model_df["Total_Reconciliation_Checks"])
        + 0.15 * zscore(model_df["Total_Manual_Touchpoints"])
    )
    freq_risk = model_df["Frequency"].map({
        "Daily": 1.0, "Weekly": 0.7, "Monthly": 0.35,
        "Quarterly": 0.2, "Annual": 0.1
    }).astype(float)
    crit_risk = model_df["Criticality"].map({
        "High": 1.0, "Medium": 0.5, "Low": 0.15
    }).astype(float)
    sla_risk = -zscore(model_df["SLA_Hours"])

    app_stability_risk = (
        0.35 * zscore(model_df["Avg_App_Incident_Count"])
        + 0.20 * zscore(model_df["Max_App_Incident_Count"])
        + 0.25 * zscore(model_df["Total_Sev1_Incident_Count_12M"])
        + 0.20 * (-zscore(model_df["Avg_App_Availability"]))
    )
    data_quality_risk = (
        0.65 * (-zscore(model_df["Avg_Data_Quality_Score"]))
        + 0.35 * zscore(model_df["Pct_High_Manual_Apps"])
    )
    manual_process_risk = (
        0.55 * zscore(model_df["Avg_Manual_Processing_Level"])
        + 0.45 * zscore(model_df["Total_Manual_Touchpoints"])
    )
    control_weakness_risk = (
        0.60 * (-zscore(model_df["Avg_Control_Maturity"]))
        + 0.25 * zscore(model_df["Total_Privileged_User_Count"])
        + 0.15 * zscore(model_df["Avg_Number_of_Interfaces"])
    )
    dependency_complexity_risk = (
        0.40 * zscore(model_df["Processing_Dependency_Count"])
        + 0.20 * zscore(model_df["Reporting_Dependency_Count"])
        + 0.20 * zscore(model_df["Max_Transformation_Count"])
        + 0.20 * zscore(model_df["Pct_Core_Regulatory_Apps"])
    )
    history_signal = 0.35 * zscore(model_df["Historical_Fault_Rate"])
    domain_overlay = model_df["Domain"].map({
        "Capital": 0.10, "Liquidity": 0.08, "Credit Risk": 0.10,
        "AML": 0.12, "Finance": 0.09, "Market Risk": 0.06,
        "Treasury": 0.05, "Technology Risk": 0.04, "Cyber Risk": 0.05,
        "Operational Risk": 0.03, "Compliance": 0.04, "Statistical": 0.00
    }).fillna(0.0)

    np.random.seed(46)
    noise = np.random.normal(0, 0.18, len(model_df))
    model_df["Fault_Risk_Score"] = (
        0.24 * complexity_score + 0.10 * freq_risk + 0.08 * crit_risk
        + 0.06 * sla_risk + 0.20 * app_stability_risk
        + 0.12 * data_quality_risk + 0.10 * manual_process_risk
        + 0.08 * control_weakness_risk + 0.07 * dependency_complexity_risk
        + 0.05 * history_signal + domain_overlay + noise
    )

    score = model_df["Fault_Risk_Score"].values
    center = np.quantile(score, 0.82)
    scale = 1.9
    prob = 1 / (1 + np.exp(-(score - center) * scale))
    prob = np.clip(prob, 0.01, 0.85)
    domain_adj = model_df["Domain"].map({
        "AML": 0.03, "Credit Risk": 0.02, "Capital": 0.015,
        "Liquidity": 0.015, "Finance": 0.01, "Market Risk": 0.005,
        "Treasury": 0.0, "Technology Risk": 0.0, "Cyber Risk": 0.005,
        "Operational Risk": -0.005, "Compliance": 0.0, "Statistical": -0.01
    }).fillna(0.0).values
    prob = np.clip(prob + domain_adj, 0.01, 0.90)

    np.random.seed(101)
    model_df["Fault_Probability"] = prob
    model_df["Faulty_Report"] = np.random.binomial(1, prob)
    return model_df
