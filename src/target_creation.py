"""Synthetic fault-target simulation reproduced from the original notebook.

The target is simulated from engineered risk signals, not observed historical
fault outcomes. All weights, mappings and seeds are kept identical to the
notebook so that the generated target is reproducible.
"""
import numpy as np
import pandas as pd

NOISE_SEED = 46
SAMPLING_SEED = 101
NOISE_STD = 0.18

FREQUENCY_RISK = {"Daily": 1.0, "Weekly": 0.7, "Monthly": 0.35, "Quarterly": 0.2, "Annual": 0.1}
CRITICALITY_RISK = {"High": 1.0, "Medium": 0.5, "Low": 0.15}

# Weighted z-score components: {column: weight}. A negative weight means a higher value lowers risk.
COMPLEXITY = {
    "Number_of_Data_Elements": 0.30,
    "Number_of_Dependent_Applications": 0.20,
    "Total_Transformation_Count": 0.20,
    "Total_Reconciliation_Checks": 0.15,
    "Total_Manual_Touchpoints": 0.15,
}
APP_STABILITY = {
    "Avg_App_Incident_Count": 0.35,
    "Max_App_Incident_Count": 0.20,
    "Total_Sev1_Incident_Count_12M": 0.25,
    "Avg_App_Availability": -0.20,
}
DATA_QUALITY = {"Avg_Data_Quality_Score": -0.65, "Pct_High_Manual_Apps": 0.35}
MANUAL_PROCESS = {"Avg_Manual_Processing_Level": 0.55, "Total_Manual_Touchpoints": 0.45}
CONTROL_WEAKNESS = {
    "Avg_Control_Maturity": -0.60,
    "Total_Privileged_User_Count": 0.25,
    "Avg_Number_of_Interfaces": 0.15,
}
DEPENDENCY_COMPLEXITY = {
    "Processing_Dependency_Count": 0.40,
    "Reporting_Dependency_Count": 0.20,
    "Max_Transformation_Count": 0.20,
    "Pct_Core_Regulatory_Apps": 0.20,
}
SLA = {"SLA_Hours": -1.0}
HISTORY = {"Historical_Fault_Rate": 0.35}

# Additive domain overlay on the risk score.
DOMAIN_SCORE_OVERLAY = {
    "Capital": 0.10, "Liquidity": 0.08, "Credit Risk": 0.10, "AML": 0.12,
    "Finance": 0.09, "Market Risk": 0.06, "Treasury": 0.05, "Technology Risk": 0.04,
    "Cyber Risk": 0.05, "Operational Risk": 0.03, "Compliance": 0.04, "Statistical": 0.00,
}
# Additive domain adjustment on the probability.
DOMAIN_PROBABILITY_ADJUSTMENT = {
    "AML": 0.03, "Credit Risk": 0.02, "Capital": 0.015, "Liquidity": 0.015,
    "Finance": 0.01, "Market Risk": 0.005, "Treasury": 0.0, "Technology Risk": 0.0,
    "Cyber Risk": 0.005, "Operational Risk": -0.005, "Compliance": 0.0, "Statistical": -0.01,
}

# Probability calibration.
CENTER_QUANTILE = 0.82
LOGISTIC_SCALE = 1.9
PROBABILITY_BOUNDS = (0.01, 0.85)
ADJUSTED_PROBABILITY_BOUNDS = (0.01, 0.90)


def zscore(series):
    """Population z-score; a constant series maps to zeros."""
    s = series.astype(float)
    std = s.std(ddof=0)
    if std == 0:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - s.mean()) / std


def weighted_zscore(df, weights):
    """Sum of ``weight * zscore(column)`` over the given ``{column: weight}`` mapping."""
    return sum(weight * zscore(df[column]) for column, weight in weights.items())


def compute_fault_risk_score(model_df, noise):
    """Combine the engineered risk components into the raw fault-risk score."""
    weighted_components = [
        (0.24, weighted_zscore(model_df, COMPLEXITY)),
        (0.10, model_df["Frequency"].map(FREQUENCY_RISK).astype(float)),
        (0.08, model_df["Criticality"].map(CRITICALITY_RISK).astype(float)),
        (0.06, weighted_zscore(model_df, SLA)),
        (0.20, weighted_zscore(model_df, APP_STABILITY)),
        (0.12, weighted_zscore(model_df, DATA_QUALITY)),
        (0.10, weighted_zscore(model_df, MANUAL_PROCESS)),
        (0.08, weighted_zscore(model_df, CONTROL_WEAKNESS)),
        (0.07, weighted_zscore(model_df, DEPENDENCY_COMPLEXITY)),
        (0.05, weighted_zscore(model_df, HISTORY)),
    ]
    score = sum(weight * component for weight, component in weighted_components)
    return score + model_df["Domain"].map(DOMAIN_SCORE_OVERLAY).fillna(0.0) + noise


def score_to_probability(score, domain):
    """Map risk scores to fault probabilities with a logistic curve and a domain adjustment."""
    score = np.asarray(score)
    center = np.quantile(score, CENTER_QUANTILE)
    prob = 1 / (1 + np.exp(-(score - center) * LOGISTIC_SCALE))
    prob = np.clip(prob, *PROBABILITY_BOUNDS)
    domain_adj = domain.map(DOMAIN_PROBABILITY_ADJUSTMENT).fillna(0.0).to_numpy()
    return np.clip(prob + domain_adj, *ADJUSTED_PROBABILITY_BOUNDS)


def create_fault_target(model_df):
    """Add the synthetic ``Fault_Risk_Score``, ``Fault_Probability`` and ``Faulty_Report`` columns."""
    model_df = model_df.copy()
    noise = np.random.RandomState(NOISE_SEED).normal(0, NOISE_STD, len(model_df))
    model_df["Fault_Risk_Score"] = compute_fault_risk_score(model_df, noise)

    if model_df["Fault_Risk_Score"].isna().any():
        bad = model_df.loc[model_df["Fault_Risk_Score"].isna(), "Report_ID"].tolist()
        raise ValueError(
            "Fault risk score is undefined for reports with missing inputs "
            f"(e.g. no application dependencies): {bad}"
        )

    prob = score_to_probability(model_df["Fault_Risk_Score"], model_df["Domain"])
    model_df["Fault_Probability"] = prob
    model_df["Faulty_Report"] = np.random.RandomState(SAMPLING_SEED).binomial(1, prob)
    return model_df
