import numpy as np
import pandas as pd

def aggregate_application_dependencies(app_df, dep_df):
    """Join application attributes to dependencies and aggregate at report level."""
    dep_app = dep_df.merge(app_df, on="Application_ID", how="left")

    report_agg = dep_app.groupby("Report_ID").agg(
        Number_of_Dependent_Applications=("Application_ID", "nunique"),
        Source_Dependency_Count=("Dependency_Type", lambda s: (s == "Source").sum()),
        Processing_Dependency_Count=("Dependency_Type", lambda s: (s == "Processing").sum()),
        Reporting_Dependency_Count=("Dependency_Type", lambda s: (s == "Reporting").sum()),
        Total_Transformation_Count=("Transformation_Count", "sum"),
        Max_Transformation_Count=("Transformation_Count", "max"),
        Total_Reconciliation_Checks=("Reconciliation_Checks", "sum"),
        Total_Manual_Touchpoints=("Manual_Touchpoints", "sum"),
        Avg_App_Incident_Count=("Incident_Count_12M", "mean"),
        Max_App_Incident_Count=("Incident_Count_12M", "max"),
        Total_Incident_Count_12M=("Incident_Count_12M", "sum"),
        Total_Sev1_Incident_Count_12M=("Sev1_Incident_Count_12M", "sum"),
        Avg_App_Availability=("Average_Availability_Pct", "mean"),
        Avg_Data_Quality_Score=("Data_Quality_Score", "mean"),
        Avg_Control_Maturity=("Control_Maturity", "mean"),
        Avg_Manual_Processing_Level=("Manual_Processing_Level", "mean"),
        Total_Privileged_User_Count=("Privileged_User_Count", "sum"),
        Avg_Number_of_Interfaces=("Number_of_Interfaces", "mean"),
        Max_Number_of_Interfaces=("Number_of_Interfaces", "max"),
    ).reset_index()

    extra_features = dep_app.groupby("Report_ID").apply(
        lambda x: pd.Series({
            "Core_App_Count": (x["Regulatory_Role"] == "Core").sum(),
            "Supporting_App_Count": (x["Regulatory_Role"] == "Supporting").sum(),
            "High_Manual_App_Count": (x["Manual_Processing_Level"] > 1).sum(),
            "Regulatory_App_Count": (x["Regulatory_Application"] == "Yes").sum(),
        })
    ).reset_index()

    return dep_app, report_agg, extra_features


def build_report_modeling_dataset(report_df, report_agg, extra_features):
    """Combine report master and application-dependency aggregates."""
    model_df = report_df.merge(report_agg, on="Report_ID", how="left")
    model_df = model_df.merge(extra_features, on="Report_ID", how="left")
    denominator = model_df["Number_of_Dependent_Applications"].replace(0, np.nan)
    model_df["Pct_Core_Regulatory_Apps"] = model_df["Core_App_Count"] / denominator
    model_df["Pct_Supporting_Apps"] = model_df["Supporting_App_Count"] / denominator
    model_df["Pct_High_Manual_Apps"] = model_df["High_Manual_App_Count"] / denominator
    model_df["Pct_Regulatory_Apps"] = model_df["Regulatory_App_Count"] / denominator
    return model_df
