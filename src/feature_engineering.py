import numpy as np
import pandas as pd

# Numeric aggregations of the dependency/application join, per report.
_NUMERIC_AGGREGATIONS = {
    "Total_Transformation_Count": ("Transformation_Count", "sum"),
    "Max_Transformation_Count": ("Transformation_Count", "max"),
    "Total_Reconciliation_Checks": ("Reconciliation_Checks", "sum"),
    "Total_Manual_Touchpoints": ("Manual_Touchpoints", "sum"),
    "Avg_App_Incident_Count": ("Incident_Count_12M", "mean"),
    "Max_App_Incident_Count": ("Incident_Count_12M", "max"),
    "Total_Incident_Count_12M": ("Incident_Count_12M", "sum"),
    "Total_Sev1_Incident_Count_12M": ("Sev1_Incident_Count_12M", "sum"),
    "Avg_App_Availability": ("Average_Availability_Pct", "mean"),
    "Avg_Data_Quality_Score": ("Data_Quality_Score", "mean"),
    "Avg_Control_Maturity": ("Control_Maturity", "mean"),
    "Avg_Manual_Processing_Level": ("Manual_Processing_Level", "mean"),
    "Total_Privileged_User_Count": ("Privileged_User_Count", "sum"),
    "Avg_Number_of_Interfaces": ("Number_of_Interfaces", "mean"),
    "Max_Number_of_Interfaces": ("Number_of_Interfaces", "max"),
}

# Count features: new column -> boolean condition on the joined rows.
_DEPENDENCY_TYPE_COUNTS = {
    "Source_Dependency_Count": lambda d: d["Dependency_Type"] == "Source",
    "Processing_Dependency_Count": lambda d: d["Dependency_Type"] == "Processing",
    "Reporting_Dependency_Count": lambda d: d["Dependency_Type"] == "Reporting",
}
_APPLICATION_COUNTS = {
    "Core_App_Count": lambda d: d["Regulatory_Role"] == "Core",
    "Supporting_App_Count": lambda d: d["Regulatory_Role"] == "Supporting",
    "High_Manual_App_Count": lambda d: d["Manual_Processing_Level"] > 1,
    "Regulatory_App_Count": lambda d: d["Regulatory_Application"] == "Yes",
}

# Share features: new column -> count column, divided by the number of unique dependent
# applications. Counts are per dependency row (as in the notebook), so a share can exceed 1
# when a report depends on the same application more than once.
_SHARE_FEATURES = {
    "Pct_Core_Regulatory_Apps": "Core_App_Count",
    "Pct_Supporting_Apps": "Supporting_App_Count",
    "Pct_High_Manual_Apps": "High_Manual_App_Count",
    "Pct_Regulatory_Apps": "Regulatory_App_Count",
}


def aggregate_application_dependencies(app_df, dep_df):
    """Join application attributes to dependencies and aggregate to one row per report."""
    dep_app = dep_df.merge(app_df, on="Application_ID", how="left")
    flags = dep_app.assign(**{
        name: condition(dep_app).astype(int)
        for name, condition in {**_DEPENDENCY_TYPE_COUNTS, **_APPLICATION_COUNTS}.items()
    })
    grouped = flags.groupby("Report_ID")

    report_features = pd.concat(
        [
            grouped["Application_ID"].nunique().rename("Number_of_Dependent_Applications"),
            grouped[list(_DEPENDENCY_TYPE_COUNTS)].sum(),
            grouped.agg(**_NUMERIC_AGGREGATIONS),
            grouped[list(_APPLICATION_COUNTS)].sum(),
        ],
        axis=1,
    )
    return report_features.reset_index()


def build_report_modeling_dataset(report_df, report_features):
    """Combine the report master with report-level dependency features."""
    model_df = report_df.merge(report_features, on="Report_ID", how="left")
    denominator = model_df["Number_of_Dependent_Applications"].replace(0, np.nan)
    for share_col, count_col in _SHARE_FEATURES.items():
        model_df[share_col] = model_df[count_col] / denominator
    return model_df


def build_features(report_df, app_df, dep_df):
    """Build the full report-level feature table from the three source datasets."""
    return build_report_modeling_dataset(report_df, aggregate_application_dependencies(app_df, dep_df))
