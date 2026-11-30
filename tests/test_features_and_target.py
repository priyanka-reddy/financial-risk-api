import pandas as pd
import pytest

from src.data_loading import load_source_data
from src.feature_engineering import aggregate_application_dependencies, build_features
from src.target_creation import create_fault_target


def test_load_source_data_reports_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="report_master_150.csv"):
        load_source_data(tmp_path)


def test_load_source_data_reads_all_three(raw_data_dir, source_data):
    loaded = load_source_data(raw_data_dir)
    assert [len(df) for df in loaded] == [len(df) for df in source_data]


def test_aggregation_counts_on_known_input():
    apps = pd.DataFrame({
        "Application_ID": ["A1", "A2"],
        "Incident_Count_12M": [2, 4], "Sev1_Incident_Count_12M": [0, 1],
        "Number_of_Interfaces": [10, 20], "Average_Availability_Pct": [99.0, 99.5],
        "Manual_Processing_Level": [1, 3], "Data_Quality_Score": [80, 90],
        "Control_Maturity": [2, 4], "Privileged_User_Count": [5, 7],
        "Regulatory_Role": ["Core", "Supporting"], "Regulatory_Application": ["Yes", "No"],
    })
    deps = pd.DataFrame({
        "Report_ID": ["R1", "R1", "R1"],
        "Application_ID": ["A1", "A2", "A2"],
        "Dependency_Type": ["Source", "Processing", "Processing"],
        "Transformation_Count": [1, 2, 3], "Reconciliation_Checks": [1, 1, 1], "Manual_Touchpoints": [0, 1, 2],
    })
    row = aggregate_application_dependencies(apps, deps).iloc[0]
    assert row["Number_of_Dependent_Applications"] == 2
    assert row["Source_Dependency_Count"] == 1
    assert row["Processing_Dependency_Count"] == 2
    assert row["Reporting_Dependency_Count"] == 0
    assert row["Total_Transformation_Count"] == 6
    assert row["Max_Transformation_Count"] == 3
    assert row["Core_App_Count"] == 1
    assert row["High_Manual_App_Count"] == 2  # counted per dependency row, as in the notebook


def test_build_features_one_row_per_report(source_data):
    model_df = build_features(*source_data)
    assert len(model_df) == len(source_data[0])
    assert model_df["Report_ID"].is_unique
    # Not capped at 1: the notebook counts dependency rows over unique applications.
    assert (model_df["Pct_Core_Regulatory_Apps"] >= 0).all()


def test_fault_target_is_deterministic_and_bounded(source_data):
    model_df = build_features(*source_data)
    first, second = create_fault_target(model_df), create_fault_target(model_df)
    pd.testing.assert_frame_equal(first, second)
    assert first["Fault_Probability"].between(0.01, 0.90).all()
    assert set(first["Faulty_Report"].unique()) <= {0, 1}
    assert "Faulty_Report" not in model_df  # input is not mutated


def test_fault_target_rejects_reports_without_dependencies(source_data):
    reports, apps, deps = source_data
    deps = deps[deps["Report_ID"] != "R000"]
    with pytest.raises(ValueError, match="R000"):
        create_fault_target(build_features(reports, apps, deps))
