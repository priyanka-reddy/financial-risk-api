import numpy as np
import pandas as pd
import pytest

from src.config import SOURCE_FILES

DOMAINS = ["Capital", "Liquidity", "AML", "Finance", "Statistical"]


def make_source_data(n_reports=60, n_apps=40, n_deps=240, seed=0):
    """Small synthetic stand-ins for the three source CSVs (same schema, random values)."""
    rng = np.random.default_rng(seed)
    report_ids = [f"R{i:03d}" for i in range(n_reports)]
    app_ids = [f"A{i:03d}" for i in range(n_apps)]
    reports = pd.DataFrame({
        "Report_ID": report_ids,
        "Report_Name": [f"Report {i}" for i in range(n_reports)],
        "Domain": rng.choice(DOMAINS, n_reports),
        "Frequency": rng.choice(["Daily", "Weekly", "Monthly", "Quarterly", "Annual"], n_reports),
        "Criticality": rng.choice(["High", "Medium", "Low"], n_reports),
        "SLA_Hours": rng.integers(4, 72, n_reports),
        "Number_of_Data_Elements": rng.integers(100, 3000, n_reports),
        "Historical_Fault_Rate": rng.uniform(0.01, 0.1, n_reports),
    })
    apps = pd.DataFrame({
        "Application_ID": app_ids,
        "Incident_Count_12M": rng.integers(0, 15, n_apps),
        "Sev1_Incident_Count_12M": rng.integers(0, 3, n_apps),
        "Number_of_Interfaces": rng.integers(5, 100, n_apps),
        "Average_Availability_Pct": rng.uniform(99.5, 99.99, n_apps),
        "Manual_Processing_Level": rng.integers(0, 4, n_apps),
        "Data_Quality_Score": rng.integers(60, 100, n_apps),
        "Control_Maturity": rng.integers(1, 6, n_apps),
        "Privileged_User_Count": rng.integers(1, 50, n_apps),
        "Regulatory_Role": rng.choice(["Core", "Supporting", "Peripheral"], n_apps),
        "Regulatory_Application": rng.choice(["Yes", "No"], n_apps),
    })
    # Every report gets at least one dependency.
    deps = pd.DataFrame({
        "Report_ID": np.concatenate([report_ids, rng.choice(report_ids, n_deps - n_reports)]),
        "Application_ID": rng.choice(app_ids, n_deps),
        "Dependency_Type": rng.choice(["Source", "Processing", "Reporting"], n_deps),
        "Transformation_Count": rng.integers(0, 10, n_deps),
        "Reconciliation_Checks": rng.integers(0, 8, n_deps),
        "Manual_Touchpoints": rng.integers(0, 6, n_deps),
    })
    return reports, apps, deps


@pytest.fixture
def source_data():
    return make_source_data()


@pytest.fixture
def raw_data_dir(tmp_path, source_data):
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    for df, key in zip(source_data, ("reports", "applications", "dependencies")):
        df.to_csv(raw / SOURCE_FILES[key], index=False)
    return raw
