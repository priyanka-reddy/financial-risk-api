"""Report-to-application dependency generation."""
import random

import numpy as np
import pandas as pd

SEED = 44
TARGET_ROWS = 1350
MIN_DEPENDENCIES = 3
MAX_DEPENDENCIES = 18

# Preferred application types per report domain, most relevant first.
DOMAIN_APP_PREFS = {
    "Capital": ["Risk Engine", "Finance / GL", "Data Warehouse", "Regulatory Reporting", "ETL / Data Integration"],
    "Liquidity": ["Treasury / Trading", "Risk Engine", "Data Warehouse", "ETL / Data Integration", "Regulatory Reporting"],
    "Credit Risk": ["Core Banking", "Risk Engine", "Data Warehouse", "ETL / Data Integration", "Finance / GL", "Regulatory Reporting"],
    "Market Risk": ["Treasury / Trading", "Risk Engine", "Data Warehouse", "ETL / Data Integration", "Regulatory Reporting"],
    "Treasury": ["Treasury / Trading", "Finance / GL", "Data Warehouse", "ETL / Data Integration", "Regulatory Reporting"],
    "Operational Risk": ["Core Banking", "Payments", "Data Warehouse", "ETL / Data Integration", "Regulatory Reporting"],
    "Technology Risk": ["Middleware / API", "Core Banking", "Payments", "Data Warehouse", "ETL / Data Integration", "Regulatory Reporting"],
    "Cyber Risk": ["Customer / KYC", "Middleware / API", "Payments", "Core Banking", "Data Warehouse", "Regulatory Reporting"],
    "AML": ["Customer / KYC", "Payments", "Core Banking", "Data Warehouse", "ETL / Data Integration", "Regulatory Reporting"],
    "Compliance": ["Customer / KYC", "Core Banking", "Finance / GL", "Data Warehouse", "Regulatory Reporting"],
    "Finance": ["Finance / GL", "Core Banking", "Data Warehouse", "ETL / Data Integration", "Regulatory Reporting"],
    "Statistical": ["Core Banking", "Finance / GL", "Data Warehouse", "ETL / Data Integration", "Regulatory Reporting"],
}
COMPLEX_DOMAINS = ["Capital", "Credit Risk", "AML", "Finance", "Liquidity"]

SOURCE_APP_TYPES = ["Core Banking", "Payments", "Customer / KYC", "Finance / GL", "Treasury / Trading"]
PROCESSING_APP_TYPES = ["ETL / Data Integration", "Risk Engine", "Middleware / API", "Data Warehouse"]
HEAVY_PROCESSING_TYPES = ["Risk Engine", "ETL / Data Integration", "Data Warehouse"]


def calculate_dependency_count(report, rng):
    """Initial number of dependencies for a report, from its complexity."""
    count = 4
    if report["Criticality"] == "High":
        count += 2
    if report["Frequency"] == "Daily":
        count += 3
    elif report["Frequency"] == "Weekly":
        count += 2
    elif report["Frequency"] == "Monthly":
        count += 1
    elements = report["Number_of_Data_Elements"]
    if elements > 2200:
        count += 4
    elif elements > 1400:
        count += 2
    if report["Domain"] in COMPLEX_DOMAINS:
        count += 1
    count += rng.choice([-1, 0, 0, 1])
    return max(MIN_DEPENDENCIES, min(MAX_DEPENDENCIES, count))


def allocate_dependency_counts(reports, rng, np_rng, target_rows=TARGET_ROWS):
    """Per-report dependency counts summing exactly to ``target_rows``.

    Extra dependencies go preferentially to more complex reports; any surplus is
    removed from randomly chosen reports above the minimum.
    """
    counts = [calculate_dependency_count(report, rng) for _, report in reports.iterrows()]
    complexity = [
        (report["Criticality"] == "High") * 2
        + (report["Frequency"] == "Daily") * 2
        + (report["Number_of_Data_Elements"] / 1000)
        for _, report in reports.iterrows()
    ]

    while sum(counts) < target_rows:
        candidates = [i for i, count in enumerate(counts) if count < MAX_DEPENDENCIES]
        if not candidates:
            raise ValueError("Cannot reach target row count.")
        weights = np.array([complexity[i] for i in candidates], dtype=float)
        weights = weights / weights.sum()
        counts[np_rng.choice(candidates, p=weights)] += 1

    while sum(counts) > target_rows:
        candidates = [i for i, count in enumerate(counts) if count > MIN_DEPENDENCIES]
        if not candidates:
            raise ValueError("Cannot reduce to target row count.")
        counts[rng.choice(candidates)] -= 1
    return counts


def application_selection_probabilities(apps, domain):
    """Selection probability of each application for a report in ``domain``."""
    preferred_types = DOMAIN_APP_PREFS[domain]
    scores = []
    for _, app in apps.iterrows():
        score = 1.0
        if app["Application_Type"] in preferred_types:
            score += 5.0 - preferred_types.index(app["Application_Type"]) * 0.5
        if app["Regulatory_Role"] == "Core":
            score += 2.0
        elif app["Regulatory_Role"] == "Supporting":
            score += 1.0
        if app["Business_Criticality"] == "High":
            score += 0.8
        scores.append(score)
    probabilities = np.array(scores, dtype=float)
    probabilities /= probabilities.sum()
    return probabilities


def select_applications(apps, probabilities, count, rng, np_rng):
    """Sample ``count`` distinct applications, ensuring a Regulatory Reporting one where possible."""
    selected_indices = np_rng.choice(apps.index, size=count, replace=False, p=probabilities)
    selected = apps.loc[selected_indices].copy()

    if not (selected["Application_Type"] == "Regulatory Reporting").any():
        candidates = apps[
            (apps["Application_Type"] == "Regulatory Reporting")
            & (~apps.index.isin(selected_indices))
        ]
        if not candidates.empty:
            replacement = candidates.sample(n=1, random_state=rng.randint(1, 100000))
            selected.iloc[-1] = replacement.iloc[0]
    return selected


def assign_dependency_type(app_type, rng):
    if app_type in SOURCE_APP_TYPES:
        return rng.choices(["Source", "Processing"], weights=[0.75, 0.25])[0]
    if app_type in PROCESSING_APP_TYPES:
        return rng.choices(["Processing", "Source"], weights=[0.80, 0.20])[0]
    if app_type == "Regulatory Reporting":
        return "Reporting"
    return rng.choice(["Source", "Processing", "Reporting"])


def generate_transformations(dep_type, app, np_rng):
    if dep_type == "Source":
        return np_rng.randint(0, 4)
    if dep_type == "Processing":
        base = 4 if app["Application_Type"] in HEAVY_PROCESSING_TYPES else 2
        base += app["Manual_Processing_Level"]
        return int(np.clip(np_rng.poisson(base), 2, 18))
    return np_rng.randint(1, 6)


def generate_reconciliation_checks(dep_type, report, np_rng):
    if dep_type == "Source":
        return np_rng.randint(1, 4)
    if dep_type == "Processing":
        base = 3 + (1 if report["Criticality"] == "High" else 0)
        return int(np.clip(np_rng.poisson(base), 1, 9))
    return np_rng.randint(1, 5)


def generate_manual_touchpoints(app, np_rng):
    level = app["Manual_Processing_Level"]
    if level == 0:
        return int(np_rng.choice([0, 1], p=[0.85, 0.15]))
    if level == 1:
        return np_rng.randint(1, 3)
    if level == 2:
        return np_rng.randint(2, 5)
    return np_rng.randint(4, 8)


def validate_dependencies(dependency_df, reports, apps, target_rows=TARGET_ROWS):
    checks = {
        f"expected {target_rows} rows": len(dependency_df) == target_rows,
        "every report has dependencies": dependency_df["Report_ID"].nunique() == reports["Report_ID"].nunique(),
        "all applications exist": dependency_df["Application_ID"].isin(apps["Application_ID"]).all(),
        "all reports exist": dependency_df["Report_ID"].isin(reports["Report_ID"]).all(),
        "no duplicate report-application pairs": not dependency_df.duplicated(subset=["Report_ID", "Application_ID"]).any(),
        "unique dependency IDs": dependency_df["Dependency_ID"].is_unique,
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f"Generated dependencies failed validation: {failed}")


def generate_report_dependencies(reports, apps, target_rows=TARGET_ROWS, seed=SEED):
    """Generate ``target_rows`` report-to-application dependencies for the given report and application masters."""
    reports = reports.reset_index(drop=True)
    apps = apps.reset_index(drop=True)
    rng = random.Random(seed)
    np_rng = np.random.RandomState(seed)

    counts = allocate_dependency_counts(reports, rng, np_rng, target_rows)
    probabilities_by_domain = {}

    rows = []
    for report_index, report in reports.iterrows():
        domain = report["Domain"]
        if domain not in probabilities_by_domain:
            probabilities_by_domain[domain] = application_selection_probabilities(apps, domain)
        selected = select_applications(apps, probabilities_by_domain[domain], counts[report_index], rng, np_rng)

        for _, app in selected.iterrows():
            dep_type = assign_dependency_type(app["Application_Type"], rng)
            rows.append({
                "Dependency_ID": f"D{len(rows) + 1:04d}",
                "Report_ID": report["Report_ID"],
                "Application_ID": app["Application_ID"],
                "Dependency_Type": dep_type,
                "Transformation_Count": generate_transformations(dep_type, app, np_rng),
                "Reconciliation_Checks": generate_reconciliation_checks(dep_type, report, np_rng),
                "Manual_Touchpoints": generate_manual_touchpoints(app, np_rng),
            })

    dependency_df = pd.DataFrame(rows)
    validate_dependencies(dependency_df, reports, apps, target_rows)
    return dependency_df
