"""Application master generation: technology, stability, data-quality and control attributes."""
import random

import numpy as np
import pandas as pd

SEED = 43
N_APPS = 500

APPLICATION_TYPES = [
    "Data Warehouse", "ETL / Data Integration", "Core Banking", "Risk Engine", "Finance / GL",
    "Regulatory Reporting", "Treasury / Trading", "Payments", "Middleware / API", "Customer / KYC",
]
APPLICATION_TYPE_WEIGHTS = [0.14, 0.14, 0.10, 0.10, 0.12, 0.10, 0.08, 0.08, 0.08, 0.06]

REGULATORY_ROLES = ["Core", "Supporting", "Indirect", "None"]
REGULATORY_ROLE_WEIGHTS = [0.18, 0.38, 0.24, 0.20]

CRITICALITY_LEVELS = ["High", "Medium", "Low"]
CRITICALITY_WEIGHTS = [0.28, 0.50, 0.22]

VENDORS = [
    "Oracle", "SAP", "Temenos", "Murex", "FIS", "In-house",
    "Infosys Finacle", "TCS BaNCS", "Microsoft", "IBM",
]
HOSTING_MODELS = ["On-Prem", "Private Cloud", "Hybrid", "Public Cloud"]

INTERFACE_RANGES = {
    "Data Warehouse": (25, 120),
    "ETL / Data Integration": (20, 90),
    "Core Banking": (30, 110),
    "Risk Engine": (15, 60),
    "Finance / GL": (15, 70),
    "Regulatory Reporting": (10, 45),
    "Treasury / Trading": (20, 80),
    "Payments": (25, 95),
    "Middleware / API": (30, 140),
    "Customer / KYC": (8, 40),
}
CHANGE_LAMBDA = {
    "Data Warehouse": 10,
    "ETL / Data Integration": 14,
    "Core Banking": 9,
    "Risk Engine": 11,
    "Finance / GL": 8,
    "Regulatory Reporting": 12,
    "Treasury / Trading": 13,
    "Payments": 15,
    "Middleware / API": 16,
    "Customer / KYC": 7,
}
DATA_VOLUME_RANGES = {
    "Data Warehouse": (300, 2500),
    "ETL / Data Integration": (120, 1200),
    "Core Banking": (250, 1800),
    "Risk Engine": (80, 700),
    "Finance / GL": (40, 400),
    "Regulatory Reporting": (30, 250),
    "Treasury / Trading": (70, 900),
    "Payments": (200, 2200),
    "Middleware / API": (60, 800),
    "Customer / KYC": (20, 180),
}
MANUAL_HEAVY_TYPES = ["Finance / GL", "Regulatory Reporting", "Customer / KYC"]
HIGH_PRIVILEGE_TYPES = ["Data Warehouse", "Middleware / API", "Core Banking"]


def _generate_application(i, rng, np_rng):
    """One application record. The order of random draws is fixed; changing it changes the dataset."""
    app_type = rng.choices(APPLICATION_TYPES, weights=APPLICATION_TYPE_WEIGHTS)[0]
    regulatory_role = rng.choices(REGULATORY_ROLES, weights=REGULATORY_ROLE_WEIGHTS)[0]
    criticality = rng.choices(CRITICALITY_LEVELS, weights=CRITICALITY_WEIGHTS)[0]
    age = rng.randint(1, 20)

    # Incidents grow with age, criticality and regulatory involvement.
    base_lambda = 1.5 + (0.35 * age)
    if criticality == "High":
        base_lambda += 1.8
    if regulatory_role in ["Core", "Supporting"]:
        base_lambda += 1.2
    incidents = np_rng.poisson(base_lambda)

    sev1_probability = 0.08 if criticality == "High" else 0.05
    sev1_incidents = min(incidents, np_rng.binomial(max(incidents, 1), sev1_probability))

    min_interfaces, max_interfaces = INTERFACE_RANGES[app_type]
    interfaces = rng.randint(min_interfaces, max_interfaces)
    if regulatory_role == "Core":
        interfaces = int(interfaces * 1.15)

    app_change_lambda = CHANGE_LAMBDA[app_type]
    if criticality == "High":
        app_change_lambda += 2
    if regulatory_role == "Core":
        app_change_lambda += 1
    change_count = max(np_rng.poisson(app_change_lambda), 1)

    availability = (
        99.97
        - incidents * 0.018
        - sev1_incidents * 0.05
        - change_count * 0.004
        + np_rng.normal(0, 0.05)
    )
    availability = round(np.clip(availability, 97.5, 99.99), 2)

    manual_level = 0
    if age >= 12:
        manual_level += 1
    if app_type in MANUAL_HEAVY_TYPES:
        manual_level += 1
    if regulatory_role == "Core" and app_type == "Regulatory Reporting":
        manual_level += 1
    manual_level += np_rng.binomial(1, 0.15)
    manual_level = min(manual_level, 3)

    control_maturity = 3
    if criticality == "High":
        control_maturity += 1
    if regulatory_role == "Core":
        control_maturity += 1
    if age >= 15:
        control_maturity -= 1
    control_maturity += rng.choice([-1, 0, 0, 0, 1])
    control_maturity = int(np.clip(control_maturity, 1, 5))

    data_quality = (
        95
        - incidents * 0.8
        - manual_level * 5
        - max(age - 10, 0) * 0.6
        + control_maturity * 3
        + np_rng.normal(0, 4)
    )
    data_quality = round(np.clip(data_quality, 45, 100), 2)

    min_volume, max_volume = DATA_VOLUME_RANGES[app_type]
    data_volume = rng.randint(min_volume, max_volume)
    if regulatory_role == "Core":
        data_volume = int(data_volume * 1.15)

    if criticality == "High":
        privileged_users = rng.randint(5, 18)
    elif criticality == "Medium":
        privileged_users = rng.randint(2, 10)
    else:
        privileged_users = rng.randint(1, 5)
    if app_type in HIGH_PRIVILEGE_TYPES:
        privileged_users += rng.randint(0, 3)

    return {
        "Application_ID": f"A{i:03d}",
        "Application_Name": f"{app_type} Platform {i:03d}",
        "Application_Type": app_type,
        "Business_Criticality": criticality,
        "Technology_Age_Years": age,
        "Incident_Count_12M": incidents,
        "Sev1_Incident_Count_12M": sev1_incidents,
        "Number_of_Interfaces": interfaces,
        "Average_Availability_Pct": availability,
        "Change_Count_12M": change_count,
        "Manual_Processing_Level": manual_level,
        "Data_Quality_Score": data_quality,
        "Control_Maturity": control_maturity,
        "Data_Volume_GB_Per_Day": data_volume,
        "Privileged_User_Count": privileged_users,
        "Regulatory_Role": regulatory_role,
        "Regulatory_Application": "Yes" if regulatory_role in ["Core", "Supporting"] else "No",
        "Vendor": rng.choice(VENDORS),
        "Hosting_Model": rng.choice(HOSTING_MODELS),
    }


def generate_application_master(n_apps=N_APPS, seed=SEED):
    """Generate ``n_apps`` application records with IDs ``A001``, ``A002``, ..."""
    rng = random.Random(seed)
    np_rng = np.random.RandomState(seed)
    return pd.DataFrame([_generate_application(i, rng, np_rng) for i in range(1, n_apps + 1)])
