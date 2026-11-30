"""Report master generation: SLA hours, data-element counts and historical fault rates."""
import random

import numpy as np
import pandas as pd

SEED = 42

CATALOGUE_COLUMNS = [
    "Report_ID", "Base_Report_Type", "Report_Name", "Regulator",
    "Domain", "Business_Segment", "Frequency", "Criticality",
]

# SLA range (hours) by reporting frequency.
FREQ_SLA = {
    "Daily": (2, 10),
    "Weekly": (12, 36),
    "Monthly": (24, 72),
    "Quarterly": (48, 120),
    "Annual": (120, 240),
}

# Base data-element range by domain.
DOMAIN_RANGES = {
    "Capital": (900, 2400),
    "Liquidity": (700, 1800),
    "Credit Risk": (1000, 3000),
    "Market Risk": (500, 1500),
    "Treasury": (400, 1300),
    "Operational Risk": (250, 900),
    "Technology Risk": (300, 1100),
    "Cyber Risk": (350, 1200),
    "AML": (800, 2200),
    "Compliance": (600, 1800),
    "Finance": (1200, 3200),
    "Statistical": (300, 1400),
}

# Larger, consolidated or international segments carry more data elements.
SEGMENT_MULTIPLIERS = {
    "Consolidated Bank": 1.25,
    "Consolidated Group": 1.25,
    "Consolidated Treasury": 1.20,
    "International Treasury": 1.15,
    "International Branches": 1.15,
    "Foreign Currency Book": 1.15,
    "Corporate Portfolio": 1.10,
    "Corporate Banking": 1.10,
    "Enterprise-wide": 1.10,
    "Treasury Entity": 1.10,
    "Enterprise Compliance": 1.05,
}

CRITICALITY_ELEMENT_MULTIPLIER = {"High": 1.15, "Medium": 1.00, "Low": 0.85}

FREQUENCY_FAULT_ADJUSTMENT = {
    "Daily": 0.010,
    "Weekly": 0.006,
    "Monthly": 0.000,
    "Quarterly": 0.004,
    "Annual": 0.003,
}
HIGH_FAULT_DOMAINS = ["Capital", "Credit Risk", "AML", "Finance", "Liquidity"]
TECH_FAULT_DOMAINS = ["Technology Risk", "Cyber Risk"]


def generate_sla(freq, criticality, rng):
    minimum, maximum = FREQ_SLA[freq]
    sla = rng.randint(minimum, maximum)
    if criticality == "High":
        sla = max(minimum, int(sla * 0.9))
    elif criticality == "Low":
        sla = min(maximum, int(sla * 1.1))
    return sla


def generate_elements(domain, criticality, segment, rng):
    minimum, maximum = DOMAIN_RANGES[domain]
    base = rng.randint(minimum, maximum)
    return int(round(
        base * CRITICALITY_ELEMENT_MULTIPLIER[criticality] * SEGMENT_MULTIPLIERS.get(segment, 1.0)
    ))


def generate_fault_rate(freq, criticality, domain, elements, np_rng):
    rate = 0.015
    if criticality == "High":
        rate += 0.020
    elif criticality == "Low":
        rate -= 0.005
    rate += FREQUENCY_FAULT_ADJUSTMENT[freq]
    if domain in HIGH_FAULT_DOMAINS:
        rate += 0.006
    elif domain in TECH_FAULT_DOMAINS:
        rate += 0.003
    rate += min(elements / 100000, 0.03)
    rate += np_rng.normal(0, 0.006)
    return round(float(np.clip(rate, 0.005, 0.15)), 3)


def _validate_catalogue(catalogue):
    missing = [c for c in CATALOGUE_COLUMNS if c not in catalogue.columns]
    if missing:
        raise ValueError(f"Report catalogue is missing columns: {missing}")
    if not catalogue["Report_ID"].is_unique:
        raise ValueError("Report catalogue has duplicate Report_IDs")
    for column, allowed in [("Domain", DOMAIN_RANGES), ("Frequency", FREQ_SLA),
                            ("Criticality", CRITICALITY_ELEMENT_MULTIPLIER)]:
        unknown = sorted(set(catalogue[column]) - set(allowed))
        if unknown:
            raise ValueError(f"Report catalogue has unsupported {column} values: {unknown}")


def generate_report_master(catalogue, seed=SEED):
    """Add simulated ``SLA_Hours``, ``Number_of_Data_Elements`` and ``Historical_Fault_Rate`` to the catalogue."""
    _validate_catalogue(catalogue)
    rng = random.Random(seed)
    np_rng = np.random.RandomState(seed)

    rows = []
    for report in catalogue[CATALOGUE_COLUMNS].to_dict("records"):
        sla = generate_sla(report["Frequency"], report["Criticality"], rng)
        elements = generate_elements(report["Domain"], report["Criticality"], report["Business_Segment"], rng)
        fault_rate = generate_fault_rate(report["Frequency"], report["Criticality"], report["Domain"], elements, np_rng)
        rows.append({**report, "SLA_Hours": sla, "Number_of_Data_Elements": elements,
                     "Historical_Fault_Rate": fault_rate})
    return pd.DataFrame(rows)
