"""Synthetic source-data generation for the regulatory reporting fault model.

Produces the three source tables the training pipeline reads:

- report master       (``reports.generate_report_master``)
- application master  (``applications.generate_application_master``)
- report dependencies (``dependencies.generate_report_dependencies``)

Report identities (ID, name, type, regulator, domain, segment, frequency,
criticality) come from ``data/reference/report_catalogue.csv``; every other
value is simulated. Each generator has its own seed, so output is reproducible.
"""
from pathlib import Path

import pandas as pd

from src.config import PROJECT_ROOT, SOURCE_FILES
from src.data_generation.applications import generate_application_master
from src.data_generation.dependencies import generate_report_dependencies
from src.data_generation.reports import generate_report_master

REPORT_CATALOGUE = PROJECT_ROOT / "data" / "reference" / "report_catalogue.csv"


def generate_source_data(output_dir=None, catalogue_path=REPORT_CATALOGUE):
    """Generate all three source tables, write them as CSVs and return ``(reports, applications, dependencies)``."""
    output_dir = Path(output_dir) if output_dir else PROJECT_ROOT / "data" / "raw"
    output_dir.mkdir(parents=True, exist_ok=True)

    reports = generate_report_master(pd.read_csv(catalogue_path))
    applications = generate_application_master()
    reports.to_csv(output_dir / SOURCE_FILES["reports"], index=False)
    applications.to_csv(output_dir / SOURCE_FILES["applications"], index=False)

    # Dependencies are built from the tables as written to disk, exactly as the
    # standalone generator did, so CSV round-tripping cannot change the result.
    dependencies = generate_report_dependencies(
        pd.read_csv(output_dir / SOURCE_FILES["reports"]),
        pd.read_csv(output_dir / SOURCE_FILES["applications"]),
    )
    dependencies.to_csv(output_dir / SOURCE_FILES["dependencies"], index=False)
    return reports, applications, dependencies


__all__ = [
    "REPORT_CATALOGUE",
    "generate_application_master",
    "generate_report_dependencies",
    "generate_report_master",
    "generate_source_data",
]
