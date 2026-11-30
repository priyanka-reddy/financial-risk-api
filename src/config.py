"""Central project configuration: paths, column names, seeds and thresholds."""
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RANDOM_STATE = 42

# Source files expected in the raw data directory.
SOURCE_FILES = {
    "reports": "report_master_150.csv",
    "applications": "application_master_500.csv",
    "dependencies": "report_dependency_1350.csv",
}

# Modelling columns.
TARGET = "Faulty_Report"
ID_COLUMNS = ["Report_ID", "Report_Name"]
# Columns generated while simulating the target; using them as features would leak the target.
LEAKAGE_COLUMNS = ["Fault_Risk_Score", "Fault_Probability"]

# Cross-validation metric used to rank candidate models; the best one becomes the final model.
# One of: ROC_AUC, Precision, Recall, F1, PR_AUC.
SELECTION_METRIC = "ROC_AUC"

# Risk bands: (minimum probability, label), checked from highest to lowest.
RISK_BANDS = [(0.70, "High"), (0.40, "Medium")]
DEFAULT_RISK_BAND = "Low"
TOP_N_RISKY_REPORTS = 25


@dataclass(frozen=True)
class ProjectPaths:
    """Input and output locations for a pipeline run."""

    raw_data: Path
    processed_data: Path
    models: Path
    metrics: Path
    predictions: Path
    figures: Path

    @classmethod
    def from_root(cls, root=PROJECT_ROOT, data_dir=None, output_dir=None):
        root = Path(root)
        data_dir = Path(data_dir) if data_dir else root / "data"
        output_dir = Path(output_dir) if output_dir else root / "outputs"
        return cls(
            raw_data=data_dir / "raw",
            processed_data=data_dir / "processed",
            models=output_dir / "models",
            metrics=output_dir / "metrics",
            predictions=output_dir / "predictions",
            figures=output_dir / "figures",
        )

    def create_output_dirs(self):
        for folder in (self.processed_data, self.models, self.metrics, self.predictions, self.figures):
            folder.mkdir(parents=True, exist_ok=True)
