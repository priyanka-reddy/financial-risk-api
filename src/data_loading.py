from pathlib import Path
import pandas as pd

def load_source_data(data_dir="data/raw"):
    """Load report, application and report-dependency master datasets."""
    data_dir = Path(data_dir)
    paths = {
        "reports": data_dir / "report_master_150.csv",
        "applications": data_dir / "application_master_500.csv",
        "dependencies": data_dir / "report_dependency_1350.csv",
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Required source CSV files were not found:\n" + "\n".join(missing)
            + "\nPlace the three source files in data/raw/."
        )
    return (
        pd.read_csv(paths["reports"]),
        pd.read_csv(paths["applications"]),
        pd.read_csv(paths["dependencies"]),
    )
