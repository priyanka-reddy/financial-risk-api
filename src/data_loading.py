from pathlib import Path

import pandas as pd

from src.config import PROJECT_ROOT, SOURCE_FILES


def load_source_data(data_dir=PROJECT_ROOT / "data" / "raw"):
    """Load the report, application and report-dependency master datasets.

    Returns a ``(reports, applications, dependencies)`` tuple of DataFrames.
    """
    data_dir = Path(data_dir)
    paths = {key: data_dir / filename for key, filename in SOURCE_FILES.items()}
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Required source CSV files were not found:\n"
            + "\n".join(missing)
            + f"\nRun `python generate_data.py` to create them, or place the three source files in {data_dir}."
        )
    return tuple(pd.read_csv(paths[key]) for key in ("reports", "applications", "dependencies"))
