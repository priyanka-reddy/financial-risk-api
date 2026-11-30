"""Generate the synthetic source datasets (reports, applications, dependencies) used for training."""
import argparse

from src.config import PROJECT_ROOT
from src.data_generation import REPORT_CATALOGUE, generate_source_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=PROJECT_ROOT / "data" / "raw",
                        help="Where to write the three CSVs (default: data/raw)")
    parser.add_argument("--catalogue", default=REPORT_CATALOGUE,
                        help="Report catalogue CSV (default: data/reference/report_catalogue.csv)")
    args = parser.parse_args()

    reports, applications, dependencies = generate_source_data(args.output_dir, args.catalogue)
    print(f"Wrote to {args.output_dir}:")
    print(f"  reports:      {len(reports)} rows")
    print(f"  applications: {len(applications)} rows")
    print(f"  dependencies: {len(dependencies)} rows")
    print("Dependency types:", dependencies["Dependency_Type"].value_counts().to_dict())


if __name__ == "__main__":
    main()
