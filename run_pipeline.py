"""Command-line entry point for the regulatory reporting fault prediction pipeline."""
import argparse
import logging

from src.config import ProjectPaths
from src.pipeline import run_pipeline


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", help="Directory containing raw/ and processed/ (default: ./data)")
    parser.add_argument("--output-dir", help="Directory for models, metrics and predictions (default: ./outputs)")
    return parser.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    result = run_pipeline(ProjectPaths.from_root(data_dir=args.data_dir, output_dir=args.output_dir))
    print("Pipeline completed.")
    print("Cross-validation results:\n", result.cv_results.to_string(index=False))
    print(f"Selected model: {result.selected_model}")
    print("Test metrics:\n", result.evaluation.metrics.to_string())


if __name__ == "__main__":
    main()
