from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hotel_curator.pipeline import run_pipeline  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Hotel Curator ML pipeline end-to-end.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT / "configs" / "pipeline.yaml"),
        help="Path to pipeline yaml config.",
    )
    parser.add_argument(
        "--input-csv",
        type=str,
        required=True,
        help="Path to TripAdvisor reviews csv.",
    )
    parser.add_argument(
        "--processed-dir",
        type=str,
        default=str(ROOT / "data" / "processed"),
        help="Output directory for intermediate/final csv outputs.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=str,
        default=str(ROOT / "artifacts"),
        help="Output directory for trained model artifacts.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = run_pipeline(
        config_path=args.config,
        input_csv=args.input_csv,
        processed_dir=args.processed_dir,
        artifacts_dir=args.artifacts_dir,
    )
    print("Pipeline completed.")
    print(f"Reviews: {len(outputs['reviews'])}")
    print(f"Sentences: {len(outputs['sentences'])}")
    print(f"LLM labels: {len(outputs['llm_labels'])}")
    print(f"Hotel-attribute tiers: {len(outputs['hotel_attribute_tiers'])}")


if __name__ == "__main__":
    main()

