"""Build the current-constituent S&P 500 dataset used by the notebooks."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from notebooks.datasets.sp500_data import build_sp500_artifacts  # noqa: E402


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--period", default="5y", help="Yahoo Finance period")
    parser.add_argument("--top-k", type=int, default=12, help="Graph neighbors")
    parser.add_argument(
        "--min-coverage",
        type=float,
        default=0.95,
        help="Minimum fraction of the union trading calendar",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "SP500" / "raw",
    )
    arguments = parser.parse_args()
    result = build_sp500_artifacts(
        arguments.output_dir,
        period=arguments.period,
        top_k=arguments.top_k,
        min_coverage=arguments.min_coverage,
        progress_callback=lambda message: print(message, flush=True),
    )
    print(
        "Built S&P 500 artifacts: "
        f"{result['retained_count']}/{result['requested_count']} symbols, "
        f"{result['start_date']} to {result['end_date']}"
    )
