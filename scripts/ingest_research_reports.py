"""Ingest broker research reports into the DB + Chroma collection."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.data_agent import DataAgent  # noqa: E402
from core.config import settings  # noqa: E402
from core.logger import get_logger  # noqa: E402

log = get_logger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--use-samples", action="store_true")
    parser.add_argument("--start", default=settings.backtest_start)
    parser.add_argument("--end", default=settings.backtest_end)
    args = parser.parse_args(argv)

    agent = DataAgent(use_samples=args.use_samples)
    stats = agent.run(start=args.start, endd=args.end)
    log.info("ingest stats: {}", stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
