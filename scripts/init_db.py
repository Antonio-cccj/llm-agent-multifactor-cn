"""Initialise the database & populate sample data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import text  # noqa: E402

from core.config import settings  # noqa: E402
from core.data import IngestService  # noqa: E402
from core.logger import get_logger  # noqa: E402

log = get_logger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--use-samples", action="store_true")
    parser.add_argument("--start", default=settings.backtest_start)
    parser.add_argument("--end", default=settings.backtest_end)
    args = parser.parse_args(argv)

    settings.ensure_dirs()
    svc = IngestService()
    svc.init_schema()
    n = svc.ingest_universe(use_samples=args.use_samples)
    if n == 0:
        log.error("universe empty")
        return 1
    with svc.engine.begin() as conn:
        codes = [r[0] for r in conn.execute(text("SELECT ts_code FROM stocks")).fetchall()]
    svc.ingest_ohlcv(codes, start=args.start, endd=args.end, use_samples=args.use_samples)
    svc.ingest_research_reports(codes, start=args.start, endd=args.end, use_samples=args.use_samples)
    log.info("init_db done | stocks={} | range=[{} .. {}]", n, args.start, args.end)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
