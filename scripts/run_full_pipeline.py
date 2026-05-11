"""Run the full DataAgent -> FactorAgent -> BacktestAgent -> ReportAgent loop."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt  # noqa: E402

from agents.orchestrator import Orchestrator  # noqa: E402
from core.config import settings  # noqa: E402
from core.logger import get_logger  # noqa: E402

log = get_logger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--use-samples", action="store_true")
    parser.add_argument("--start", default=settings.backtest_start)
    parser.add_argument("--end", default=settings.backtest_end)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path("reports/output"))
    args = parser.parse_args(argv)

    settings.ensure_dirs()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    orch = Orchestrator(use_samples=args.use_samples)
    result = orch.run(start=args.start, endd=args.end)

    (args.out_dir / "pipeline_summary.json").write_text(
        json.dumps({"data": result.data_stats, "backtest": result.backtest_summary, "report": str(result.report_path)}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    log.info("pipeline summary written | backtest={}", result.backtest_summary)

    # Optional plot.
    if not args.no_plot:
        try:
            import pandas as pd

            eq_q = pd.read_csv(args.out_dir / "equity_quintile.csv", index_col=0, parse_dates=True)
            eq_t = pd.read_csv(args.out_dir / "equity_topn.csv", index_col=0, parse_dates=True)
            fig, ax = plt.subplots(figsize=(10, 4))
            eq_q.plot(ax=ax, label="quintile")
            eq_t.plot(ax=ax, label="topN")
            ax.set_title("Equity curves - multi-factor portfolios")
            fig.tight_layout()
            fig.savefig(args.out_dir / "equity.png", dpi=120)
            plt.close(fig)
            log.info("wrote {}", args.out_dir / "equity.png")
        except Exception as e:
            log.warning("plot skipped: {}", e)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
