"""MCP server exposing the multi-factor pipeline.

Tools
-----
- ``run_pipeline``  - end-to-end DataAgent -> FactorAgent -> BacktestAgent -> ReportAgent.
- ``compute_factors`` - run the factor agent only and return a summary.
- ``run_backtest`` - run backtest only using the last persisted factor panel.
"""

from __future__ import annotations

from typing import Any

from agents.backtest_agent import BacktestAgent
from agents.factor_agent import FactorAgent
from agents.orchestrator import Orchestrator
from core.config import settings
from core.logger import get_logger

log = get_logger(__name__)


def _build_server():
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as e:  # pragma: no cover
        raise SystemExit("Install with `pip install mcp` to use the MCP server.") from e

    mcp = FastMCP("llm-agent-multifactor-cn")

    @mcp.tool()
    def run_pipeline(use_samples: bool = False, start: str = "", end: str = "") -> dict[str, Any]:
        """Run the full DataAgent -> FactorAgent -> BacktestAgent -> ReportAgent loop."""
        orch = Orchestrator(use_samples=use_samples)
        result = orch.run(start or None, end or None)
        return {
            "data_stats": result.data_stats,
            "backtest_summary": result.backtest_summary,
            "report_path": str(result.report_path),
        }

    @mcp.tool()
    def compute_factors() -> dict[str, Any]:
        """Compute factor panel from data already in the DB.  Returns shape info."""
        agent = FactorAgent()
        panel = agent.run()
        return {
            "n_pv_factors": len(panel.pv_factors),
            "n_fund_factors": len(panel.fund_factors),
            "composite_shape": list(panel.composite.shape),
        }

    @mcp.tool()
    def run_backtest_only() -> dict[str, Any]:
        """Run the backtest agent against the last persisted factor panel."""
        # Re-derive the composite from the factor_panel table.
        from sqlalchemy import text

        from core.data import IngestService

        svc = IngestService()
        with svc.engine.begin() as conn:
            df = (
                conn.execute(
                    text(
                        "SELECT trade_date, ts_code, value FROM factor_panel WHERE factor_name='composite'"
                    )
                )
                .mappings()
                .all()
            )
        import pandas as pd

        if not df:
            return {"error": "no composite factor in DB; run compute_factors first"}
        rows = pd.DataFrame(df)
        rows["trade_date"] = pd.to_datetime(rows["trade_date"])
        composite = rows.pivot(index="trade_date", columns="ts_code", values="value")
        bt = BacktestAgent().run(composite)
        return bt.summary()

    log.info("MCP server registered tools: run_pipeline, compute_factors, run_backtest_only")
    return mcp


def main() -> None:
    mcp = _build_server()
    log.info("starting MCP server (provider={})", settings.llm_provider)
    mcp.run()


if __name__ == "__main__":
    main()
