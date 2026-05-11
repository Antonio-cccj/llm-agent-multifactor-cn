"""Multi-agent orchestrator.

Glues the four agents together in the same way the resume describes::

    DataAgent -> FactorAgent -> BacktestAgent -> ReportAgent

The orchestrator is itself a normal Python class; the MCP server in
``agents/mcp_server.py`` exposes its :meth:`run` so it can be triggered from
Claude Desktop / Cursor / any MCP-aware client.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agents.backtest_agent import BacktestAgent
from agents.data_agent import DataAgent
from agents.factor_agent import FactorAgent
from agents.report_agent import ReportAgent
from core.config import settings
from core.logger import get_logger

log = get_logger(__name__)


@dataclass
class PipelineResult:
    data_stats: dict[str, Any]
    backtest_summary: dict[str, Any]
    report_path: Path


@dataclass
class Orchestrator:
    use_samples: bool = False
    data_agent: DataAgent = field(default_factory=DataAgent)
    factor_agent: FactorAgent = field(default_factory=FactorAgent)
    backtest_agent: BacktestAgent = field(default_factory=BacktestAgent)
    report_agent: ReportAgent = field(default_factory=ReportAgent)

    def __post_init__(self) -> None:
        # Propagate the use_samples switch to DataAgent.
        self.data_agent.use_samples = self.use_samples

    def run(self, start: str | None = None, endd: str | None = None) -> PipelineResult:
        start = start or settings.backtest_start
        endd = endd or settings.backtest_end
        log.info("Orchestrator: start | range=[{} .. {}]", start, endd)

        data_stats = self.data_agent.run(start=start, endd=endd)
        panel = self.factor_agent.run()
        bt = self.backtest_agent.run(panel.composite)
        report = self.report_agent.run(bt, start=start, end=endd, freq=settings.factor_rebalance_freq)

        log.info("Orchestrator: done")
        return PipelineResult(
            data_stats=data_stats,
            backtest_summary=bt.summary(),
            report_path=report,
        )
