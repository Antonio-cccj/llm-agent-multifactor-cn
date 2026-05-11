"""Backtest agent."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from backtest.engine import BacktestEngine, BacktestResult
from core.data import IngestService
from core.logger import get_logger

log = get_logger(__name__)


@dataclass
class BacktestAgent:
    ingest: IngestService = field(default_factory=IngestService)
    engine: BacktestEngine = field(default_factory=BacktestEngine)

    def run(self, composite_factor: pd.DataFrame) -> BacktestResult:
        log.info("BacktestAgent: start")
        prices = self.ingest.load_ohlcv()
        if prices.empty:
            raise RuntimeError("OHLCV table empty; run DataAgent first")
        result = self.engine.run(composite_factor, prices)
        log.info(
            "BacktestAgent: done | sharpe_q={:.2f} sharpe_topN={:.2f}",
            result.metrics_q.sharpe,
            result.metrics_topn.sharpe,
        )
        return result
