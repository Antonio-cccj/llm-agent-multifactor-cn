"""Vectorised long-short / quintile backtest for the multi-factor strategy.

Two output portfolios are produced:

- **Quintile spread**: long top quintile / short bottom quintile, equal weights.
- **Top-N**: long top-N / short bottom-N (uses ``settings.top_n_long`` /
  ``settings.top_n_short``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from backtest.metrics import PerformanceMetrics, compute_metrics
from core.config import settings
from core.logger import get_logger

log = get_logger(__name__)


@dataclass
class BacktestResult:
    equity_q: pd.Series
    equity_topn: pd.Series
    returns_q: pd.Series
    returns_topn: pd.Series
    positions_topn: pd.DataFrame  # wide: ts_code x date, +1 long / -1 short / 0
    metrics_q: PerformanceMetrics
    metrics_topn: PerformanceMetrics
    ic: pd.Series

    def summary(self) -> dict:
        return {
            "quintile": self.metrics_q.to_dict(),
            "top_n": self.metrics_topn.to_dict(),
            "ic_mean": float(self.ic.mean()) if not self.ic.empty else 0.0,
            "ic_ir": float(
                self.ic.mean() / self.ic.std() * np.sqrt(244)
            ) if not self.ic.empty and self.ic.std() else 0.0,
        }


@dataclass
class BacktestEngine:
    quantile_groups: int = field(default_factory=lambda: settings.quantile_groups)
    top_n_long: int = field(default_factory=lambda: settings.top_n_long)
    top_n_short: int = field(default_factory=lambda: settings.top_n_short)
    rebalance_freq: str = field(default_factory=lambda: settings.factor_rebalance_freq)
    commission_bps: float = field(default_factory=lambda: settings.backtest_commission_bps)
    stamp_duty_bps: float = field(default_factory=lambda: settings.backtest_stamp_duty_bps)
    slippage_bps: float = field(default_factory=lambda: settings.backtest_slippage_bps)

    def run(self, factor: pd.DataFrame, prices: pd.DataFrame) -> BacktestResult:
        """Run both quintile and Top-N portfolios in one pass."""
        # Build wide close prices and 1-day forward returns.
        close = prices.pivot(index="trade_date", columns="ts_code", values="close").sort_index()
        fwd1 = close.pct_change().shift(-1)

        factor = factor.reindex(index=close.index, columns=close.columns)
        ic_series = self._cross_ic(factor, fwd1)

        # Reindex factor onto rebalance dates only.
        all_dates = pd.DatetimeIndex(pd.to_datetime(close.index))
        # Use a Series indexed by all_dates and resample to the rebalance
        # frequency.  The resulting label is the last available trade date in
        # each period, mapped back into all_dates below.
        marker = pd.Series(1, index=all_dates)
        rebal_labels = marker.resample(self.rebalance_freq).last().dropna().index
        # Snap each rebalance label to the nearest trade-day on or before it.
        rebal_dates = pd.DatetimeIndex(
            [all_dates[all_dates.get_indexer([d], method="pad")[0]] for d in rebal_labels if d >= all_dates[0]]
        )
        # On each rebal date use that day's factor; forward fill between rebalances.
        # Make sure factor index matches all_dates for downstream alignment.
        factor.index = pd.DatetimeIndex(pd.to_datetime(factor.index))
        weights_q, weights_topn = self._build_weights(factor, rebal_dates, all_dates)

        # Daily PnL: weights at t multiply by t+1 return.
        close_ret = close.pct_change()
        close_ret.index = all_dates
        weights_q = weights_q.reindex(all_dates)
        weights_topn = weights_topn.reindex(all_dates)
        ret_q = (weights_q.shift(1) * close_ret).sum(axis=1)
        ret_topn = (weights_topn.shift(1) * close_ret).sum(axis=1)

        # Costs from turnover: bps * sum(|Δw|).
        cost_drag_bps = self.commission_bps + self.slippage_bps + 0.5 * self.stamp_duty_bps
        turnover_q = weights_q.diff().abs().sum(axis=1).fillna(0.0)
        turnover_topn = weights_topn.diff().abs().sum(axis=1).fillna(0.0)
        ret_q -= turnover_q * cost_drag_bps / 1e4
        ret_topn -= turnover_topn * cost_drag_bps / 1e4

        equity_q = (1.0 + ret_q.fillna(0.0)).cumprod()
        equity_topn = (1.0 + ret_topn.fillna(0.0)).cumprod()

        metrics_q = compute_metrics(ret_q, factor, fwd1, turnover_q)
        metrics_topn = compute_metrics(ret_topn, factor, fwd1, turnover_topn)
        log.info(
            "factor IC mean={:.4f} | quintile sharpe={:.2f} | topN sharpe={:.2f}",
            float(ic_series.mean()) if not ic_series.empty else 0.0,
            metrics_q.sharpe,
            metrics_topn.sharpe,
        )
        return BacktestResult(
            equity_q=equity_q,
            equity_topn=equity_topn,
            returns_q=ret_q,
            returns_topn=ret_topn,
            positions_topn=weights_topn,
            metrics_q=metrics_q,
            metrics_topn=metrics_topn,
            ic=ic_series,
        )

    # -------------------------------------------------------------- helpers
    def _cross_ic(self, factor: pd.DataFrame, fwd: pd.DataFrame) -> pd.Series:
        out = []
        for d in factor.index:
            x = factor.loc[d]
            y = fwd.loc[d] if d in fwd.index else None
            if y is None:
                continue
            joined = pd.concat([x, y], axis=1).dropna()
            if len(joined) < 5:
                continue
            out.append((d, joined.iloc[:, 0].corr(joined.iloc[:, 1], method="spearman")))
        if not out:
            return pd.Series(dtype=float)
        idx, vals = zip(*out)
        return pd.Series(vals, index=pd.DatetimeIndex(idx)).sort_index()

    def _build_weights(
        self,
        factor: pd.DataFrame,
        rebal_dates: pd.DatetimeIndex,
        all_dates: pd.DatetimeIndex,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return (quintile_long_short_weights, topn_long_short_weights)."""
        wq = pd.DataFrame(0.0, index=all_dates, columns=factor.columns)
        wt = pd.DataFrame(0.0, index=all_dates, columns=factor.columns)

        # Match rebal_dates back onto our calendar (PeriodIndex resampling
        # produces month/week-end labels that may not coincide with trade days).
        valid_rebal = pd.DatetimeIndex(sorted(set(pd.DatetimeIndex(rebal_dates)).intersection(all_dates)))

        for d in valid_rebal:
            row = factor.loc[d].dropna()
            if row.empty:
                continue
            # Quintile.
            q = pd.qcut(row, self.quantile_groups, labels=False, duplicates="drop")
            long_mask = (q == self.quantile_groups - 1)
            short_mask = (q == 0)
            n_long = max(1, int(long_mask.sum()))
            n_short = max(1, int(short_mask.sum()))
            wq.loc[d, long_mask[long_mask].index] = 1.0 / n_long
            wq.loc[d, short_mask[short_mask].index] = -1.0 / n_short
            # Top-N.
            top = row.sort_values(ascending=False).head(self.top_n_long).index
            bot = row.sort_values(ascending=True).head(self.top_n_short).index
            wt.loc[d, top] = 1.0 / len(top)
            wt.loc[d, bot] = -1.0 / len(bot)

        wq = wq.replace(0.0, np.nan).ffill().fillna(0.0)
        wt = wt.replace(0.0, np.nan).ffill().fillna(0.0)
        return wq, wt
