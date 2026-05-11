"""Performance + factor diagnostic metrics for the multi-factor project."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 244


@dataclass
class PerformanceMetrics:
    cagr: float
    annual_vol: float
    sharpe: float
    sortino: float
    calmar: float
    max_drawdown: float
    turnover: float
    long_short_spread: float
    ic_mean: float
    ic_ir: float

    def to_dict(self) -> dict:
        return asdict(self)


def factor_ic(factor: pd.DataFrame, forward_returns: pd.DataFrame, method: str = "spearman") -> pd.Series:
    """Cross-sectional Information Coefficient (per date).

    Both inputs are reindexed to their common dates before iteration to avoid
    KeyError surprises on edge timestamps.
    """
    common = factor.index.intersection(forward_returns.index)
    if len(common) == 0:
        return pd.Series(dtype=float)
    factor = factor.reindex(common)
    forward_returns = forward_returns.reindex(common)
    out: dict = {}
    for d in common:
        x = factor.loc[d]
        y = forward_returns.loc[d]
        joined = pd.concat([x, y], axis=1).dropna()
        if len(joined) < 5:
            continue
        out[d] = joined.iloc[:, 0].corr(joined.iloc[:, 1], method=method)
    return pd.Series(out, dtype=float).sort_index()


def ic_ir(ic: pd.Series) -> tuple[float, float]:
    """Return ``(mean_IC, IC_IR)``."""
    ic = ic.dropna()
    if ic.empty or ic.std() == 0:
        return 0.0, 0.0
    return float(ic.mean()), float(ic.mean() / ic.std() * np.sqrt(TRADING_DAYS))


def compute_metrics(
    returns: pd.Series,
    factor: pd.DataFrame | None = None,
    forward_returns: pd.DataFrame | None = None,
    turnover: pd.Series | None = None,
) -> PerformanceMetrics:
    r = pd.Series(returns).dropna().astype(float)
    if r.empty:
        return PerformanceMetrics(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)

    equity = (1.0 + r).cumprod()
    years = len(r) / TRADING_DAYS
    cagr = float(equity.iloc[-1] ** (1.0 / years) - 1) if years > 0 else 0.0
    vol = float(r.std() * np.sqrt(TRADING_DAYS))
    sharpe = float(r.mean() / r.std() * np.sqrt(TRADING_DAYS)) if r.std() > 0 else 0.0
    downside = r[r < 0]
    sortino = (
        float(r.mean() / downside.std() * np.sqrt(TRADING_DAYS))
        if not downside.empty and downside.std() > 0
        else 0.0
    )
    dd = float((equity / equity.cummax() - 1.0).min())
    calmar = float(cagr / abs(dd)) if dd < 0 else 0.0

    annual_turnover = float(turnover.mean() * TRADING_DAYS) if turnover is not None and not turnover.empty else 0.0
    long_short_spread = float(r.mean() * TRADING_DAYS)

    if factor is not None and forward_returns is not None:
        ic = factor_ic(factor, forward_returns)
        mean_ic, ir = ic_ir(ic)
    else:
        mean_ic, ir = 0.0, 0.0

    return PerformanceMetrics(
        cagr=cagr,
        annual_vol=vol,
        sharpe=sharpe,
        sortino=sortino,
        calmar=calmar,
        max_drawdown=dd,
        turnover=annual_turnover,
        long_short_spread=long_short_spread,
        ic_mean=mean_ic,
        ic_ir=ir,
    )
