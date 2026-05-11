"""Factor combination strategies.

- :func:`combine_equal_weight` - z-average; useful baseline.
- :func:`combine_ic_weighted`  - weight by trailing IC (Information Coefficient).
- :func:`combine_lightgbm`     - non-linear LightGBM blend.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from core.logger import get_logger

log = get_logger(__name__)


def combine_equal_weight(factors: Sequence[pd.DataFrame]) -> pd.DataFrame:
    if not factors:
        return pd.DataFrame()
    aligned = [f.fillna(0.0) for f in factors]
    stacked = sum(aligned)
    return stacked / len(aligned)


def combine_ic_weighted(
    factors: Sequence[pd.DataFrame],
    forward_returns: pd.DataFrame,
    window: int = 60,
) -> pd.DataFrame:
    """IC-weighted blend with a trailing window.

    For each date we look at the rolling Pearson IC over the last ``window``
    days between each factor and forward returns, then use those ICs as
    weights (after L1 normalisation).
    """
    if not factors:
        return pd.DataFrame()
    # Per-date IC for each factor.
    ic_frames = []
    for f in factors:
        common_idx = f.index.intersection(forward_returns.index)
        ic_series = pd.Series(index=common_idx, dtype=float)
        for d in common_idx:
            x = f.loc[d]
            y = forward_returns.loc[d]
            joined = pd.concat([x, y], axis=1).dropna()
            if len(joined) < 5:
                continue
            ic_series.loc[d] = joined.iloc[:, 0].corr(joined.iloc[:, 1], method="spearman")
        ic_frames.append(ic_series.rolling(window, min_periods=10).mean())

    blended = factors[0].copy() * 0.0
    for f, ic in zip(factors, ic_frames):
        w = ic.reindex(blended.index).fillna(0.0)
        # Per-date weighted contribution.
        contrib = f.fillna(0.0).mul(w, axis=0)
        blended = blended.add(contrib, fill_value=0.0)
    # Normalise so the weights sum to 1 each date (approximately).
    total_w = sum(ic.reindex(blended.index).abs().fillna(0.0) for ic in ic_frames)
    blended = blended.div(total_w.replace(0, np.nan), axis=0)
    log.info("IC-weighted blend built over {} factors", len(factors))
    return blended


def combine_lightgbm(
    factors: Sequence[pd.DataFrame],
    forward_returns: pd.DataFrame,
    n_estimators: int = 200,
    learning_rate: float = 0.05,
) -> pd.DataFrame:
    """Non-linear LightGBM blend trained on the entire panel.

    Falls back to ``combine_equal_weight`` when ``lightgbm`` is not installed
    (e.g. in CI minimal image).
    """
    try:
        import lightgbm as lgb
    except ImportError:
        log.warning("lightgbm not installed; falling back to equal-weight")
        return combine_equal_weight(factors)

    if not factors:
        return pd.DataFrame()

    # Build a tall (date, code, factor1, factor2, ..., y) frame.
    f_long = [f.stack().rename(f"f{i}") for i, f in enumerate(factors)]
    X = pd.concat(f_long, axis=1).dropna()
    y = forward_returns.stack().reindex(X.index).dropna()
    X = X.reindex(y.index)
    if X.empty:
        return combine_equal_weight(factors)

    model = lgb.LGBMRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=4,
        min_data_in_leaf=200,
        random_state=42,
    )
    model.fit(X.values, y.values)
    preds = pd.Series(model.predict(X.values), index=X.index)
    blended = preds.unstack()
    return blended.reindex_like(factors[0])


def panel_ic(factor: pd.DataFrame, forward_returns: pd.DataFrame) -> pd.Series:
    """Cross-sectional Spearman IC time series for a single factor."""
    common = factor.index.intersection(forward_returns.index)
    out = pd.Series(index=common, dtype=float)
    for d in common:
        x = factor.loc[d]
        y = forward_returns.loc[d]
        joined = pd.concat([x, y], axis=1).dropna()
        if len(joined) < 5:
            continue
        out.loc[d] = joined.iloc[:, 0].corr(joined.iloc[:, 1], method="spearman")
    return out
