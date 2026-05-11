"""Cross-sectional neutralisation against log-market-cap + industry dummies.

Implementation
--------------
For each trade_date we run an OLS::

    y = a + b * log(circ_mv) + Σ γ_k * I[industry == k] + ε

and return the residuals ``ε`` as the neutralised factor.  This removes the
*linear* dependence of the factor on size and industry without distorting its
cross-sectional ordering within an industry.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from core.logger import get_logger

log = get_logger(__name__)


def neutralize(
    factor: pd.DataFrame,
    market_cap: pd.DataFrame,
    industry: pd.Series,
) -> pd.DataFrame:
    """Residualise *factor* on log-mcap + industry dummies.

    Parameters
    ----------
    factor
        Wide frame (date x code).
    market_cap
        Wide frame (date x code) of ``circ_mv``.  Used as ``log(mcap)``.
    industry
        Series ``ts_code -> industry``.  Stable across the panel.
    """
    if factor.empty:
        return factor.copy()

    industries = pd.Categorical(industry.reindex(factor.columns).fillna("Other"))
    dummies = pd.get_dummies(industries, drop_first=True).astype(float)
    dummies.index = factor.columns

    out = factor.copy() * np.nan
    for date in factor.index:
        y = factor.loc[date]
        mcap = market_cap.loc[date] if date in market_cap.index else pd.Series(dtype=float)
        joined = pd.concat(
            [
                y.rename("y"),
                np.log(mcap.replace(0, np.nan)).rename("log_mcap"),
                dummies,
            ],
            axis=1,
        ).dropna()
        if len(joined) < 5:
            # Not enough cross-section to fit; leave as NaN.
            continue
        X = joined.drop(columns="y").astype(float).values
        X = sm.add_constant(X, has_constant="add")
        try:
            res = sm.OLS(joined["y"].astype(float).values, X).fit().resid
            out.loc[date, joined.index] = res
        except Exception as e:
            log.debug("neutralize OLS failed on {}: {}", date, e)
    return out
