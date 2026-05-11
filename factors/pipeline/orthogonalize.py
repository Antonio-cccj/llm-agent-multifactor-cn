"""Gram-Schmidt orthogonalisation against a set of base factors.

This is how we strip the price/volume content out of the LLM text factor so
that whatever predictive power survives is incremental.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
import statsmodels.api as sm

from core.logger import get_logger

log = get_logger(__name__)


def gram_schmidt(target: pd.DataFrame, bases: Iterable[pd.DataFrame]) -> pd.DataFrame:
    """Return the cross-sectional residual of *target* after OLS on *bases*.

    For each ``trade_date`` we stack the per-stock values of ``target`` and
    every base factor, then regress and return the residual.  Dates with
    insufficient observations are left NaN.
    """
    bases = list(bases)
    if not bases:
        return target.copy()

    out = target.copy() * np.nan
    aligned_bases = [b.reindex_like(target) for b in bases]

    for date in target.index:
        y = target.loc[date]
        Xparts = []
        for b in aligned_bases:
            Xparts.append(b.loc[date] if date in b.index else pd.Series(dtype=float, index=y.index))
        X = pd.concat(Xparts, axis=1).reindex(y.index)
        joined = pd.concat([y.rename("y"), X], axis=1).dropna()
        if len(joined) < 5:
            continue
        Xv = sm.add_constant(joined.iloc[:, 1:].astype(float).values, has_constant="add")
        try:
            resid = sm.OLS(joined["y"].astype(float).values, Xv).fit().resid
            out.loc[date, joined.index] = resid
        except Exception as e:
            log.debug("orthogonalize OLS failed on {}: {}", date, e)
    return out
