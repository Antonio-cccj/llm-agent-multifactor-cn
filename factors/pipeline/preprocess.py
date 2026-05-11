"""Pre-processing: MAD winsorisation + cross-sectional Z-score.

Why MAD (Median Absolute Deviation) instead of percentile clipping?
- Robust to fat tails common in A-share factor distributions.
- Symmetric around the median, less sensitive to a single outlier than mean ± k·σ.

We operate **cross-sectionally per date** (rows of the wide factor frame).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def mad_winsorize(df: pd.DataFrame, k: float = 5.0) -> pd.DataFrame:
    """Clip each row to ``[median - k*MAD, median + k*MAD]``.

    Parameters
    ----------
    df
        Wide factor frame (index=date, columns=ts_code).
    k
        Number of MADs allowed (default 5; equivalent to ~3.3σ for Normal).
    """
    def _clip_row(row: pd.Series) -> pd.Series:
        med = row.median()
        # Constant 1.4826 turns MAD into a Normal-consistent σ estimator.
        mad = (row - med).abs().median() * 1.4826
        if mad == 0 or np.isnan(mad):
            return row
        lo, hi = med - k * mad, med + k * mad
        return row.clip(lo, hi)

    return df.apply(_clip_row, axis=1)


def zscore(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional Z-score (per row).

    NaN columns are preserved (they remain NaN).
    """
    mean = df.mean(axis=1)
    std = df.std(axis=1).replace(0, np.nan)
    z = df.sub(mean, axis=0).div(std, axis=0)
    return z
