"""Volatility-based factors.

Low-volatility anomaly: stocks with lower historical volatility tend to
outperform on a risk-adjusted basis, so direction is ``-1`` for vol factors.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from factors.base import Factor


class Vol20(Factor):
    name = "vol_20d"
    description = "Trailing 20-day std of daily log returns."
    direction = -1

    def compute(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        close = self.pivot(ohlcv, "close")
        ret = np.log(close / close.shift(1))
        return ret.rolling(20).std()


class Vol60(Factor):
    name = "vol_60d"
    description = "Trailing 60-day std of daily log returns."
    direction = -1

    def compute(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        close = self.pivot(ohlcv, "close")
        ret = np.log(close / close.shift(1))
        return ret.rolling(60).std()


class ParkinsonVol(Factor):
    """Parkinson's high-low estimator.

    σ_P = sqrt( (ln(H/L))² / (4 ln 2) )

    More efficient than close-to-close on intraday-rich data; we average over
    a 20-day window to reduce noise.
    """

    name = "parkinson_vol_20d"
    description = "20-day Parkinson high-low volatility estimator."
    direction = -1

    def compute(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        high = self.pivot(ohlcv, "high")
        low = self.pivot(ohlcv, "low")
        # Guard against zero / NaN lows.
        ratio = np.log((high / low).replace([np.inf, -np.inf], np.nan))
        var = (ratio ** 2) / (4.0 * np.log(2.0))
        return var.rolling(20).mean().pow(0.5)
