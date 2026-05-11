"""Microstructure / shape-of-distribution factors."""

from __future__ import annotations

import numpy as np
import pandas as pd

from factors.base import Factor


class IntradayRange(Factor):
    """20-day mean of (high - low) / close - a proxy for daily intraday range."""

    name = "intraday_range_20d"
    description = "20-day mean of (high-low) / close."
    direction = -1

    def compute(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        high = self.pivot(ohlcv, "high")
        low = self.pivot(ohlcv, "low")
        close = self.pivot(ohlcv, "close").replace(0, np.nan)
        return ((high - low) / close).rolling(20).mean()


class Gap(Factor):
    """Overnight gap = (open - previous close) / previous close."""

    name = "gap"
    description = "Overnight price gap as a fraction of prior close."
    direction = -1

    def compute(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        opn = self.pivot(ohlcv, "open")
        close = self.pivot(ohlcv, "close")
        return opn / close.shift(1) - 1.0


class Kurt20(Factor):
    """20-day rolling kurtosis of daily returns (tail-risk proxy)."""

    name = "kurt_20d"
    description = "20-day rolling kurtosis of daily log returns."
    direction = -1

    def compute(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        close = self.pivot(ohlcv, "close")
        ret = np.log(close / close.shift(1))
        return ret.rolling(20).kurt()
