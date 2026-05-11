"""Trend / range factors.

- :class:`MACDDiff`  - MACD line minus signal line.
- :class:`RSI14`     - 14-day relative strength index.
- :class:`BBpct20`   - Bollinger %B = (price - lower) / (upper - lower).
- :class:`MaxDD60`   - 60-day rolling maximum drawdown.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from factors.base import Factor


def _ema(s: pd.DataFrame, span: int) -> pd.DataFrame:
    return s.ewm(span=span, adjust=False).mean()


class MACDDiff(Factor):
    name = "macd_diff"
    description = "MACD oscillator: EMA12 - EMA26 - signal(EMA9)."
    direction = 1

    def compute(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        close = self.pivot(ohlcv, "close")
        ema_fast = _ema(close, 12)
        ema_slow = _ema(close, 26)
        macd = ema_fast - ema_slow
        signal = _ema(macd, 9)
        return macd - signal


class RSI14(Factor):
    name = "rsi_14"
    description = "14-day Relative Strength Index, centred at 0 (RSI-50)."
    direction = -1  # high RSI = over-bought -> short bias

    def compute(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        close = self.pivot(ohlcv, "close")
        delta = close.diff()
        up = delta.clip(lower=0).rolling(14).mean()
        down = (-delta.clip(upper=0)).rolling(14).mean()
        rs = up / down.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
        return rsi - 50.0


class BBpct20(Factor):
    """Bollinger %B with 20-day window, 2σ bands."""

    name = "bb_pct_20d"
    description = "(close - lower_band) / (upper_band - lower_band)."
    direction = -1

    def compute(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        close = self.pivot(ohlcv, "close")
        ma = close.rolling(20).mean()
        sd = close.rolling(20).std()
        upper = ma + 2 * sd
        lower = ma - 2 * sd
        rng = (upper - lower).replace(0, np.nan)
        return (close - lower) / rng


class MaxDD60(Factor):
    name = "maxdd_60d"
    description = "Rolling 60-day maximum drawdown (negative number)."
    direction = 1  # less negative -> stronger; sign already negative

    def compute(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        close = self.pivot(ohlcv, "close")
        roll_max = close.rolling(60, min_periods=20).max()
        dd = close / roll_max - 1.0
        return dd.rolling(60, min_periods=20).min()
