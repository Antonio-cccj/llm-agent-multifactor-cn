"""Volume / liquidity factors.

- :class:`Turnover20`     - 20-day average turnover %.
- :class:`AmihudIlliq`    - Amihud (2002) illiquidity = |ret| / amount.
- :class:`VolVol20`       - 20-day std of daily volume (volume-of-volume).
- :class:`MoneyFlowRatio` - (close - low) / (high - low) * amount, smoothed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from factors.base import Factor


class Turnover20(Factor):
    name = "turnover_20d"
    description = "20-day mean of daily turnover percentage."
    direction = -1  # high turnover stocks tend to underperform

    def compute(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        # Fall back to volume / circ_mv when turnover column is missing.
        if "turnover" in ohlcv.columns and ohlcv["turnover"].notna().any():
            t = self.pivot(ohlcv, "turnover")
        else:
            vol = self.pivot(ohlcv, "volume")
            mv = self.pivot(ohlcv, "circ_mv").replace(0, np.nan)
            t = (vol * 100.0 / mv).replace([np.inf, -np.inf], np.nan)
        return t.rolling(20).mean()


class AmihudIlliq(Factor):
    """Amihud (2002) illiquidity = average |return| / amount."""

    name = "amihud_illiq_20d"
    description = "20-day mean of |daily return| / daily traded amount."
    direction = -1

    def compute(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        close = self.pivot(ohlcv, "close")
        amount = self.pivot(ohlcv, "amount").replace(0, np.nan)
        ret = close.pct_change().abs()
        return (ret / amount).rolling(20).mean()


class VolVol20(Factor):
    name = "volvol_20d"
    description = "Standard deviation of daily volume over a 20-day window."
    direction = -1

    def compute(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        vol = self.pivot(ohlcv, "volume")
        return vol.rolling(20).std()


class MoneyFlowRatio(Factor):
    """Smoothed money-flow proxy (a simplified Chaikin oscillator)."""

    name = "money_flow_20d"
    description = "20-day mean of ((close - low) - (high - close)) / (high - low) * amount."
    direction = 1

    def compute(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        high = self.pivot(ohlcv, "high")
        low = self.pivot(ohlcv, "low")
        close = self.pivot(ohlcv, "close")
        amount = self.pivot(ohlcv, "amount")
        rng = (high - low).replace(0, np.nan)
        clv = ((close - low) - (high - close)) / rng
        return (clv * amount).rolling(20).mean()
