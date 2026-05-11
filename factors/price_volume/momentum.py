"""Momentum factors (5 / 20 / 60 / 120 / 252-day price return).

Direction
---------
Larger value -> stronger uptrend -> *positive* expected return in
medium-term momentum literature; sign-flip in the short-term reversal regime
(handled by :mod:`factors.price_volume.mean_reversion`).
"""

from __future__ import annotations

import pandas as pd

from factors.base import Factor


class _MomBase(Factor):
    window: int = 20
    direction: int = 1

    def compute(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        close = self.pivot(ohlcv, "close")
        return close.pct_change(self.window)


class Mom5(_MomBase):
    name = "mom_5d"
    description = "Past 5-trading-day total return."
    window = 5


class Mom20(_MomBase):
    name = "mom_20d"
    description = "Past 20-trading-day return (~1 month)."
    window = 20


class Mom60(_MomBase):
    name = "mom_60d"
    description = "Past 60-trading-day return (~3 months)."
    window = 60


class Mom120(_MomBase):
    name = "mom_120d"
    description = "Past 120-trading-day return (~6 months)."
    window = 120


class Mom252(_MomBase):
    name = "mom_252d"
    description = "Past 252-trading-day return (~1 year)."
    window = 252
