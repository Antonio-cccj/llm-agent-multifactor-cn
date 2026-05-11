"""Short-term reversal factors.

These have direction ``-1``: smaller (more negative) past return tends to
mean-revert higher.
"""

from __future__ import annotations

import pandas as pd

from factors.base import Factor


class Rev1d(Factor):
    name = "rev_1d"
    description = "1-day reversal: negative of yesterday's close-to-close return."
    direction = -1

    def compute(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        close = self.pivot(ohlcv, "close")
        return -close.pct_change(1)


class Rev5d(Factor):
    name = "rev_5d"
    description = "5-day reversal: negative of trailing-week return."
    direction = -1

    def compute(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        close = self.pivot(ohlcv, "close")
        return -close.pct_change(5)


class OvernightReturn(Factor):
    """Overnight return = open_t / close_{t-1} - 1.

    Documented to carry the bulk of long-run equity premium and to be
    inversely related to intraday return at the cross-section.
    """

    name = "overnight_ret"
    description = "Overnight return (close_{t-1} -> open_t)."
    direction = 1

    def compute(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        opn = self.pivot(ohlcv, "open")
        close = self.pivot(ohlcv, "close")
        return opn / close.shift(1) - 1.0
