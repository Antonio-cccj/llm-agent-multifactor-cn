"""Simple value proxy: inverse of PE TTM ratio (earnings yield)."""

from __future__ import annotations

import pandas as pd

from factors.base import Factor


class EPbyMcap(Factor):
    """Earnings-yield proxy = 1 / PE_TTM."""

    name = "ep_ratio"
    description = "1 / PE TTM - earnings yield."
    direction = 1

    def compute(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        pe = self.pivot(ohlcv, "pe_ttm")
        # Guard against zero / NaN PE; clip extreme yields.
        ep = (1.0 / pe.where(pe.abs() > 1e-6))
        return ep.clip(-0.5, 0.5)
