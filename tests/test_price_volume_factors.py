"""Smoke tests for the 22 price-volume factors."""

from __future__ import annotations

import pandas as pd

from core.data import SampleLoader
from factors.price_volume import PRICE_VOLUME_FACTORS


def _sample_ohlcv() -> pd.DataFrame:
    loader = SampleLoader()
    stocks = loader.stocks()
    return loader.ohlcv(stocks["ts_code"].tolist()[:10], "2022-01-01", "2024-12-31")


def test_22_factors_present():
    assert len(PRICE_VOLUME_FACTORS) == 22


def test_each_factor_returns_wide_frame():
    ohlcv = _sample_ohlcv()
    for f in PRICE_VOLUME_FACTORS:
        out = f.compute(ohlcv)
        assert isinstance(out, pd.DataFrame), f.name
        assert out.shape[0] > 0 and out.shape[1] > 0, f.name
        # Most columns should have at least *some* finite values.
        finite_cols = (out.notna().sum() > 0).sum()
        assert finite_cols >= 1, f"{f.name} produced all-NaN"
