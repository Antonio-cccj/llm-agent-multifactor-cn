"""Tests for preprocess / neutralize / orthogonalize."""

from __future__ import annotations

import numpy as np
import pandas as pd

from factors.pipeline import mad_winsorize, zscore, neutralize, gram_schmidt


def _wide_frame(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        rng.normal(0, 1, (50, 30)),
        index=pd.bdate_range("2024-01-01", periods=50),
        columns=[f"00{i:04d}.SZ" for i in range(30)],
    )


def test_mad_winsorize_caps_outliers():
    df = _wide_frame()
    df.iloc[0, 0] = 1e6  # crazy outlier
    w = mad_winsorize(df, k=3.0)
    assert w.iloc[0, 0] < 100, "outlier should be clipped"


def test_zscore_zero_mean_one_std_per_row():
    df = _wide_frame()
    z = zscore(df)
    row = z.iloc[0].dropna()
    assert abs(row.mean()) < 1e-9
    assert abs(row.std() - 1.0) < 1e-6


def test_neutralize_returns_residual():
    df = _wide_frame(0)
    mcap = pd.DataFrame(
        np.exp(np.linspace(15, 18, df.shape[1]))[None, :].repeat(df.shape[0], axis=0),
        index=df.index, columns=df.columns,
    )
    industry = pd.Series({c: ("A" if i < 15 else "B") for i, c in enumerate(df.columns)})
    out = neutralize(df, mcap, industry)
    # Each row's mean of residuals should be very close to zero.
    assert abs(out.iloc[10].dropna().mean()) < 1e-3


def test_gram_schmidt_residual_uncorrelated_with_base():
    base = _wide_frame(1)
    target = 2.0 * base + _wide_frame(2) * 0.1
    resid = gram_schmidt(target, [base])
    # Correlation between residual and base on a row should be near zero.
    j = pd.concat([resid.iloc[10], base.iloc[10]], axis=1).dropna()
    if len(j) >= 5:
        assert abs(j.iloc[:, 0].corr(j.iloc[:, 1])) < 0.3
