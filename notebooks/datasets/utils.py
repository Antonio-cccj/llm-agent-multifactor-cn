"""Conversion helpers shared by the S&P 500 PyG datasets and notebooks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch


DEFAULT_VALUES_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "SP500" / "raw" / "values.csv"
)


def get_graph_in_pyg_format(
    values_path: str | Path,
    adj_path: str | Path,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert a balanced long-format stock panel and adjacency matrix to tensors."""
    values = pd.read_csv(values_path, parse_dates=["Date"])
    required = {"Symbol", "Date", "Close"}
    missing = required.difference(values.columns)
    if missing:
        raise ValueError(f"values.csv is missing required columns: {sorted(missing)}")
    values = values.sort_values(["Symbol", "Date"]).reset_index(drop=True)
    symbols = sorted(values["Symbol"].astype(str).unique())
    feature_columns = [
        column
        for column in values.columns
        if column not in {"Symbol", "Date", "Close"}
    ]
    if not feature_columns:
        raise ValueError("values.csv must contain at least one feature column")

    feature_frames: list[np.ndarray] = []
    close_frames: list[np.ndarray] = []
    reference_dates: pd.DatetimeIndex | None = None
    for symbol in symbols:
        symbol_values = values.loc[values["Symbol"] == symbol].sort_values("Date")
        dates = pd.DatetimeIndex(symbol_values["Date"])
        if reference_dates is None:
            reference_dates = dates
        elif not dates.equals(reference_dates):
            raise ValueError("Stock panel must be balanced on identical ordered dates")
        feature_frames.append(
            symbol_values[feature_columns].apply(pd.to_numeric, errors="coerce").to_numpy()
        )
        close_frames.append(
            pd.to_numeric(symbol_values["Close"], errors="coerce").to_numpy()
        )

    features = np.stack(feature_frames)
    close_prices_array = np.stack(close_frames)
    if not np.isfinite(features).all() or not np.isfinite(close_prices_array).all():
        raise ValueError("Stock panel contains non-finite values")

    adjacency = np.asarray(np.load(adj_path), dtype=float)
    expected_shape = (len(symbols), len(symbols))
    if adjacency.shape != expected_shape:
        raise ValueError(
            f"adjacency shape {adjacency.shape} does not match {expected_shape}"
        )
    if not np.isfinite(adjacency).all():
        raise ValueError("adjacency contains non-finite values")

    rows, columns = np.nonzero(adjacency)
    edge_index = torch.tensor(np.vstack([rows, columns]), dtype=torch.long)
    edge_weight = torch.tensor(adjacency[rows, columns], dtype=torch.float32)
    x = torch.tensor(features, dtype=torch.float32).transpose(1, 2)
    close_prices = torch.tensor(close_prices_array, dtype=torch.float32)
    return x, close_prices, edge_index, edge_weight


def get_stocks_labels(values_path: str | Path = DEFAULT_VALUES_PATH) -> list[str]:
    """Return the deterministic symbol order used by the graph tensors."""
    return sorted(pd.read_csv(values_path, usecols=["Symbol"])["Symbol"].unique())
