from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from notebooks.datasets.SP500Stocks import SP500Stocks
from notebooks.datasets.utils import get_graph_in_pyg_format
from notebooks.models import TGCN


def write_balanced_fixture(root, dates_count: int = 12):
    raw_dir = root / "raw"
    raw_dir.mkdir(parents=True)
    symbols = ["AAA", "BBB", "CCC"]
    dates = pd.bdate_range("2024-01-02", periods=dates_count)
    rows = []
    for symbol_index, symbol in enumerate(symbols):
        for date_index, date in enumerate(dates):
            rows.append(
                {
                    "Symbol": symbol,
                    "Date": date,
                    "Close": 100 + symbol_index * 10 + date_index,
                    "FeatureA": symbol_index + date_index / 10,
                    "FeatureB": date_index / 100,
                }
            )
    values = pd.DataFrame(rows).sample(frac=1, random_state=7)
    values.to_csv(raw_dir / "values.csv", index=False)
    adjacency = np.array(
        [[0.0, 1.0, 0.5], [1.0, 0.0, 0.25], [0.5, 0.25, 0.0]],
        dtype=float,
    )
    np.save(raw_dir / "adj.npy", adjacency)
    return values, adjacency


def test_get_graph_in_pyg_format_sorts_and_vectorizes_balanced_panel(tmp_path):
    write_balanced_fixture(tmp_path)

    x, close, edge_index, edge_weight = get_graph_in_pyg_format(
        tmp_path / "raw" / "values.csv", tmp_path / "raw" / "adj.npy"
    )

    assert x.shape == (3, 2, 12)
    assert close.shape == (3, 12)
    assert edge_index.shape == (2, 6)
    assert edge_weight.shape == (6,)
    assert close[0, 0].item() == 100
    assert torch.isfinite(x).all()


def test_get_graph_in_pyg_format_rejects_unbalanced_panel(tmp_path):
    values, _ = write_balanced_fixture(tmp_path)
    values = values.drop(values.index[0])
    values.to_csv(tmp_path / "raw" / "values.csv", index=False)

    with pytest.raises(ValueError, match="balanced"):
        get_graph_in_pyg_format(
            tmp_path / "raw" / "values.csv", tmp_path / "raw" / "adj.npy"
        )


def test_get_graph_in_pyg_format_rejects_adjacency_size_mismatch(tmp_path):
    write_balanced_fixture(tmp_path)
    np.save(tmp_path / "raw" / "adj.npy", np.eye(2))

    with pytest.raises(ValueError, match="adjacency"):
        get_graph_in_pyg_format(
            tmp_path / "raw" / "values.csv", tmp_path / "raw" / "adj.npy"
        )


def test_sp500_dataset_builds_all_valid_windows_and_runs_tgcn(tmp_path):
    write_balanced_fixture(tmp_path)

    dataset = SP500Stocks(
        root=tmp_path,
        past_window=5,
        future_window=2,
        force_reload=True,
    )

    assert len(dataset) == 6
    sample = dataset[0]
    assert sample.x.shape == (3, 2, 5)
    assert sample.y.shape == (3, 2)
    assert sample.close_price.shape == (3, 5)
    assert sample.close_price_y.shape == (3, 2)

    model = TGCN(in_channels=2, out_channels=1, hidden_size=4, layers_nb=1)
    output = model(sample.x, sample.edge_index, sample.edge_weight)
    assert output.shape == (3, 1)
