"""PyTorch Geometric dataset for the S&P 500 stock graph."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import torch
from torch_geometric.data import Data, Dataset

from notebooks.datasets.utils import get_graph_in_pyg_format


DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "data" / "SP500"


class SP500Stocks(Dataset):
    """Windowed temporal graph samples built from S&P 500 artifacts."""

    def __init__(
        self,
        root: str | Path = DEFAULT_ROOT,
        values_file_name: str = "values.csv",
        adj_file_name: str = "adj.npy",
        past_window: int = 25,
        future_window: int = 1,
        force_reload: bool = False,
        transform: Callable | None = None,
    ):
        if past_window < 1 or future_window < 1:
            raise ValueError("past_window and future_window must be positive")
        self.values_file_name = values_file_name
        self.adj_file_name = adj_file_name
        self.past_window = past_window
        self.future_window = future_window
        super().__init__(
            str(root),
            force_reload=force_reload,
            transform=transform,
        )

    @property
    def raw_file_names(self) -> list[str]:
        return [self.values_file_name, self.adj_file_name]

    @property
    def processed_file_names(self) -> list[str]:
        return ["metadata.pt"]

    def download(self) -> None:
        pass

    def process(self) -> None:
        x, close_prices, edge_index, edge_weight = get_graph_in_pyg_format(
            self.raw_paths[0], self.raw_paths[1]
        )
        sample_count = x.shape[2] - self.past_window - self.future_window + 1
        if sample_count < 1:
            raise ValueError("Not enough timestamps for the requested windows")

        for index in range(sample_count):
            timestep = Data(
                x=x[:, :, index : index + self.past_window],
                edge_index=edge_index,
                edge_weight=edge_weight,
                close_price=close_prices[:, index : index + self.past_window],
                y=x[
                    :,
                    0,
                    index
                    + self.past_window : index
                    + self.past_window
                    + self.future_window,
                ],
                close_price_y=close_prices[
                    :,
                    index
                    + self.past_window : index
                    + self.past_window
                    + self.future_window,
                ],
            )
            torch.save(timestep, Path(self.processed_dir) / f"timestep_{index}.pt")
        torch.save({"length": sample_count}, self.processed_paths[0])

    def len(self) -> int:
        metadata = torch.load(self.processed_paths[0], weights_only=True)
        return int(metadata["length"])

    def get(self, index: int) -> Data:
        path = Path(self.processed_dir) / f"timestep_{index}.pt"
        return torch.load(path, weights_only=False)
