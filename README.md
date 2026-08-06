# S&P 500 Analysis with Graph Neural Networks

## Introduction

This repository provides an end-to-end research framework for analyzing cross-sectional and temporal relationships among S&P 500 equities with graph neural networks. Stocks are represented as nodes, while fundamental similarity and GICS sector membership define economically meaningful connections between companies.

The project covers constituent collection, five-year market-data retrieval, feature engineering, sparse graph construction, PyTorch Geometric dataset generation, temporal forecasting, stock clustering, trend classification, reinforcement-learning allocation, and model-driven portfolio selection. Its primary purpose is reproducible quantitative research and experimentation rather than live investment advice.

## Data Sources and Research Scope

The default pipeline retrieves the current constituents table from Wikipedia and downloads five years of daily OHLCV history from Yahoo Finance through `yfinance`. Yahoo symbols are normalized automatically (for example, dots are converted to hyphens), incomplete listings are filtered by coverage, and remaining stocks are aligned to a shared trading calendar.

Fundamental fields and GICS sectors are used to build a sparse stock graph. For each stock, the graph keeps the strongest fundamental-similarity neighbors and adds a same-sector affinity before symmetrizing the adjacency matrix. The topology can therefore scale to roughly 500 stocks without constructing an unnecessarily dense graph.

This setup uses current constituents and consequently has survivorship bias when it is used for historical backtests. Yahoo Finance is also a research data source rather than an institutional point-in-time database. Production research should replace both inputs with point-in-time membership, corporate-action, delisting, and fundamental datasets from a licensed vendor.

## Quick start

Run the following commands from the repository root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/build_sp500_data.py
jupyter notebook
```

The build command writes generated files to `data/SP500/raw/`:

- `stocks.csv`: symbol, company, sector, and industry metadata.
- `fundamentals.csv`: normalized company fundamentals used for graph construction.
- `values.csv`: balanced daily feature panel indexed by symbol and date.
- `adj.npy`: symmetric sparse adjacency matrix in the same symbol order.
- `download_report.json`: source parameters, exclusions, coverage, and graph diagnostics.
- `fundamentals_cache.json`: resumable cache for fundamental downloads.

Useful command-line options include:

```powershell
python scripts/build_sp500_data.py --period 5y --min-coverage 0.95 --top-k 12
python scripts/build_sp500_data.py --help
```

## Notebook workflow

The notebooks are designed to be run in numerical order:

1. `1-data_collection_and_preprocessing.ipynb` - build and inspect the S&P 500 research dataset.
2. `2-graph_creation.ipynb` - construct and visualize the sparse stock graph.
3. `3-torch_geometric_dataset.ipynb` - create temporal PyTorch Geometric samples.
4. `4-temporal_gnn_models.ipynb` - implement T-GCN and A3T-GCN models.
5. `5-stock_prices_forecasting.ipynb` - forecast stock features with temporal GNNs.
6. `6-stocks_clustering.ipynb` - cluster stocks with a temporal graph autoencoder.
7. `7-sp500_weights_optimization_via_drl.ipynb` - optimize portfolio weights with deep reinforcement learning.
8. `8-stock_trend_classification.ipynb` - classify future up/down trends with a temporal GNN.
9. `9-optimal_portfolio_selection.ipynb` - form portfolios from model probabilities.

Pretrained weights from the smaller upstream universe are intentionally not reused because their tensor dimensions and learned topology are incompatible with this universe. Train the classification notebook before running the final portfolio-selection workflow; checkpoint guidance is in `notebooks/models/saved_models/README.md`.

## Validation

Run the automated checks from the repository root:

```powershell
python -m pytest -q
```

The tests cover constituent normalization, price alignment, retry and cache behavior, sparse-graph invariants, PyTorch Geometric sample generation, and notebook migration checks.

## References

- Zhao et al., *Temporal Graph Neural Networks for Traffic Forecasting*, 2018, [arXiv:1811.05320](https://arxiv.org/abs/1811.05320).
- Zhu et al., *A3T-GCN: Attention Temporal Graph Convolutional Network for Traffic Forecasting*, 2021, [arXiv:2006.11583](https://arxiv.org/abs/2006.11583).
- Li et al., *Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting*, 2017, [arXiv:1707.01926](https://arxiv.org/abs/1707.01926).
- Pacreau, Lezmi, and Xu, *Graph Neural Networks for Asset Management*, 2021, [SSRN 3976168](https://ssrn.com/abstract=3976168).

## Acknowledgements

This repository is an S&P 500 adaptation of Timothe Watteau's original [Graph Neural Networks equity-analysis project](https://github.com/timothewt/SP100AnalysisWithGNNs). The migration adds a larger research universe, a resilient data pipeline, sparse graph construction, revised PyTorch Geometric datasets, updated notebooks, and automated validation.

## License

This project is licensed under the MIT License.
