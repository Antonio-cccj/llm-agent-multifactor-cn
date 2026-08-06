import json
from io import BytesIO

import numpy as np
import pandas as pd
import pytest

from notebooks.datasets.sp500_data import (
    align_price_histories,
    build_sp500_artifacts,
    build_sparse_adjacency,
    compute_price_features,
    download_fundamental_records,
    download_price_histories,
    extract_price_histories,
    fetch_sp500_constituents,
    normalize_constituent_table,
    normalize_fundamental_records,
    normalize_yahoo_symbol,
)


def test_fetch_sp500_constituents_uses_browser_user_agent():
    captured = {}
    html = b"""
        <table>
          <thead><tr><th>Symbol</th><th>Security</th><th>GICS Sector</th><th>GICS Sub-Industry</th></tr></thead>
          <tbody><tr><td>BRK.B</td><td>Berkshire Hathaway</td><td>Financials</td><td>Multi-Sector Holdings</td></tr></tbody>
        </table>
    """

    def fake_opener(request, timeout):
        captured["user_agent"] = request.get_header("User-agent")
        captured["timeout"] = timeout
        return BytesIO(html)

    result = fetch_sp500_constituents(
        "https://example.test/constituents",
        opener=fake_opener,
    )

    assert captured["user_agent"].startswith("Mozilla/5.0")
    assert captured["timeout"] == 30
    assert result["Symbol"].tolist() == ["BRK-B"]


def test_normalize_yahoo_symbol_handles_class_shares():
    assert normalize_yahoo_symbol("BRK.B") == "BRK-B"
    assert normalize_yahoo_symbol("BF.B") == "BF-B"
    assert normalize_yahoo_symbol("AAPL") == "AAPL"


def test_normalize_constituent_table_maps_wikipedia_schema():
    source = pd.DataFrame(
        {
            "Symbol": ["BRK.B", "AAPL"],
            "Security": ["Berkshire Hathaway", "Apple Inc."],
            "GICS Sector": ["Financials", "Information Technology"],
            "GICS Sub-Industry": [
                "Multi-Sector Holdings",
                "Technology Hardware",
            ],
        }
    )

    result = normalize_constituent_table(source)

    assert result.columns.tolist() == ["Symbol", "Name", "Sector", "SubIndustry"]
    assert result["Symbol"].tolist() == ["AAPL", "BRK-B"]


def test_normalize_constituent_table_rejects_schema_drift():
    with pytest.raises(ValueError, match="Available columns"):
        normalize_constituent_table(pd.DataFrame({"Ticker": ["AAPL"]}))


def make_history(start: str, periods: int, missing_position: int | None = None):
    index = pd.bdate_range(start, periods=periods, name="Date")
    close = pd.Series(np.linspace(100, 130, periods), index=index)
    history = pd.DataFrame({"Close": close, "Volume": 1_000_000}, index=index)
    if missing_position is not None:
        history = history.drop(history.index[missing_position])
    return history


def test_compute_price_features_returns_finite_expected_columns():
    result = compute_price_features(make_history("2024-01-02", 90))

    expected = {
        "Close",
        "NormClose",
        "DailyLogReturn",
        "ALR1W",
        "ALR2W",
        "ALR1M",
        "ALR2M",
        "RSI",
        "MACD",
    }
    assert expected == set(result.columns)
    assert np.isfinite(result.to_numpy()).all()


def test_align_price_histories_creates_balanced_sorted_panel():
    histories = {
        "MSFT": make_history("2024-01-02", 90),
        "AAPL": make_history("2024-01-02", 90, missing_position=70),
    }

    panel, retained = align_price_histories(histories, min_coverage=0.95)

    counts = panel.groupby(level="Symbol").size()
    assert retained == ["AAPL", "MSFT"]
    assert counts.nunique() == 1
    assert panel.index.is_monotonic_increasing
    aapl_dates = panel.loc["AAPL"].index
    msft_dates = panel.loc["MSFT"].index
    assert aapl_dates.equals(msft_dates)


def test_align_price_histories_rejects_insufficient_coverage():
    histories = {
        "LONG": make_history("2024-01-02", 90),
        "SHORT": make_history("2024-03-01", 50),
    }

    panel, retained = align_price_histories(histories, min_coverage=0.90)

    assert retained == ["LONG"]
    assert panel.index.get_level_values("Symbol").unique().tolist() == ["LONG"]


def test_extract_price_histories_splits_yfinance_ticker_columns():
    dates = pd.bdate_range("2024-01-02", periods=3, name="Date")
    columns = pd.MultiIndex.from_product(
        [["AAPL", "MSFT"], ["Close", "Volume"]],
        names=["Ticker", "Price"],
    )
    downloaded = pd.DataFrame(
        [
            [100.0, 10.0, 200.0, 20.0],
            [101.0, 11.0, 201.0, 21.0],
            [102.0, 12.0, 202.0, 22.0],
        ],
        index=dates,
        columns=columns,
    )

    result = extract_price_histories(downloaded, ["MSFT", "AAPL"])

    assert sorted(result) == ["AAPL", "MSFT"]
    assert result["AAPL"]["Close"].tolist() == [100.0, 101.0, 102.0]
    assert result["MSFT"]["Volume"].tolist() == [20.0, 21.0, 22.0]


def test_normalize_fundamental_records_imputes_and_standardizes():
    records = {
        "AAPL": {"marketCap": 100.0, "beta": 1.2},
        "MSFT": {"marketCap": 200.0, "beta": None},
        "NVDA": {"marketCap": 300.0, "beta": 1.8},
    }

    result = normalize_fundamental_records(records, ["NVDA", "AAPL", "MSFT"])

    assert result.index.tolist() == ["AAPL", "MSFT", "NVDA"]
    assert result.columns.tolist() == ["marketCap", "beta"]
    assert np.isfinite(result.to_numpy()).all()
    assert np.allclose(result.mean().to_numpy(), 0.0)


def test_download_price_histories_retries_failed_batches():
    calls: list[tuple[str, ...]] = []
    options: list[dict[str, object]] = []
    progress_messages: list[str] = []

    def fake_downloader(tickers, **kwargs):
        batch = tuple(tickers)
        calls.append(batch)
        options.append(kwargs)
        if batch == ("AAPL",) and calls.count(batch) == 1:
            raise RuntimeError("temporary failure")
        history = make_history("2024-01-02", 3)
        history.columns = pd.MultiIndex.from_product([batch, history.columns])
        return history

    result, failed = download_price_histories(
        ["MSFT", "AAPL"],
        batch_size=1,
        retries=1,
        timeout=7.5,
        threads=4,
        progress_callback=progress_messages.append,
        downloader=fake_downloader,
    )

    assert sorted(result) == ["AAPL", "MSFT"]
    assert failed == []
    assert calls.count(("AAPL",)) == 2
    assert all(option["timeout"] == 7.5 for option in options)
    assert all(option["threads"] == 4 for option in options)
    assert len(progress_messages) == len(calls)


def test_download_fundamental_records_uses_json_cache(tmp_path):
    calls: list[str] = []

    def fake_info_loader(symbol: str):
        calls.append(symbol)
        return {"symbol": symbol, "marketCap": 100.0}

    cache_path = tmp_path / "fundamentals_cache.json"
    first, first_failed = download_fundamental_records(
        ["MSFT", "AAPL"], cache_path, info_loader=fake_info_loader
    )
    second, second_failed = download_fundamental_records(
        ["MSFT", "AAPL"], cache_path, info_loader=fake_info_loader
    )

    assert sorted(first) == ["AAPL", "MSFT"]
    assert first == second
    assert first_failed == second_failed == []
    assert calls == ["AAPL", "MSFT"]


def test_download_fundamental_records_checkpoints_each_success(tmp_path):
    cache_path = tmp_path / "fundamentals_cache.json"

    def interrupted_loader(symbol: str):
        if symbol == "AAPL":
            return {"marketCap": 100.0}
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        download_fundamental_records(
            ["AAPL", "MSFT"],
            cache_path,
            info_loader=interrupted_loader,
        )

    persisted = json.loads(cache_path.read_text(encoding="utf-8"))
    assert persisted["AAPL"]["marketCap"] == 100.0


def test_build_sparse_adjacency_is_symmetric_normalized_and_bounded():
    symbols = [f"S{i}" for i in range(8)]
    stocks = pd.DataFrame(
        {"Symbol": symbols, "Sector": ["A"] * 4 + ["B"] * 4}
    ).set_index("Symbol")
    fundamentals = pd.DataFrame(
        np.arange(40, dtype=float).reshape(8, 5), index=symbols
    )

    adjacency = build_sparse_adjacency(
        stocks, fundamentals, top_k=2, sector_bonus=0.05
    )

    assert adjacency.shape == (8, 8)
    assert np.allclose(adjacency, adjacency.T)
    assert np.allclose(np.diag(adjacency), 0)
    assert 0 <= adjacency.min() <= adjacency.max() <= 1
    assert np.count_nonzero(adjacency) <= 8 * 4


def test_build_sparse_adjacency_rejects_symbol_order_mismatch():
    stocks = pd.DataFrame(
        {"Symbol": ["AAPL", "MSFT"], "Sector": ["Tech", "Tech"]}
    ).set_index("Symbol")
    fundamentals = pd.DataFrame({"beta": [1.1]}, index=["AAPL"])

    with pytest.raises(ValueError, match="same symbols"):
        build_sparse_adjacency(stocks, fundamentals)


def test_build_sp500_artifacts_writes_consistent_files(tmp_path):
    constituents = pd.DataFrame(
        {
            "Symbol": ["MSFT", "AAPL"],
            "Name": ["Microsoft", "Apple"],
            "Sector": ["Information Technology", "Information Technology"],
            "SubIndustry": ["Systems Software", "Technology Hardware"],
        }
    )
    histories = {
        "MSFT": make_history("2024-01-02", 90),
        "AAPL": make_history("2024-01-02", 90),
    }
    records = {
        "MSFT": {"marketCap": 200.0, "beta": 1.0},
        "AAPL": {"marketCap": 100.0, "beta": 1.2},
    }

    report = build_sp500_artifacts(
        tmp_path,
        constituents=constituents,
        price_histories=histories,
        fundamental_records=records,
        top_k=1,
    )

    assert report["requested_count"] == report["retained_count"] == 2
    assert (tmp_path / "stocks.csv").exists()
    assert (tmp_path / "fundamentals.csv").exists()
    assert (tmp_path / "values.csv").exists()
    assert np.load(tmp_path / "adj.npy").shape == (2, 2)
    persisted_report = json.loads(
        (tmp_path / "download_report.json").read_text(encoding="utf-8")
    )
    assert persisted_report["retained_symbols"] == ["AAPL", "MSFT"]
