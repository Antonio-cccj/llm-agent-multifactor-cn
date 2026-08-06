"""Data utilities for the current-constituent S&P 500 research universe."""

from __future__ import annotations

from collections.abc import Mapping
from io import StringIO
import json
from pathlib import Path
from typing import Any, Callable
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from ta.momentum import rsi
from ta.trend import macd
import yfinance as yf


SP500_WIKIPEDIA_URL = (
    "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
)
FUNDAMENTAL_FIELDS = [
    "marketCap",
    "trailingPE",
    "forwardPE",
    "pegRatio",
    "priceToBook",
    "trailingEps",
    "forwardEps",
    "bookValue",
    "payoutRatio",
    "beta",
    "fiveYearAvgDividendYield",
    "52WeekChange",
    "averageVolume",
    "enterpriseToRevenue",
    "profitMargins",
]


def normalize_yahoo_symbol(symbol: str) -> str:
    """Convert Wikipedia class-share notation to Yahoo Finance notation."""
    return str(symbol).strip().upper().replace(".", "-")


def normalize_constituent_table(table: pd.DataFrame) -> pd.DataFrame:
    """Normalize the Wikipedia S&P 500 table to the project schema."""
    required = {"Symbol", "Security", "GICS Sector", "GICS Sub-Industry"}
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(
            "Wikipedia table is missing "
            f"{sorted(missing)}. Available columns: {table.columns.tolist()}"
        )

    result = table.rename(
        columns={
            "Security": "Name",
            "GICS Sector": "Sector",
            "GICS Sub-Industry": "SubIndustry",
        }
    )[["Symbol", "Name", "Sector", "SubIndustry"]].copy()
    result["Symbol"] = result["Symbol"].map(normalize_yahoo_symbol)
    if result["Symbol"].duplicated().any():
        raise ValueError("Normalized S&P 500 symbols are not unique")
    return result.sort_values("Symbol").reset_index(drop=True)


def fetch_sp500_constituents(
    url: str = SP500_WIKIPEDIA_URL,
    opener: Callable[..., Any] = urlopen,
) -> pd.DataFrame:
    """Download and normalize the current S&P 500 constituent table."""
    request = Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0 Safari/537.36"
            )
        },
    )
    with opener(request, timeout=30) as response:
        html = response.read().decode("utf-8")
    return normalize_constituent_table(pd.read_html(StringIO(html))[0])


def _standardize(series: pd.Series) -> pd.Series:
    deviation = series.std()
    if not np.isfinite(deviation) or deviation == 0:
        return pd.Series(0.0, index=series.index)
    return (series - series.mean()) / deviation


def compute_price_features(history: pd.DataFrame) -> pd.DataFrame:
    """Create the price features used by the temporal graph notebooks."""
    if "Close" not in history.columns:
        raise ValueError("Price history must contain a Close column")

    close = pd.to_numeric(history["Close"], errors="coerce")
    log_return = np.log(close / close.shift(1))
    result = pd.DataFrame(index=history.index)
    result["Close"] = close
    result["NormClose"] = _standardize(close)
    result["DailyLogReturn"] = _standardize(log_return)
    for name, window, annualizer in (
        ("ALR1W", 5, 5),
        ("ALR2W", 10, 5),
        ("ALR1M", 21, 21),
        ("ALR2M", 42, 21),
    ):
        result[name] = _standardize(log_return.rolling(window).sum() * annualizer)
    result["RSI"] = rsi(close) / 100
    result["MACD"] = macd(close)
    return result.replace([np.inf, -np.inf], np.nan).dropna()


def align_price_histories(
    histories: Mapping[str, pd.DataFrame],
    min_coverage: float = 0.95,
) -> tuple[pd.DataFrame, list[str]]:
    """Filter and align price histories to a balanced symbol/date panel."""
    if not histories:
        raise ValueError("No price histories were supplied")
    if not 0 < min_coverage <= 1:
        raise ValueError("min_coverage must be in (0, 1]")

    calendar = pd.DatetimeIndex(
        sorted(set().union(*(pd.DatetimeIndex(frame.index) for frame in histories.values())))
    )
    retained = sorted(
        symbol
        for symbol, frame in histories.items()
        if len(pd.DatetimeIndex(frame.index).unique()) / len(calendar) >= min_coverage
    )
    if not retained:
        raise ValueError("No symbols meet the requested history coverage")

    featured = {
        symbol: compute_price_features(histories[symbol]).sort_index()
        for symbol in retained
    }
    common_dates = pd.DatetimeIndex(featured[retained[0]].index)
    for symbol in retained[1:]:
        common_dates = common_dates.intersection(featured[symbol].index)
    common_dates = common_dates.sort_values()
    if common_dates.empty:
        raise ValueError("Retained symbols do not share any feature dates")

    panel = pd.concat(
        {symbol: featured[symbol].loc[common_dates] for symbol in retained},
        names=["Symbol", "Date"],
    ).sort_index()
    if panel.groupby(level="Symbol").size().nunique() != 1:
        raise ValueError("Aligned price panel is not balanced")
    return panel, retained


def extract_price_histories(
    downloaded: pd.DataFrame,
    symbols: list[str],
) -> dict[str, pd.DataFrame]:
    """Split a batch yfinance download into one frame per available symbol."""
    if downloaded.empty:
        return {}

    result: dict[str, pd.DataFrame] = {}
    if isinstance(downloaded.columns, pd.MultiIndex):
        first_level = set(downloaded.columns.get_level_values(0))
        second_level = set(downloaded.columns.get_level_values(1))
        for symbol in sorted(symbols):
            if symbol in first_level:
                frame = downloaded[symbol].copy()
            elif symbol in second_level:
                frame = downloaded.xs(symbol, axis=1, level=1).copy()
            else:
                continue
            frame = frame.dropna(how="all")
            if not frame.empty and "Close" in frame.columns:
                frame.index = pd.to_datetime(frame.index).tz_localize(None)
                frame.index.name = "Date"
                result[symbol] = frame
    elif len(symbols) == 1 and "Close" in downloaded.columns:
        frame = downloaded.copy().dropna(how="all")
        frame.index = pd.to_datetime(frame.index).tz_localize(None)
        frame.index.name = "Date"
        if not frame.empty:
            result[symbols[0]] = frame
    return result


def normalize_fundamental_records(
    records: Mapping[str, Mapping[str, object]],
    symbols: list[str],
    fields: list[str] | None = None,
) -> pd.DataFrame:
    """Median-impute and standardize fundamental records in symbol order."""
    if fields is None:
        fields = list(
            dict.fromkeys(key for record in records.values() for key in record)
        )
    frame = pd.DataFrame.from_dict(records, orient="index").reindex(
        index=sorted(symbols), columns=fields
    )
    frame.index.name = "Symbol"
    frame = frame.apply(pd.to_numeric, errors="coerce")
    frame = frame.fillna(frame.median()).fillna(0.0)
    means = frame.mean()
    deviations = frame.std().replace(0, 1).fillna(1)
    return (frame - means) / deviations


def download_price_histories(
    symbols: list[str],
    period: str = "5y",
    batch_size: int = 50,
    retries: int = 2,
    timeout: float = 10.0,
    threads: int = 8,
    progress_callback: Callable[[str], None] | None = None,
    downloader: Callable[..., pd.DataFrame] = yf.download,
) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Download prices in batches and retry only unresolved symbols."""
    pending = sorted(set(symbols))
    requested_count = len(pending)
    histories: dict[str, pd.DataFrame] = {}
    for attempt in range(retries + 1):
        unresolved: list[str] = []
        batch_count = (len(pending) + batch_size - 1) // batch_size
        for start in range(0, len(pending), batch_size):
            batch = pending[start : start + batch_size]
            try:
                downloaded = downloader(
                    tickers=batch,
                    period=period,
                    group_by="ticker",
                    auto_adjust=False,
                    actions=False,
                    threads=threads,
                    progress=False,
                    timeout=timeout,
                )
            except Exception:
                unresolved.extend(batch)
            else:
                extracted = extract_price_histories(downloaded, batch)
                histories.update(extracted)
                unresolved.extend(
                    symbol for symbol in batch if symbol not in extracted
                )
            if progress_callback is not None:
                batch_number = start // batch_size + 1
                progress_callback(
                    f"Prices attempt {attempt + 1}/{retries + 1}, "
                    f"batch {batch_number}/{batch_count}: "
                    f"{len(histories)}/{requested_count} symbols resolved"
                )
        pending = sorted(set(unresolved))
        if not pending:
            break
    return histories, pending


def _write_fundamental_cache(
    path: Path,
    records: Mapping[str, Mapping[str, Any]],
) -> None:
    """Atomically checkpoint fundamental records."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(f"{path.suffix}.tmp")
    temporary_path.write_text(
        json.dumps(records, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def download_fundamental_records(
    symbols: list[str],
    cache_path: str | Path,
    retries: int = 2,
    info_loader: Callable[[str], Mapping[str, Any]] | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Download selected fundamentals while persisting a restartable JSON cache."""
    path = Path(cache_path)
    records: dict[str, dict[str, Any]] = {}
    if path.exists():
        cached = json.loads(path.read_text(encoding="utf-8"))
        records.update({str(key): dict(value) for key, value in cached.items()})
    if info_loader is None:
        info_loader = lambda symbol: yf.Ticker(symbol).info

    requested_symbols = sorted(set(symbols))
    failed: list[str] = []
    for position, symbol in enumerate(requested_symbols, start=1):
        if symbol in records:
            if progress_callback is not None:
                progress_callback(
                    f"Fundamentals {position}/{len(requested_symbols)}: "
                    f"{symbol} loaded from cache"
                )
            continue
        for attempt in range(retries + 1):
            try:
                info = info_loader(symbol)
                if not isinstance(info, Mapping) or not info:
                    raise ValueError("empty fundamental record")
                records[symbol] = {
                    field: info.get(field) for field in FUNDAMENTAL_FIELDS
                }
                _write_fundamental_cache(path, records)
                break
            except Exception:
                if attempt == retries:
                    failed.append(symbol)
        if progress_callback is not None:
            outcome = "failed" if symbol in failed else "downloaded"
            progress_callback(
                f"Fundamentals {position}/{len(requested_symbols)}: "
                f"{symbol} {outcome}"
            )

    _write_fundamental_cache(path, records)
    requested_records = {
        symbol: records[symbol] for symbol in sorted(set(symbols)) if symbol in records
    }
    return requested_records, sorted(failed)


def build_sparse_adjacency(
    stocks: pd.DataFrame,
    fundamentals: pd.DataFrame,
    top_k: int = 12,
    sector_bonus: float = 0.05,
) -> np.ndarray:
    """Build a symmetric top-k graph from fundamentals and sector membership."""
    if "Sector" not in stocks.columns:
        raise ValueError("stocks must contain a Sector column")
    if set(stocks.index) != set(fundamentals.index):
        raise ValueError("stocks and fundamentals must contain the same symbols")
    if top_k < 1:
        raise ValueError("top_k must be positive")

    fundamentals = fundamentals.reindex(stocks.index)
    similarity = (
        fundamentals.transpose()
        .corr(method="spearman")
        .abs()
        .fillna(0.0)
        .to_numpy(dtype=float)
    )
    sectors = stocks["Sector"].astype(str).to_numpy()
    shared_sector = (sectors[:, None] == sectors[None, :]).astype(float)
    scores = similarity + shared_sector * float(sector_bonus)
    np.fill_diagonal(scores, 0.0)

    node_count = len(stocks)
    neighbor_count = min(top_k, max(0, node_count - 1))
    directed = np.zeros_like(scores)
    if neighbor_count:
        for row_index, row in enumerate(scores):
            neighbor_indexes = np.argpartition(row, -neighbor_count)[-neighbor_count:]
            positive_indexes = neighbor_indexes[row[neighbor_indexes] > 0]
            directed[row_index, positive_indexes] = row[positive_indexes]

    adjacency = np.maximum(directed, directed.T)
    np.fill_diagonal(adjacency, 0.0)
    maximum = adjacency.max(initial=0.0)
    if maximum > 0:
        adjacency /= maximum
    return adjacency


def build_sp500_artifacts(
    output_dir: str | Path,
    period: str = "5y",
    top_k: int = 12,
    min_coverage: float = 0.95,
    constituents: pd.DataFrame | None = None,
    price_histories: Mapping[str, pd.DataFrame] | None = None,
    fundamental_records: Mapping[str, Mapping[str, object]] | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, object]:
    """Build all raw artifacts required by the S&P 500 notebooks."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    if constituents is None:
        constituents = fetch_sp500_constituents()
    required_columns = {"Symbol", "Name", "Sector", "SubIndustry"}
    if not required_columns.issubset(constituents.columns):
        raise ValueError(
            f"Constituents must contain {sorted(required_columns)}"
        )
    constituents = constituents.copy()
    constituents["Symbol"] = constituents["Symbol"].map(normalize_yahoo_symbol)
    constituents = constituents.sort_values("Symbol").reset_index(drop=True)
    requested_symbols = constituents["Symbol"].tolist()

    price_failures: list[str] = []
    if price_histories is None:
        downloaded, price_failures = download_price_histories(
            requested_symbols,
            period=period,
            progress_callback=progress_callback,
        )
        price_histories = downloaded
    panel, retained_symbols = align_price_histories(
        price_histories, min_coverage=min_coverage
    )
    retained_symbols = [
        symbol for symbol in retained_symbols if symbol in set(requested_symbols)
    ]
    if not retained_symbols:
        raise ValueError("No requested S&P 500 symbols survived price alignment")
    panel = panel.loc[retained_symbols]

    fundamental_failures: list[str] = []
    if fundamental_records is None:
        downloaded_records, fundamental_failures = download_fundamental_records(
            retained_symbols,
            destination / "fundamentals_cache.json",
            progress_callback=progress_callback,
        )
        fundamental_records = downloaded_records
    fundamentals = normalize_fundamental_records(
        fundamental_records,
        retained_symbols,
        fields=FUNDAMENTAL_FIELDS,
    )

    stocks = (
        constituents.set_index("Symbol")
        .loc[retained_symbols, ["Name", "Sector", "SubIndustry"]]
        .copy()
    )
    adjacency = build_sparse_adjacency(
        stocks, fundamentals, top_k=top_k
    )

    stocks.to_csv(destination / "stocks.csv")
    fundamentals.to_csv(destination / "fundamentals.csv")
    panel.to_csv(destination / "values.csv")
    np.save(destination / "adj.npy", adjacency)

    dates = panel.index.get_level_values("Date")
    report: dict[str, object] = {
        "requested_count": len(requested_symbols),
        "retained_count": len(retained_symbols),
        "requested_symbols": requested_symbols,
        "retained_symbols": retained_symbols,
        "price_failures": sorted(set(price_failures)),
        "fundamental_failures": sorted(set(fundamental_failures)),
        "start_date": str(pd.Timestamp(dates.min()).date()),
        "end_date": str(pd.Timestamp(dates.max()).date()),
        "period": period,
        "top_k": top_k,
        "min_coverage": min_coverage,
    }
    (destination / "download_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    return report
