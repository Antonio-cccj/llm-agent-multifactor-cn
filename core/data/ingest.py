"""Database ingest service for the multi-factor project.

Adds :meth:`ingest_research_reports` on top of the project-1 ingest API so the
LLM text factor pipeline has a normalised table to read from.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from core.config import settings
from core.data.akshare_client import AkshareClient
from core.data.sample_loader import SampleLoader
from core.data.tushare_client import TushareClient
from core.logger import get_logger

log = get_logger(__name__)

_SCHEMA_PATH = Path(__file__).parent / "schema.sql"

# SQLite caps statement params at 999; we chunk to stay below that ceiling.
_SQLITE_MAX_VARS = 900


def _safe_chunksize(n_cols: int) -> int:
    return max(1, _SQLITE_MAX_VARS // max(1, n_cols))


class IngestService:
    def __init__(self, database_url: str | None = None) -> None:
        self.database_url = database_url or settings.database_url
        if self.database_url.startswith("sqlite:///"):
            db_path = Path(self.database_url.replace("sqlite:///", "", 1))
            db_path.parent.mkdir(parents=True, exist_ok=True)
        self.engine: Engine = create_engine(self.database_url, future=True)
        self.tushare = TushareClient()
        self.akshare = AkshareClient()
        self.samples = SampleLoader()

    # ---------------------------------------------------------------- schema
    def init_schema(self) -> None:
        ddl = _SCHEMA_PATH.read_text(encoding="utf-8")
        log.info("initialising schema at {}", self.database_url)
        with self.engine.begin() as conn:
            for stmt in [s.strip() for s in ddl.split(";\n") if s.strip()]:
                conn.execute(text(stmt))

    # --------------------------------------------------------------- ingest
    def ingest_universe(self, use_samples: bool = False) -> int:
        df = self._fetch_universe(use_samples)
        if df is None or df.empty:
            return 0
        with self.engine.begin() as conn:
            conn.execute(text("DELETE FROM stocks"))
            df.to_sql("stocks", conn, if_exists="append", index=False)
        log.info("ingested universe rows={}", len(df))
        return len(df)

    def ingest_ohlcv(
        self,
        codes: Iterable[str],
        start: str | None = None,
        endd: str | None = None,
        use_samples: bool = False,
    ) -> int:
        start = start or settings.backtest_start
        endd = endd or settings.backtest_end
        df = self._fetch_ohlcv(list(codes), start, endd, use_samples)
        if df.empty:
            return 0
        # The OHLCV table has more columns (pe_ttm/pb/turnover); pad missing.
        for col in ("pe_ttm", "pb", "turnover"):
            if col not in df.columns:
                df[col] = None
        with self.engine.begin() as conn:
            for code in df["ts_code"].unique():
                conn.execute(
                    text("DELETE FROM ohlcv_daily WHERE ts_code = :c AND trade_date BETWEEN :s AND :e"),
                    {"c": code, "s": start, "e": endd},
                )
            df.to_sql(
                "ohlcv_daily",
                conn,
                if_exists="append",
                index=False,
                method="multi",
                chunksize=_safe_chunksize(len(df.columns)),
            )
        log.info("ingested ohlcv rows={} codes={}", len(df), len(df["ts_code"].unique()))
        return len(df)

    def ingest_research_reports(
        self,
        codes: Iterable[str],
        start: str | None = None,
        endd: str | None = None,
        use_samples: bool = False,
    ) -> int:
        """Insert broker research reports.  Only the sample source is wired up
        out of the box; users can extend this with their own scrapers."""
        start = start or settings.backtest_start
        endd = endd or settings.backtest_end
        codes = list(codes)
        df = self.samples.research_reports(codes, start, endd) if use_samples else self.samples.research_reports(codes, start, endd)
        if df.empty:
            return 0
        with self.engine.begin() as conn:
            # Idempotent re-runs: clear the date range first.
            conn.execute(
                text("DELETE FROM research_reports WHERE report_date BETWEEN :s AND :e"),
                {"s": start, "e": endd},
            )
            df.to_sql(
                "research_reports",
                conn,
                if_exists="append",
                index=False,
                method="multi",
                chunksize=_safe_chunksize(len(df.columns)),
            )
        log.info("ingested research_reports rows={}", len(df))
        return len(df)

    # ------------------------------------------------------------------ read
    def load_ohlcv(self, codes=None, start=None, endd=None) -> pd.DataFrame:
        codes = list(codes) if codes else None
        q = "SELECT * FROM ohlcv_daily"
        clauses, params = [], {}
        if codes:
            placeholders = ", ".join(f":c{i}" for i in range(len(codes)))
            clauses.append(f"ts_code IN ({placeholders})")
            params.update({f"c{i}": c for i, c in enumerate(codes)})
        if start:
            clauses.append("trade_date >= :s")
            params["s"] = start
        if endd:
            clauses.append("trade_date <= :e")
            params["e"] = endd
        if clauses:
            q += " WHERE " + " AND ".join(clauses)
        q += " ORDER BY ts_code, trade_date"
        with self.engine.begin() as conn:
            df = pd.read_sql(text(q), conn, params=params)
        if not df.empty:
            df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
        return df

    def load_research_reports(self, codes=None, start=None, endd=None) -> pd.DataFrame:
        codes = list(codes) if codes else None
        q = "SELECT * FROM research_reports"
        clauses, params = [], {}
        if codes:
            placeholders = ", ".join(f":c{i}" for i in range(len(codes)))
            clauses.append(f"ts_code IN ({placeholders})")
            params.update({f"c{i}": c for i, c in enumerate(codes)})
        if start:
            clauses.append("report_date >= :s")
            params["s"] = start
        if endd:
            clauses.append("report_date <= :e")
            params["e"] = endd
        if clauses:
            q += " WHERE " + " AND ".join(clauses)
        with self.engine.begin() as conn:
            df = pd.read_sql(text(q), conn, params=params)
        return df

    # -------------------------------------------------------------- private
    def _fetch_universe(self, use_samples: bool) -> pd.DataFrame:
        if use_samples:
            return self.samples.stocks()
        if self.tushare.available:
            df = self.tushare.stock_basic()
            if df is not None and not df.empty:
                return df
        if self.akshare.available:
            try:
                return self.akshare.stock_basic()
            except Exception as e:
                log.warning("akshare stock_basic failed: {}", e)
        return self.samples.stocks()

    def _fetch_ohlcv(self, codes: list[str], start: str, endd: str, use_samples: bool) -> pd.DataFrame:
        if use_samples:
            return self.samples.ohlcv(codes, start, endd)
        if self.tushare.available:
            frames = []
            for c in codes:
                df = self.tushare.daily(c, start, endd)
                if df is not None and not df.empty:
                    frames.append(df)
            if frames:
                return pd.concat(frames, ignore_index=True)
        if self.akshare.available:
            frames = []
            for c in codes:
                try:
                    df = self.akshare.daily(c, start, endd)
                    if not df.empty:
                        frames.append(df)
                except Exception as e:
                    log.warning("akshare daily failed for {}: {}", c, e)
            if frames:
                return pd.concat(frames, ignore_index=True)
        return self.samples.ohlcv(codes, start, endd)
