"""Data acquisition agent.

Responsibilities
----------------
1. Ensure the database schema exists.
2. Ingest the universe, OHLCV and broker research reports for the configured date range.
3. Upsert research-report summaries into the Chroma vector store.

The agent exposes a single :meth:`run` so it can be orchestrated alongside the
other three agents in a uniform way.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from core.config import settings
from core.data import IngestService
from core.logger import get_logger
from core.rag import ChromaStore

log = get_logger(__name__)


@dataclass
class DataAgent:
    use_samples: bool = False
    ingest: IngestService = field(default_factory=IngestService)
    store: ChromaStore = field(default_factory=ChromaStore)

    def run(self, start: str | None = None, endd: str | None = None) -> dict[str, Any]:
        start = start or settings.backtest_start
        endd = endd or settings.backtest_end
        log.info("DataAgent: start | range=[{}..{}] use_samples={}", start, endd, self.use_samples)
        self.ingest.init_schema()
        n_uni = self.ingest.ingest_universe(use_samples=self.use_samples)
        codes = self._fetch_codes()
        n_ohlcv = self.ingest.ingest_ohlcv(codes, start=start, endd=endd, use_samples=self.use_samples)
        n_rep = self.ingest.ingest_research_reports(codes, start=start, endd=endd, use_samples=self.use_samples)
        n_vec = self._upsert_reports_into_chroma()
        log.info(
            "DataAgent: done | stocks={} ohlcv={} reports={} chroma={}",
            n_uni, n_ohlcv, n_rep, n_vec,
        )
        return {"stocks": n_uni, "ohlcv": n_ohlcv, "reports": n_rep, "chroma_upserts": n_vec}

    def _fetch_codes(self) -> list[str]:
        from sqlalchemy import text

        with self.ingest.engine.begin() as conn:
            return [r[0] for r in conn.execute(text("SELECT ts_code FROM stocks")).fetchall()]

    def _upsert_reports_into_chroma(self) -> int:
        reports = self.ingest.load_research_reports()
        if reports.empty:
            return 0
        ids = reports["report_id"].astype(str).tolist()
        texts = [
            f"{r['title']}\n{r['summary']}"
            for _, r in reports.iterrows()
        ]
        metas = [
            {
                "ts_code": str(r["ts_code"]),
                "report_date": str(r["report_date"]),
                "broker": str(r.get("broker", "")),
                "rating": str(r.get("rating", "")),
            }
            for _, r in reports.iterrows()
        ]
        return self.store.upsert(ids=ids, texts=texts, metadatas=metas)
