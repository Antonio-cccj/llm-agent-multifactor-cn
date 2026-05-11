"""Factor agent.

Reads OHLCV + research reports from the DB, computes the 22 price-volume
factors and 1 LLM text factor, runs the full pipeline
(``preprocess -> neutralize -> orthogonalize``) and returns a wide composite
factor DataFrame.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from core.data import IngestService
from core.llm import build_llm
from core.logger import get_logger
from factors.fundamental.value import EPbyMcap
from factors.pipeline import (
    combine_equal_weight,
    combine_ic_weighted,
    gram_schmidt,
    mad_winsorize,
    neutralize,
    zscore,
)
from factors.price_volume import PRICE_VOLUME_FACTORS
from factors.text_llm import ReportParser, build_sentiment_factor

log = get_logger(__name__)


@dataclass
class FactorPanel:
    pv_factors: dict[str, pd.DataFrame]
    fund_factors: dict[str, pd.DataFrame]
    text_factor: pd.DataFrame
    composite: pd.DataFrame

    def all_factors(self) -> dict[str, pd.DataFrame]:
        out: dict[str, pd.DataFrame] = {}
        out.update(self.pv_factors)
        out.update(self.fund_factors)
        out["llm_text"] = self.text_factor
        out["composite"] = self.composite
        return out


@dataclass
class FactorAgent:
    ingest: IngestService = field(default_factory=IngestService)
    use_lightgbm: bool = False

    def run(self) -> FactorPanel:
        log.info("FactorAgent: start")
        ohlcv = self.ingest.load_ohlcv()
        reports = self.ingest.load_research_reports()
        if ohlcv.empty:
            raise RuntimeError("OHLCV table empty; run DataAgent first")

        # 1. Compute raw factors.
        pv_raw = {f.name: f.compute(ohlcv) for f in PRICE_VOLUME_FACTORS}
        fund_raw = {"ep_ratio": EPbyMcap().compute(ohlcv)}

        # 2. LLM text factor.
        parser = ReportParser(llm=build_llm())
        parsed = parser.parse_dataframe(reports) if not reports.empty else pd.DataFrame()
        universe = list(next(iter(pv_raw.values())).columns)
        trade_dates = pd.DatetimeIndex(next(iter(pv_raw.values())).index)
        text_raw = build_sentiment_factor(parsed, universe, trade_dates)

        # 3. Preprocess (winsorise + Z-score per date).
        def prep(df: pd.DataFrame) -> pd.DataFrame:
            return zscore(mad_winsorize(df))

        pv_clean = {n: prep(v) for n, v in pv_raw.items()}
        fund_clean = {n: prep(v) for n, v in fund_raw.items()}
        text_clean = prep(text_raw)

        # 4. Neutralise against log-mcap + industry.
        mcap = ohlcv.pivot(index="trade_date", columns="ts_code", values="circ_mv")
        mcap.index = pd.to_datetime(mcap.index)
        from sqlalchemy import text as sql_text

        with self.ingest.engine.begin() as conn:
            stocks = pd.read_sql(sql_text("SELECT ts_code, industry FROM stocks"), conn)
        industry = stocks.set_index("ts_code")["industry"]

        # Align mcap index to factor index (factors use python `date`, mcap is
        # datetime); we reindex by string for safety.
        def align(df: pd.DataFrame) -> pd.DataFrame:
            df = df.copy()
            df.index = pd.to_datetime(df.index)
            return df

        mcap_a = align(mcap)
        pv_neut = {n: neutralize(align(v), mcap_a, industry) for n, v in pv_clean.items()}
        fund_neut = {n: neutralize(align(v), mcap_a, industry) for n, v in fund_clean.items()}
        text_neut = neutralize(align(text_clean), mcap_a, industry)

        # 5. Orthogonalise text factor against price-volume bucket.
        text_orth = gram_schmidt(text_neut, list(pv_neut.values()))

        # 6. Composite blend (IC-weighted if forward returns available, else EW).
        all_for_blend = list(pv_neut.values()) + list(fund_neut.values()) + [text_orth]
        close = ohlcv.pivot(index="trade_date", columns="ts_code", values="close").sort_index()
        close.index = pd.to_datetime(close.index)
        fwd = close.pct_change().shift(-1)
        try:
            composite = combine_ic_weighted(all_for_blend, fwd, window=60)
            if composite.isna().all().all():
                raise RuntimeError("IC blend produced all-NaN")
        except Exception as e:
            log.warning("IC-weighted blend fell back to equal-weight: {}", e)
            composite = combine_equal_weight(all_for_blend)

        # Persist long-format factor panel for downstream introspection.
        self._persist_panel(pv_neut, fund_neut, text_orth, composite)
        log.info("FactorAgent: done | pv={} fund={} text_orth_shape={}", len(pv_neut), len(fund_neut), text_orth.shape)
        return FactorPanel(
            pv_factors=pv_neut,
            fund_factors=fund_neut,
            text_factor=text_orth,
            composite=composite,
        )

    def _persist_panel(self, pv: dict, fund: dict, text_orth: pd.DataFrame, composite: pd.DataFrame) -> None:
        rows: list[dict] = []
        all_factors = {**pv, **fund, "llm_text": text_orth, "composite": composite}
        for name, df in all_factors.items():
            if df is None or df.empty:
                continue
            tall = (
                df.reset_index()
                .melt(id_vars=[df.index.name or "index"], var_name="ts_code", value_name="value")
                .rename(columns={df.index.name or "index": "trade_date"})
            )
            tall = tall.dropna(subset=["value"])
            tall["factor_name"] = name
            rows.append(tall[["factor_name", "ts_code", "trade_date", "value"]])
        if not rows:
            return
        big = pd.concat(rows, ignore_index=True)
        big["trade_date"] = pd.to_datetime(big["trade_date"]).dt.date
        from sqlalchemy import text as sql_text

        with self.ingest.engine.begin() as conn:
            # Truncate factor panel before writing (small table; safer than UPSERT).
            conn.execute(sql_text("DELETE FROM factor_panel"))
            from core.data.ingest import _safe_chunksize

            big.to_sql(
                "factor_panel",
                conn,
                if_exists="append",
                index=False,
                method="multi",
                chunksize=_safe_chunksize(len(big.columns)),
            )
        log.info("persisted factor_panel rows={}", len(big))
