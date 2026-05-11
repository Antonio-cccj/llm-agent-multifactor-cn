"""Offline sample loader for llm-agent-multifactor-cn.

Generates a synthetic universe of 30 stocks with daily OHLCV that has a built-in
"alpha" signal (a hidden factor) plus a small library of synthetic broker
research reports.  Enough to exercise the factor pipeline + LLM agent end-to-end
without any API access.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from core.logger import get_logger

log = get_logger(__name__)


# --------------------------------------------------------- universe (30 stocks)
_INDUSTRIES = ["白酒", "银行", "保险", "家电", "医药", "食品", "新能源", "半导体", "地产", "煤炭"]


def _build_universe() -> list[dict]:
    """30 codes, 3 per industry, all SH/SZ.  Stable & deterministic."""
    universe = []
    base = 600000
    for i, ind in enumerate(_INDUSTRIES):
        for j in range(3):
            code = base + 100 * i + j
            ts_code = f"{code:06d}." + ("SH" if code >= 600000 else "SZ")
            universe.append({
                "ts_code": ts_code,
                "name": f"{ind}{j+1}号",
                "industry": ind,
            })
    return universe


SAMPLE_UNIVERSE: list[dict] = _build_universe()

# Brokers used in the synthetic research reports.
_BROKERS = ["中信证券", "国泰君安", "海通证券", "招商证券", "中金公司", "广发证券", "申万宏源", "华泰证券"]

_RATING_POSITIVE = ["买入", "增持", "强烈推荐"]
_RATING_NEGATIVE = ["卖出", "减持"]
_RATING_NEUTRAL = ["中性", "持有"]


class SampleLoader:
    """Deterministic synthetic data for the multi-factor pipeline."""

    def __init__(self, seed: int = 2026, csv_dir: Path | None = None) -> None:
        self._seed = seed
        self._csv_dir = Path(csv_dir) if csv_dir else None

    # ----------------------------------------------------- master tables
    def stocks(self) -> pd.DataFrame:
        df = pd.DataFrame(SAMPLE_UNIVERSE)
        df["market"] = df["ts_code"].str[-2:]
        df["list_date"] = date(2010, 1, 1)
        return df[["ts_code", "name", "industry", "market", "list_date"]]

    # ---------------------------------------------------------- OHLCV
    def ohlcv(self, codes: Iterable[str], start: str, endd: str) -> pd.DataFrame:
        """Generate OHLCV with a hidden alpha embedded in 1-day forward returns.

        The hidden alpha is driven by ``code_index % 5`` so that downstream
        factor IC tests should detect a positive signal.
        """
        codes = list(codes)
        rng = np.random.default_rng(self._seed)
        cal = pd.bdate_range(start=start, end=endd)
        T = len(cal)
        if T == 0:
            return pd.DataFrame()

        # Random market factor + 10 industry factors + idiosyncratic noise.
        mkt = rng.normal(2e-4, 0.012, size=T)
        ind_factors = {ind: rng.normal(0, 0.008, size=T) for ind in _INDUSTRIES}

        rows = []
        for idx, code in enumerate(codes):
            stock = next((s for s in SAMPLE_UNIVERSE if s["ts_code"] == code), None)
            ind = stock["industry"] if stock else "Other"
            # Hidden alpha tied to a deterministic per-stock factor exposure.
            alpha = (idx % 5 - 2) * 1e-4
            # Daily noise & price path.
            idio = rng.normal(0, 0.012, size=T)
            ind_load = rng.uniform(0.6, 1.2)
            log_ret = alpha + mkt + ind_load * ind_factors.get(ind, mkt) + idio
            price = 30.0 + (idx * 1.7) % 50.0  # starting price
            close = price * np.exp(np.cumsum(log_ret))

            highs = close * (1.0 + np.abs(rng.normal(0, 0.005, size=T)))
            lows = close * (1.0 - np.abs(rng.normal(0, 0.005, size=T)))
            opens = close * (1.0 + rng.normal(0, 0.003, size=T))
            volume = rng.lognormal(mean=15, sigma=0.5, size=T)
            amount = volume * close
            # Synthetic fundamentals so the data layer's columns are populated.
            pe = np.clip(rng.normal(20, 8, size=T), 5, 100)
            pb = np.clip(rng.normal(3, 1.5, size=T), 0.5, 12)
            turnover = np.clip(rng.normal(2.0, 1.0, size=T), 0.1, 15.0)

            for i, d in enumerate(cal):
                rows.append(
                    {
                        "ts_code": code,
                        "trade_date": d.date(),
                        "open": float(opens[i]),
                        "high": float(highs[i]),
                        "low": float(lows[i]),
                        "close": float(close[i]),
                        "volume": float(volume[i]),
                        "amount": float(amount[i]),
                        "adj_factor": 1.0,
                        "circ_mv": float(close[i] * volume[i] * 100),
                        "pe_ttm": float(pe[i]),
                        "pb": float(pb[i]),
                        "turnover": float(turnover[i]),
                    }
                )
        return pd.DataFrame(rows)

    # --------------------------------------------- announcements (compat)
    def announcements(self, codes: Iterable[str], start: str, endd: str) -> pd.DataFrame:
        """Compatibility shim with project 1 - emits one neutral announcement
        per code/month so the data layer can be tested in either project."""
        cal = pd.bdate_range(start=start, end=endd)
        codes = list(codes)
        rows = []
        for code in codes:
            for d in cal[::20]:
                rows.append({
                    "ann_id": f"sample-{code}-{d.date()}",
                    "ts_code": code,
                    "ann_date": d.date(),
                    "title": "常规公告",
                    "url": "",
                    "content": "公司发布常规经营公告。",
                    "source": "sample",
                })
        return pd.DataFrame(rows)

    # ----------------------------------------------- research reports
    def research_reports(self, codes: Iterable[str], start: str, endd: str) -> pd.DataFrame:
        """Generate ~5 reports per stock per quarter.

        Rating mix is correlated with the hidden alpha so that the LLM text
        factor (rating + sentiment) carries some predictive power.
        """
        rng = np.random.default_rng(self._seed + 3)
        cal = pd.bdate_range(start=start, end=endd)
        if len(cal) == 0:
            return pd.DataFrame()
        codes = list(codes)
        # Report dates: roughly weekly per stock with jitter.
        report_dates = cal[::5]

        rows = []
        for idx, code in enumerate(codes):
            alpha_bucket = idx % 5 - 2  # -2..+2
            # Skew rating distribution by alpha bucket.
            if alpha_bucket >= 1:
                rating_pool = _RATING_POSITIVE * 4 + _RATING_NEUTRAL + _RATING_NEGATIVE
            elif alpha_bucket <= -1:
                rating_pool = _RATING_NEGATIVE * 4 + _RATING_NEUTRAL + _RATING_POSITIVE
            else:
                rating_pool = _RATING_NEUTRAL * 3 + _RATING_POSITIVE + _RATING_NEGATIVE

            for d in report_dates:
                if rng.random() > 0.6:
                    continue
                rating = str(rng.choice(rating_pool))
                broker = str(rng.choice(_BROKERS))
                target_upside = (alpha_bucket * 0.04) + rng.normal(0, 0.05)
                tp = 50 * (1 + target_upside)
                summary = _gen_summary(rating, target_upside)
                rows.append({
                    "report_id": f"sample-{code}-{d.date()}-{broker}",
                    "ts_code": code,
                    "report_date": d.date(),
                    "broker": broker,
                    "title": f"{code} 深度研究：{rating}评级",
                    "summary": summary,
                    "rating": rating,
                    "target_price": float(tp),
                    "source": "sample",
                })
        return pd.DataFrame(rows)


def _gen_summary(rating: str, upside: float) -> str:
    """Build a Chinese summary mirroring real broker-report language."""
    direction = "向好" if upside > 0.02 else ("下滑" if upside < -0.02 else "稳定")
    return (
        f"公司2024年盈利预期{direction}，"
        f"我们维持{rating}评级，"
        f"目标价对应未来12个月{upside*100:+.1f}%空间。"
        "管理层在最新业绩说明会上表达了对全年业绩完成的信心，"
        "下游需求出现边际改善迹象。"
    )
