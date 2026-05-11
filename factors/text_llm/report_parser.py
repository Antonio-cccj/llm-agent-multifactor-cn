"""Extract structured signals from broker research reports via LLM.

We ask the model for three quantities:

- ``sentiment``   : "positive" / "neutral" / "negative" (label) + score in [-1, 1].
- ``earn_expect`` : implied earnings-expectation change ("upgrade" / "in_line" / "downgrade").
- ``target_pr``   : analyst target-price upside vs latest spot, if mentioned.

For mock / offline mode the rules in :class:`core.llm.MockLLM._extract_sentiment`
plus the broker rating column produce a reasonable approximation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from core.llm import LLMMessage, build_llm
from core.logger import get_logger

log = get_logger(__name__)


_RATING_TO_SCORE: dict[str, float] = {
    "强烈推荐": 0.9, "买入": 0.7, "增持": 0.4, "推荐": 0.5,
    "持有": 0.0, "中性": 0.0,
    "减持": -0.5, "卖出": -0.8,
}


@dataclass
class ParsedReport:
    sentiment: str   # positive | neutral | negative
    score: float     # in [-1, 1]
    earn_expect: float   # in [-1, 1]
    target_pr: float | None
    summary: str

    def as_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


class ReportParser:
    def __init__(self, llm: Any = None) -> None:
        self.llm = llm or build_llm()

    # ------------------------------------------------------------- public
    def parse(self, summary: str, rating: str = "", target_price: float | None = None) -> ParsedReport:
        """Send the report summary to the LLM and parse the JSON reply.

        We always also fold in the analyst rating column as a structured
        prior, which makes the output more stable when the LLM is uncertain.
        """
        prior_score = _RATING_TO_SCORE.get(rating.strip())

        sys = (
            "你是一名 A 股卖方研究综合分析师，任务是 extract_sentiment：\n"
            "阅读一段研报摘要，提取 sentiment / earn_expect / target_pr / summary 四个字段，"
            "并以 JSON 返回。\n"
            "字段定义：\n"
            '- sentiment: "positive" | "neutral" | "negative"\n'
            "- score:     [-1, 1] 数值化情绪强度\n"
            '- earn_expect: "upgrade" | "in_line" | "downgrade"  '
            "（盈利预期是否上调）\n"
            "- summary: 80 字以内的中文总结。\n"
            "若信息不足，给出 neutral / in_line / 0.0。"
        )
        usr = f"研报摘要：\n{summary}\n\n分析师评级：{rating or '未提供'}"
        try:
            raw = self.llm.extract_json([LLMMessage("system", sys), LLMMessage("user", usr)])
        except Exception as e:
            log.warning("LLM parse failure: {}", e)
            raw = {}

        # Map textual labels back to numeric in [-1, 1] for the factor builder.
        label = str(raw.get("sentiment", "neutral")).lower()
        score = float(raw.get("score", prior_score if prior_score is not None else 0.0))
        # Override with rating prior if it disagrees strongly.
        if prior_score is not None:
            score = 0.5 * score + 0.5 * prior_score

        ee_label = str(raw.get("earn_expect", "in_line")).lower()
        ee_score = {"upgrade": 1.0, "in_line": 0.0, "downgrade": -1.0}.get(ee_label, 0.0)

        upside = None
        if target_price is not None:
            # Cap to ±100% to suppress data errors.
            upside = max(-1.0, min(1.0, float(raw.get("target_upside", 0.0))))

        return ParsedReport(
            sentiment=label,
            score=float(max(-1.0, min(1.0, score))),
            earn_expect=ee_score,
            target_pr=upside,
            summary=str(raw.get("summary", summary[:80])),
        )

    def parse_dataframe(self, reports: pd.DataFrame) -> pd.DataFrame:
        """Apply :meth:`parse` row-wise.  Returns a frame with the new columns."""
        if reports.empty:
            return reports.copy()
        outs = []
        for _, row in reports.iterrows():
            parsed = self.parse(
                summary=str(row.get("summary", "")),
                rating=str(row.get("rating", "")),
                target_price=row.get("target_price"),
            )
            d = parsed.as_dict()
            d.update({k: row[k] for k in ("ts_code", "report_date", "broker") if k in row})
            outs.append(d)
        return pd.DataFrame(outs)
