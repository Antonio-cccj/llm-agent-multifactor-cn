"""Report agent.

Renders a Markdown research note summarising the backtest result.  When an
LLM is configured we ask it to write a short narrative; otherwise we fall
back to a templated paragraph.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from jinja2 import Template

from backtest.engine import BacktestResult
from core.llm import LLMMessage, build_llm
from core.logger import get_logger

log = get_logger(__name__)


_REPORT_TEMPLATE = Template(
    """# 多因子选股研报 - {{ as_of }}

## 一、组合业绩快照

| 指标 | 五分组多空 | Top-N 多空 |
|------|---------:|---------:|
| 年化收益 (CAGR)        | {{ '%.2f%%' | format(m_q.cagr * 100) }} | {{ '%.2f%%' | format(m_t.cagr * 100) }} |
| 年化波动率             | {{ '%.2f%%' | format(m_q.annual_vol * 100) }} | {{ '%.2f%%' | format(m_t.annual_vol * 100) }} |
| 夏普比率               | {{ '%.2f' | format(m_q.sharpe) }} | {{ '%.2f' | format(m_t.sharpe) }} |
| 索提诺比率             | {{ '%.2f' | format(m_q.sortino) }} | {{ '%.2f' | format(m_t.sortino) }} |
| 卡玛比率               | {{ '%.2f' | format(m_q.calmar) }} | {{ '%.2f' | format(m_t.calmar) }} |
| 最大回撤               | {{ '%.2f%%' | format(m_q.max_drawdown * 100) }} | {{ '%.2f%%' | format(m_t.max_drawdown * 100) }} |
| 年化换手               | {{ '%.0fx' | format(m_q.turnover) }} | {{ '%.0fx' | format(m_t.turnover) }} |
| 因子 IC 均值           | {{ '%.4f' | format(m_q.ic_mean) }} | - |
| 因子 IC_IR             | {{ '%.2f' | format(m_q.ic_ir) }} | - |

## 二、研究结论

{{ narrative }}

## 三、附录

- 回测窗口：{{ start }} → {{ end }}
- 调仓频率：{{ freq }}
- 因子库：22 个量价因子 + 1 个 LLM 文本因子 + 1 个估值因子
- 中性化：log 流通市值 + 行业 OLS
- 正交化：文本因子对量价因子 Gram-Schmidt

> 业绩为示例运行结果，受参数选择和数据窗口影响，**不构成投资建议**。
"""
)


@dataclass
class ReportAgent:
    output_dir: Path = field(default_factory=lambda: Path("reports/output"))

    def run(self, result: BacktestResult, start: str = "", end: str = "", freq: str = "W-FRI") -> Path:
        log.info("ReportAgent: start")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        # Persist CSV artefacts up-front so the narrative can reference them.
        result.equity_q.to_csv(self.output_dir / "equity_quintile.csv", header=["equity"])
        result.equity_topn.to_csv(self.output_dir / "equity_topn.csv", header=["equity"])
        result.ic.to_csv(self.output_dir / "ic_timeseries.csv", header=["ic"])

        narrative = self._build_narrative(result, start, end)
        md = _REPORT_TEMPLATE.render(
            as_of=datetime.utcnow().strftime("%Y-%m-%d"),
            m_q=result.metrics_q.to_dict(),
            m_t=result.metrics_topn.to_dict(),
            start=start or "-",
            end=end or "-",
            freq=freq,
            narrative=narrative,
        )
        path = self.output_dir / f"report_{datetime.utcnow().strftime('%Y%m%d')}.md"
        path.write_text(md, encoding="utf-8")
        log.info("ReportAgent: done | wrote {}", path)
        return path

    def _build_narrative(self, result: BacktestResult, start: str, end: str) -> str:
        """Use the LLM (if configured) to produce a short narrative."""
        m = result.metrics_q
        prompt = (
            f"以下是一份 A 股多因子组合的回测结果：\n"
            f"- 年化收益 {m.cagr*100:.2f}%, 夏普 {m.sharpe:.2f}, 最大回撤 {m.max_drawdown*100:.2f}%\n"
            f"- 因子 IC 均值 {m.ic_mean:.4f}, IC_IR {m.ic_ir:.2f}\n"
            f"回测窗口 {start} 至 {end}.\n"
            "请用 120 字左右的中文给出研究结论，包含：因子有效性、风格暴露、潜在改进方向。"
        )
        try:
            llm = build_llm()
            reply = llm.chat([LLMMessage("system", "你是一位 A 股量化研究员。"), LLMMessage("user", prompt)])
            if reply.strip():
                return reply.strip()
        except Exception as e:
            log.warning("LLM narrative failed: {}", e)
        # Fallback narrative.
        return (
            f"基于 22 个量价因子叠加 LLM 文本因子的多因子组合在样本期取得了"
            f"年化 {m.cagr*100:.2f}% 的收益、夏普 {m.sharpe:.2f}、"
            f"最大回撤 {m.max_drawdown*100:.2f}%，"
            f"因子 IC 均值 {m.ic_mean:.4f}（IR={m.ic_ir:.2f}）。"
            f"后续可在因子加权方案、动态权重和样本外稳健性方面继续优化。"
        )
