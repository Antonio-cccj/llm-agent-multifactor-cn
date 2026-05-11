<!--
README - Chinese (default).  Mirrored English version: README.en.md.
-->

# llm-agent-multifactor-cn

[![CI](https://github.com/Antonio-cccj/llm-agent-multifactor-cn/actions/workflows/ci.yml/badge.svg)](https://github.com/Antonio-cccj/llm-agent-multifactor-cn/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Last commit](https://img.shields.io/github/last-commit/Antonio-cccj/llm-agent-multifactor-cn)](https://github.com/Antonio-cccj/llm-agent-multifactor-cn/commits/main)

> 中文 | [English](README.en.md)

> **基于 LLM Agent + MCP 协议的 A 股多因子选股系统**：22 个量价因子 + 1 个 LLM 文本因子，由 4 个 Agent 协同完成数据 → 因子 → 回测 → 研报的全流程，调度可用 APScheduler 或 n8n。

---

## 一、项目背景

传统多因子选股流水线由数据 ETL、因子计算、IC 评估、回测、研报多个模块构成，往往各自为政、跑一次要手动 5 步。本项目把它们打包成 4 个 **可独立运行** 的 Agent，并通过 MCP 协议暴露：

- 在 IDE（Claude Desktop / Cursor）里可以一句 “跑一遍组合” 就触发整条流水线
- 在 n8n / Airflow 中也能挂成日度定时任务
- 既支持 22 个经典量价因子，也支持把 LLM 抽取的研报情绪作为一个 *独立的、与量价正交的* 因子合成

## 二、整体架构

```mermaid
flowchart TB
    subgraph dataLayer [Data Layer]
        TS[Tushare Pro] --> Ingest
        AK[akshare] --> Ingest
        CSV[Sample Generator] --> Ingest
        Ingest --> DB[(SQLite / PG)]
    end
    subgraph llmLayer [LLM Adapter Factory]
        Factory --> Anth[Anthropic]
        Factory --> OAI["OpenAI Compat (DeepSeek / Qwen)"]
        Factory --> GLM[Zhipu GLM]
        Factory --> Oll[Ollama]
        Factory --> MK[Mock]
    end
    subgraph ragLayer [RAG]
        Reports --> Embed[BGE-large-zh]
        Embed --> Chroma[(ChromaDB)]
    end
    subgraph agents [Multi-Agent]
        D[DataAgent] --> F[FactorAgent]
        F --> B[BacktestAgent]
        B --> R[ReportAgent]
        O[Orchestrator] --> D
        O --> F
        O --> B
        O --> R
    end
    DB --> agents
    Chroma --> agents
    Factory --> agents
    R --> Out[Markdown Report + Equity Charts]
    Sched[APScheduler / n8n] --> O
```

## 三、4-Agent 协同

```mermaid
sequenceDiagram
    participant U as User
    participant O as Orchestrator
    participant D as DataAgent
    participant F as FactorAgent
    participant B as BacktestAgent
    participant R as ReportAgent
    participant L as LLM
    participant V as ChromaDB
    U->>O: trigger (CLI / MCP / n8n)
    O->>D: fetch OHLCV + research reports
    D->>V: upsert embeddings
    D-->>O: ready
    O->>F: compute 22 PV + 1 LLM factors
    F->>L: extract report sentiment
    F->>F: preprocess + neutralize + orthogonalize + combine
    F-->>O: composite factor panel
    O->>B: run quintile + top-N backtest
    B-->>O: IC / Sharpe / PnL
    O->>R: write Markdown research note
    R->>L: generate narrative
    R-->>O: report.md + equity.csv
    O-->>U: done
```

## 四、核心模块

| 类别 | 模块 | 描述 |
|---|---|---|
| 量价因子 | `factors/price_volume/` | 22 个：动量/反转/波动/换手/趋势/微结构 |
| 文本因子 | `factors/text_llm/report_parser.py` | LLM 抽取研报情绪 + 盈利预期 |
| 文本因子 | `factors/text_llm/sentiment_factor.py` | 按 EW 半衰期合成日频文本因子 |
| 因子流水线 | `factors/pipeline/preprocess.py` | MAD 缩尾 + 截面 Z-Score |
| 因子流水线 | `factors/pipeline/neutralize.py` | log 市值 + 行业 OLS 中性化 |
| 因子流水线 | `factors/pipeline/orthogonalize.py` | 文本因子对量价 Gram-Schmidt 正交化 |
| 因子流水线 | `factors/pipeline/combine.py` | IC 加权 / 等权 / LightGBM 合成 |
| 数据 Agent | `agents/data_agent.py` | OHLCV + 研报 ingest，研报上 Chroma |
| 因子 Agent | `agents/factor_agent.py` | 全因子流水线，落库 factor_panel |
| 回测 Agent | `agents/backtest_agent.py` | 五分组多空 + Top-N 多空，含成本 |
| 研报 Agent | `agents/report_agent.py` | Jinja2 模板 + LLM 叙事 |
| Orchestrator | `agents/orchestrator.py` | 串联 4 个 Agent |
| MCP Server | `agents/mcp_server.py` | 对接 Claude Desktop / Cursor |
| 调度 | `scheduler/apscheduler_runner.py` + `config/n8n/workflow.json` | 默认 18:30 SH 跑 |

## 五、22 个量价因子

按类别（详见 [`docs/factor_library.md`](docs/factor_library.md)）：

- **动量 (5)**：`mom_5d`, `mom_20d`, `mom_60d`, `mom_120d`, `mom_252d`
- **反转 (3)**：`rev_1d`, `rev_5d`, `overnight_ret`
- **波动率 (3)**：`vol_20d`, `vol_60d`, `parkinson_vol_20d`
- **流动性 (4)**：`turnover_20d`, `amihud_illiq_20d`, `volvol_20d`, `money_flow_20d`
- **趋势 (4)**：`macd_diff`, `rsi_14`, `bb_pct_20d`, `maxdd_60d`
- **微结构 (3)**：`intraday_range_20d`, `gap`, `kurt_20d`

## 六、快速开始

```bash
git clone https://github.com/Antonio-cccj/llm-agent-multifactor-cn.git
cd llm-agent-multifactor-cn

python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"

cp .env.example .env

# 一行跑完整条流水线（mock LLM + 合成数据）
python scripts/run_full_pipeline.py --use-samples

# 或者拆开看
python scripts/init_db.py --use-samples
python -c "from agents import Orchestrator; print(Orchestrator(use_samples=True).run().backtest_summary)"

# 调度（默认每日 18:30 SH 跑）
python -m scheduler.apscheduler_runner
```

完成后产物在 `reports/output/`：

- `report_YYYYMMDD.md` —— 研报 Markdown
- `equity_quintile.csv` / `equity_topn.csv` —— 净值
- `ic_timeseries.csv` —— IC 时序
- `pipeline_summary.json` —— 业绩 + 数据 stats

## 七、API 申请指引

| 服务 | 是否必填 | 申请地址 |
|---|---|---|
| Tushare Pro | 否 | <https://tushare.pro> |
| Anthropic Claude | 否（5 选 1） | <https://console.anthropic.com> |
| DeepSeek | 否 | <https://platform.deepseek.com> |
| Zhipu GLM | 否 | <https://open.bigmodel.cn> |
| Ollama | 否 | <https://ollama.com> |

## 八、目录结构

```
llm-agent-multifactor-cn/
├── core/                # 共享底座：config / logger / data / llm / rag
├── factors/             # 22 量价 + 1 文本 + pipeline
├── backtest/            # 五分组 + Top-N 引擎，成本，指标
├── agents/              # Data / Factor / Backtest / Report / Orchestrator / MCP
├── scheduler/           # APScheduler 入口
├── config/n8n/          # n8n 工作流 JSON
├── scripts/             # CLI
├── tests/               # pytest
├── notebooks/           # 4 个 Notebook
├── docs/                # methodology / factor_library / mcp_usage / results
├── pyproject.toml
└── .env.example
```

## 九、Roadmap

- [x] Phase 0–6：脚手架、底座、因子库、Multi-Agent、测试、CI
- [x] Phase 7：双语 README + Notebooks + docs
- [ ] 真实 Tushare 财务报表 + 巨潮研报爬虫
- [ ] LightGBM 因子合成默认开启
- [ ] Web UI：Streamlit 实时可视化

## 十、引用

```bibtex
@software{chu2026lam,
  author    = {Chu, Jun},
  title     = {llm-agent-multifactor-cn: A multi-agent LLM-powered multi-factor stock selection system for A-share},
  year      = {2026},
  url       = {https://github.com/Antonio-cccj/llm-agent-multifactor-cn}
}
```

## 十一、License

[MIT License](LICENSE) © 2026 [Antonio-cccj](https://github.com/Antonio-cccj) (Jun Chu)
