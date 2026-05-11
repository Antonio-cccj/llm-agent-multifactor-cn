<!--
README - English mirror.  The Chinese (default) version is README.md.
-->

# llm-agent-multifactor-cn

[![CI](https://github.com/Antonio-cccj/llm-agent-multifactor-cn/actions/workflows/ci.yml/badge.svg)](https://github.com/Antonio-cccj/llm-agent-multifactor-cn/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Last commit](https://img.shields.io/github/last-commit/Antonio-cccj/llm-agent-multifactor-cn)](https://github.com/Antonio-cccj/llm-agent-multifactor-cn/commits/main)

> [中文](README.md) | English

> **LLM-Agent + MCP multi-factor stock selection system for China A-share**: 22 price-volume factors + 1 LLM text factor, orchestrated by 4 cooperating agents (Data → Factor → Backtest → Report) and triggerable via APScheduler or n8n.

---

## 1. Why this project?

Most A-share multi-factor pipelines are loosely-coupled ETL + factor + IC + backtest + report scripts that someone has to run by hand.  This project bundles them into **four single-purpose agents** that all expose the same callable interface, then ties them together with:

- An MCP server so any LLM IDE (Claude Desktop, Cursor) can trigger the pipeline with one chat command.
- An APScheduler runner for single-machine daily cron, plus a ready-to-import n8n workflow JSON for production.
- A clean separation between **22 classical price-volume factors** and **1 LLM-driven text factor** (Gram-Schmidt orthogonalised so its predictive power is incremental).

Everything is runnable with **zero API credentials** thanks to the mock LLM and synthetic OHLCV generator.

## 2. Architecture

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

## 3. Four-agent collaboration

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

## 4. Module map

| Category | Path | Purpose |
|---|---|---|
| Price-volume factors | `factors/price_volume/` | 22 factors across momentum / reversal / vol / liquidity / trend / micro |
| Text factor | `factors/text_llm/report_parser.py` | LLM-extracted sentiment + earnings expectation |
| Text factor | `factors/text_llm/sentiment_factor.py` | EW half-life blend to daily factor |
| Pipeline | `factors/pipeline/preprocess.py` | MAD winsorise + cross-section Z-score |
| Pipeline | `factors/pipeline/neutralize.py` | Log market cap + industry OLS residual |
| Pipeline | `factors/pipeline/orthogonalize.py` | Gram-Schmidt vs price-volume bucket |
| Pipeline | `factors/pipeline/combine.py` | Equal-weight / IC-weight / LightGBM blend |
| Data agent | `agents/data_agent.py` | OHLCV + reports → DB → Chroma |
| Factor agent | `agents/factor_agent.py` | Full factor pipeline + factor_panel persistence |
| Backtest agent | `agents/backtest_agent.py` | Quintile L/S + Top-N L/S, costs included |
| Report agent | `agents/report_agent.py` | Jinja2 + LLM narrative |
| Orchestrator | `agents/orchestrator.py` | Chains the four agents |
| MCP server | `agents/mcp_server.py` | Claude Desktop / Cursor / n8n entry point |
| Scheduler | `scheduler/apscheduler_runner.py` + `config/n8n/workflow.json` | 18:30 SH daily |

## 5. Twenty-two price-volume factors

By category (see [`docs/factor_library.md`](docs/factor_library.md)):

- **Momentum (5)**: `mom_5d`, `mom_20d`, `mom_60d`, `mom_120d`, `mom_252d`
- **Reversal (3)**: `rev_1d`, `rev_5d`, `overnight_ret`
- **Volatility (3)**: `vol_20d`, `vol_60d`, `parkinson_vol_20d`
- **Liquidity (4)**: `turnover_20d`, `amihud_illiq_20d`, `volvol_20d`, `money_flow_20d`
- **Trend (4)**: `macd_diff`, `rsi_14`, `bb_pct_20d`, `maxdd_60d`
- **Microstructure (3)**: `intraday_range_20d`, `gap`, `kurt_20d`

## 6. QuickStart

```bash
git clone https://github.com/Antonio-cccj/llm-agent-multifactor-cn.git
cd llm-agent-multifactor-cn

python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"

cp .env.example .env

# One-shot full pipeline (mock LLM + synthetic data).
python scripts/run_full_pipeline.py --use-samples

# Or piece by piece.
python scripts/init_db.py --use-samples
python -c "from agents import Orchestrator; print(Orchestrator(use_samples=True).run().backtest_summary)"

# Daily cron (default 18:30 SH).
python -m scheduler.apscheduler_runner
```

Outputs land in `reports/output/`:

- `report_YYYYMMDD.md` — Markdown research note
- `equity_quintile.csv` / `equity_topn.csv` — NAV curves
- `ic_timeseries.csv` — daily IC
- `pipeline_summary.json` — metrics + ingest stats

## 7. API onboarding

| Service | Required? | URL |
|---|---|---|
| Tushare Pro | optional | <https://tushare.pro> |
| Anthropic Claude | optional (one of 5) | <https://console.anthropic.com> |
| DeepSeek | optional | <https://platform.deepseek.com> |
| Zhipu GLM | optional | <https://open.bigmodel.cn> |
| Ollama | optional | <https://ollama.com> |

## 8. Directory layout

```
llm-agent-multifactor-cn/
├── core/                # shared: config / logger / data / llm / rag
├── factors/             # 22 price-volume + 1 LLM text + pipeline
├── backtest/            # quintile + Top-N engine, costs, metrics
├── agents/              # Data / Factor / Backtest / Report / Orchestrator / MCP
├── scheduler/           # APScheduler runner
├── config/n8n/          # n8n workflow JSON
├── scripts/             # CLI entry points
├── tests/               # pytest
├── notebooks/           # 4 example notebooks
├── docs/                # methodology / factor_library / mcp_usage / results
├── pyproject.toml
└── .env.example
```

## 9. Roadmap

- [x] Phase 0–6: scaffolding, shared core, factor library, multi-agent, tests, CI
- [x] Phase 7: bilingual README + notebooks + docs
- [ ] Live Tushare financials + CNINFO report scraper
- [ ] LightGBM blend on by default
- [ ] Streamlit live dashboard

## 10. Citation

```bibtex
@software{chu2026lam,
  author    = {Chu, Jun},
  title     = {llm-agent-multifactor-cn: A multi-agent LLM-powered multi-factor stock selection system for A-share},
  year      = {2026},
  url       = {https://github.com/Antonio-cccj/llm-agent-multifactor-cn}
}
```

## 11. License

[MIT License](LICENSE) © 2026 [Antonio-cccj](https://github.com/Antonio-cccj) (Jun Chu)
