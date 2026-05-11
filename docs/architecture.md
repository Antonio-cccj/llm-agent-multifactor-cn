# 架构总览 / Architecture Overview

## 一、整体数据流 / Pipeline

```mermaid
flowchart LR
    A[Tushare / akshare / samples] --> B[DataAgent]
    B --> DB[(SQLite / PG)]
    B --> Chroma[(ChromaDB)]
    DB --> F[FactorAgent]
    Chroma --> F
    F --> Panel[Factor Panel (date x code)]
    Panel --> BT[BacktestAgent]
    BT --> R[ReportAgent]
    R --> MD[Markdown + Equity CSV]
```

## 二、模块边界

- `core/`         — 通用基建（不依赖 `factors/` / `agents/` / `backtest/`）。
- `factors/`     — 纯计算，不读 DB；输入 OHLCV DataFrame，输出宽表。
- `backtest/`    — 输入因子面板 + 价格，输出业绩指标。
- `agents/`      — 在以上三层上做 *编排*，与 LLM / RAG / DB 交互。
- `scheduler/`   — 仅触发 Orchestrator。

## 三、为什么 4 个 Agent ？

| Agent | 单一职责 | 失败时影响 |
|---|---|---|
| DataAgent | 数据 ingest + 向量化 | 后续 Agent 全失败 |
| FactorAgent | 因子计算 + 落库 | 回测 / 研报失败 |
| BacktestAgent | 业绩评估 | 研报只能写空模板 |
| ReportAgent | 输出 + 叙事 | 报表缺失，业绩仍有 |

拆得粒度刚好够：每个 Agent 都可独立单测，调度也方便（任意一段失败只重跑这一段）。

## 四、为什么 LLM 文本因子要正交化？

LLM 抽出的研报情绪和分析师评级里，有相当一部分信息已经被价量因子
（动量、波动率、换手）反映过了。Gram-Schmidt 把这部分扣掉后，
**保留的就是“分析师独有视角”**——这才是值得在多因子模型里增配的部分。
