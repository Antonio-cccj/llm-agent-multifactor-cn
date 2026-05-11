# 方法论 / Methodology

## 一、因子流水线

```mermaid
flowchart LR
    Raw[Raw Factor] --> Win[MAD Winsorize k=5]
    Win --> Z[Cross-section Z-Score]
    Z --> Neut["OLS Residual on log(mcap) + industry dummies"]
    Neut --> Orth["Gram-Schmidt for LLM factor only"]
    Orth --> Comb["Blend: IC-weighted / equal-weight / LightGBM"]
    Comb --> Panel[Composite Factor Panel]
```

## 二、IC 与 IC_IR

每个调仓日 d：

```
IC_d = SpearmanRank( factor_d , forward_1d_return_d )
```

样本期 IC 均值与 IC_IR 在回测报告里给出。一般 |IC| > 0.03、|IC_IR| > 0.5 视为可用。

## 三、组合构造

- **五分组多空**：横截面按因子值升序排序，长第 5 分位、空第 1 分位，每段等权。
- **Top-N 多空**：长前 N（默认 30），空后 N（默认 30），各自等权；适合大宇宙。

## 四、成本模型

与项目 1 相同：3 bp 佣金 + 10 bp 印花税 + 5 bp 滑点。
本项目的 Top-N / 五分组组合换手很高，成本影响显著。

## 五、研报情绪提取 Prompt

```
你是一名 A 股卖方研究综合分析师，任务是 extract_sentiment：
阅读一段研报摘要，提取 sentiment / earn_expect / target_pr / summary 四个字段，
并以 JSON 返回。
字段定义：
- sentiment: "positive" | "neutral" | "negative"
- score:     [-1, 1] 数值化情绪强度
- earn_expect: "upgrade" | "in_line" | "downgrade"
- summary: 80 字以内的中文总结。
```

任何符合上述 schema 的 LLM 都能直接接入；默认 mock 模式通过关键词
（“增长/提升/向好” → positive；“下滑/下降/低于预期” → negative）实现。
