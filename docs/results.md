# 示例运行结果 / Sample run results

> 业绩为内置合成数据 + 默认参数下的运行结果，仅用于演示流水线，
> 不代表真实回测业绩，不构成投资建议。

## 一、运行命令

```bash
python scripts/run_full_pipeline.py --use-samples
```

## 二、产出指标（示例）

`reports/output/pipeline_summary.json` 部分内容：

```json
{
  "data": {
    "stocks": 30,
    "ohlcv": 31290,
    "reports": 3722,
    "chroma_upserts": 3722
  },
  "backtest": {
    "quintile": {
      "cagr": 0.157,
      "annual_vol": 0.217,
      "sharpe": 0.78,
      "max_drawdown": -0.37,
      "ic_mean": 0.065,
      "ic_ir": 6.38
    },
    "top_n": {
      "cagr": -0.15,
      "annual_vol": 0.20,
      "sharpe": -0.72,
      "max_drawdown": -0.56
    },
    "ic_mean": 0.065,
    "ic_ir": 6.38
  }
}
```

**注意**：30 只样本宇宙下 Top-N=30 等价于 long+short 整个宇宙，仓位互相抵消，
所以 Top-N 业绩看上去不正常；五分组多空更具参考意义。
实盘宇宙在 ~3000 只 A 股上时，请在 `.env` 把 `TOP_N_LONG/TOP_N_SHORT` 调到 30–100。

## 三、研报样例

`reports/output/report_YYYYMMDD.md` 会按 Jinja2 模板渲染：

```markdown
# 多因子选股研报 - YYYY-MM-DD

## 一、组合业绩快照
| 指标 | 五分组多空 | Top-N 多空 |
| ...
## 二、研究结论
{narrative from LLM}
## 三、附录
...
```
