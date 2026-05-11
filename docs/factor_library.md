# 因子库 / Factor library

22 个量价因子（`factors/price_volume/`）+ 1 个 LLM 文本因子（`factors/text_llm/`）
+ 1 个估值因子（`factors/fundamental/value.py`）。

## 一、动量类 (5)

| name | window | direction | 说明 |
|---|---|---|---|
| `mom_5d`   | 5d   | +1 | 过去 5 日总收益 |
| `mom_20d`  | 20d  | +1 | 过去 20 日总收益 |
| `mom_60d`  | 60d  | +1 | 过去 60 日总收益 |
| `mom_120d` | 120d | +1 | 过去 120 日总收益 |
| `mom_252d` | 252d | +1 | 过去 252 日总收益（约 1 年） |

## 二、反转类 (3)

| name | direction | 说明 |
|---|---|---|
| `rev_1d` | -1 | 短期反转：负的日内收益 |
| `rev_5d` | -1 | 周度反转 |
| `overnight_ret` | +1 | 隔夜收益：`open / prev_close - 1` |

## 三、波动率类 (3)

| name | direction | 说明 |
|---|---|---|
| `vol_20d`   | -1 | 20 日日收益标准差（低波异象） |
| `vol_60d`   | -1 | 60 日日收益标准差 |
| `parkinson_vol_20d` | -1 | Parkinson 高低价估计量 |

## 四、流动性 / 换手类 (4)

| name | direction | 说明 |
|---|---|---|
| `turnover_20d` | -1 | 20 日均换手 |
| `amihud_illiq_20d` | -1 | Amihud 非流动性 `|ret| / amount` |
| `volvol_20d` | -1 | 20 日成交量标准差 |
| `money_flow_20d` | +1 | 简化版 Chaikin 资金流 |

## 五、趋势 / 区间类 (4)

| name | direction | 说明 |
|---|---|---|
| `macd_diff` | +1 | MACD 柱 |
| `rsi_14`    | -1 | RSI - 50 |
| `bb_pct_20d` | -1 | 布林通道 %B |
| `maxdd_60d` | +1 | 60 日最大回撤 |

## 六、微结构 / 形态类 (3)

| name | direction | 说明 |
|---|---|---|
| `intraday_range_20d` | -1 | 20 日均日内振幅 |
| `gap` | -1 | 隔夜跳空 |
| `kurt_20d` | -1 | 20 日日收益峰度（尾部风险） |

## 七、LLM 文本因子 (1)

由 `factors/text_llm/report_parser.py` 提取每篇研报的情绪 / 盈利预期 / 目标价上行空间，
再由 `factors/text_llm/sentiment_factor.py` 按 EW 半衰期（默认 5 个交易日）合成日频
因子；最后经 `factors/pipeline/orthogonalize.py` 对上述 22 因子 Gram-Schmidt 正交化。

## 八、估值因子 (1)

| name | direction | 说明 |
|---|---|---|
| `ep_ratio` | +1 | 1 / PE_TTM（盈利收益率） |
