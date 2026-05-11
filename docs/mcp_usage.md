# MCP 集成 / MCP integration

本项目通过 `agents/mcp_server.py` 暴露 3 个工具：

| 工具名 | 描述 |
|---|---|
| `run_pipeline`       | 一键跑完 DataAgent → FactorAgent → BacktestAgent → ReportAgent |
| `compute_factors`    | 仅运行因子 Agent，返回面板形状 |
| `run_backtest_only`  | 用最新落库的 composite factor 跑回测 |

## Claude Desktop 配置

```json
{
  "mcpServers": {
    "lam": {
      "command": "python",
      "args": ["-m", "agents.mcp_server"],
      "cwd": "/abs/path/to/llm-agent-multifactor-cn",
      "env": {
        "LLM_PROVIDER": "deepseek",
        "DEEPSEEK_API_KEY": "sk-..."
      }
    }
  }
}
```

## n8n 集成

直接 import `config/n8n/workflow.json` 即可，cron 默认 `30 18 * * 1-5`。

## 调用示例

> 帮我用样本数据跑一遍完整流水线，并把研报路径返回给我。

Claude 会自动调用 `run_pipeline(use_samples=True)` 并把 `report_path` 返回。
