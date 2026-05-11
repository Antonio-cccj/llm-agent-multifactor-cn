"""Centralised configuration for llm-agent-multifactor-cn.

Mirrors the shared config module from event-driven-pairs-trading-cn but adds
factor-pipeline / scheduler specific knobs and changes the default database
and Chroma collection names so the two repos can coexist on the same machine.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProviderName = Literal["anthropic", "openai", "deepseek", "zhipu", "ollama", "mock"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Data
    tushare_token: str = Field(default="")
    data_cache_dir: Path = Field(default=Path("./data/cache"))
    database_url: str = Field(default="sqlite:///./data/lam.sqlite")

    # LLM
    llm_provider: LLMProviderName = Field(default="mock")
    llm_model: str = Field(default="")
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=2048, gt=0)

    anthropic_api_key: str = Field(default="")
    anthropic_model: str = Field(default="claude-sonnet-4-5")

    openai_api_key: str = Field(default="")
    openai_base_url: str = Field(default="https://api.openai.com/v1")
    openai_model: str = Field(default="gpt-4o-mini")

    deepseek_api_key: str = Field(default="")
    deepseek_base_url: str = Field(default="https://api.deepseek.com/v1")
    deepseek_model: str = Field(default="deepseek-chat")

    zhipu_api_key: str = Field(default="")
    zhipu_model: str = Field(default="glm-4-flash")

    ollama_base_url: str = Field(default="http://127.0.0.1:11434")
    ollama_model: str = Field(default="qwen2.5:7b")

    # RAG
    embedding_model: str = Field(default="BAAI/bge-large-zh-v1.5")
    chroma_persist_dir: Path = Field(default=Path("./chroma_db"))
    chroma_collection: str = Field(default="research_reports")

    # Factors / Backtest
    factor_rebalance_freq: str = Field(default="W-FRI", description="pandas frequency alias")
    quantile_groups: int = Field(default=5, ge=2, le=10)
    top_n_long: int = Field(default=30, gt=0)
    top_n_short: int = Field(default=30, gt=0)
    backtest_commission_bps: float = Field(default=3.0)
    backtest_stamp_duty_bps: float = Field(default=10.0)
    backtest_slippage_bps: float = Field(default=5.0)
    backtest_start: str = Field(default="2021-01-01")
    backtest_end: str = Field(default="2024-12-31")

    # Scheduler
    scheduler_timezone: str = Field(default="Asia/Shanghai")
    scheduler_cron_hour: int = Field(default=18, ge=0, le=23)
    scheduler_cron_minute: int = Field(default=30, ge=0, le=59)

    # Logging
    log_level: str = Field(default="INFO")
    log_dir: Path = Field(default=Path("./logs"))

    def is_mock_llm(self) -> bool:
        return self.llm_provider == "mock"

    def ensure_dirs(self) -> None:
        for p in (self.data_cache_dir, self.log_dir, self.chroma_persist_dir):
            Path(p).mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reload_settings() -> Settings:
    get_settings.cache_clear()
    return get_settings()


settings = get_settings()
