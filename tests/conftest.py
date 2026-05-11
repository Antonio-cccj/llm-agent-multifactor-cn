"""Pytest fixtures."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _mock_llm_env(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("TUSHARE_TOKEN", "")
    from core import config

    config.reload_settings()
