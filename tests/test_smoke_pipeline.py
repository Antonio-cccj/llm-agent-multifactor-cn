"""End-to-end smoke test for the multi-factor pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest


@pytest.mark.slow
def test_orchestrator_runs_with_samples(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'lam.sqlite'}")
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "chroma"))
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    from core import config
    config.reload_settings()

    from scripts.run_full_pipeline import main as run_main
    rc = run_main(["--use-samples", "--no-plot", "--out-dir", str(tmp_path / "out")])
    assert rc == 0
    summary = json.loads((tmp_path / "out" / "pipeline_summary.json").read_text(encoding="utf-8"))
    assert "backtest" in summary
    assert "report" in summary
