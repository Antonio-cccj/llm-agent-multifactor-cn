from __future__ import annotations

import json
from pathlib import Path


NOTEBOOK_DIR = Path(__file__).resolve().parents[1] / "notebooks"
FORBIDDEN_ACTIVE_TEXT = (
    "SP100Stocks",
    "SP100Env",
    "data/SP100",
    "S&P100",
    "S&P 100",
)


def load_notebooks():
    paths = sorted(NOTEBOOK_DIR.glob("*.ipynb"))
    return [(path, json.loads(path.read_text(encoding="utf-8"))) for path in paths]


def test_notebook_set_is_renamed_for_sp500():
    notebooks = load_notebooks()
    assert len(notebooks) == 9
    names = [path.name.lower() for path, _ in notebooks]
    assert not any("sp100" in name for name in names)
    assert "7-sp500_weights_optimization_via_drl.ipynb" in names


def test_notebooks_have_no_stale_active_sp100_references_or_outputs():
    for path, notebook in load_notebooks():
        for cell in notebook["cells"]:
            source = "".join(cell.get("source", []))
            for forbidden in FORBIDDEN_ACTIVE_TEXT:
                assert forbidden not in source, f"{forbidden!r} remains in {path.name}"
            if cell.get("cell_type") == "code":
                assert cell.get("outputs", []) == [], f"stale output in {path.name}"
                assert cell.get("execution_count") is None


def test_data_and_graph_notebooks_use_reusable_sp500_modules():
    notebooks = dict(load_notebooks())
    collection_source = "".join(
        "".join(cell.get("source", []))
        for cell in notebooks[NOTEBOOK_DIR / "1-data_collection_and_preprocessing.ipynb"]["cells"]
    )
    graph_source = "".join(
        "".join(cell.get("source", []))
        for cell in notebooks[NOTEBOOK_DIR / "2-graph_creation.ipynb"]["cells"]
    )
    assert "build_sp500_artifacts" in collection_source
    assert "build_sparse_adjacency" in graph_source
