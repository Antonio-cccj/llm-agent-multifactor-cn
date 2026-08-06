from pathlib import Path
import re


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_upstream_sp100_artifacts_are_replaced():
    assert not (PROJECT_ROOT / "data" / "SP100").exists()
    assert (PROJECT_ROOT / "data" / "SP500" / "raw" / ".gitkeep").exists()
    assert not (
        PROJECT_ROOT
        / "notebooks"
        / "models"
        / "saved_models"
        / "UpDownTrend_TGCN.pt"
    ).exists()


def test_readme_documents_reproducible_sp500_workflow_and_bias():
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "S&P 500" in readme
    assert "python scripts/build_sp500_data.py" in readme
    assert "survivorship bias" in readme.lower()
    assert "current constituents" in readme.lower()
    assert "S&P100" not in readme
    assert "S&P 100" not in readme


def test_public_introduction_is_english_and_encoding_is_clean():
    public_files = [PROJECT_ROOT / "README.md", PROJECT_ROOT / "LICENSE"]
    public_files.extend((PROJECT_ROOT / "notebooks").rglob("*.ipynb"))
    public_files.extend((PROJECT_ROOT / "notebooks").rglob("README.md"))

    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "## Introduction" in readme

    cjk_pattern = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
    mojibake_markers = ("\u9225", "\u9983", "\u8305", "\ufffd")
    for path in public_files:
        text = path.read_text(encoding="utf-8")
        assert cjk_pattern.search(text) is None, (
            f"Chinese text remains in {path.relative_to(PROJECT_ROOT)}"
        )
        assert not any(marker in text for marker in mojibake_markers), (
            f"Encoding corruption remains in {path.relative_to(PROJECT_ROOT)}"
        )


def test_release_archive_excludes_internal_planning_documents():
    attributes = (PROJECT_ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert "docs/superpowers/ export-ignore" in attributes


def test_active_source_and_config_have_no_sp100_references():
    forbidden = ("SP100Stocks", "SP100Env", "data/SP100", "S&P100", "S&P 100")
    paths = [PROJECT_ROOT / "README.md", PROJECT_ROOT / ".gitignore"]
    paths.extend((PROJECT_ROOT / "notebooks").rglob("*.py"))
    paths.extend((PROJECT_ROOT / "scripts").rglob("*.py"))
    for path in paths:
        text = path.read_text(encoding="utf-8")
        for phrase in forbidden:
            assert phrase not in text, f"{phrase!r} remains in {path.relative_to(PROJECT_ROOT)}"
