"""End-to-end integration tests for run_poc.py and the 6-tab Streamlit workbench."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from run_poc import run_poc
from src.contracts.schema import validate_findings_file

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_run_poc_end_to_end_pipeline(tmp_path: Path) -> None:
    summary = run_poc(
        db_path=tmp_path / "causalpulse.duckdb",
        sample_findings_path=REPO_ROOT / "outputs/sample_findings.json",
        findings_m5_path=tmp_path / "findings_m5.json",
        roi_m5_path=tmp_path / "roi_comparison_m5.json",
        overlap_m5_path=tmp_path / "overlap_diagnostics_m5.json",
        brief_output_path=tmp_path / "executive_brief.md",
        rebuild_db=True,
        n_orders=1400,
        n_estimators=64,
        refutation_estimators=48,
        provider_override="offline",
    )

    assert summary["m5_findings_count"] == 4
    assert summary["brief_provider_used"] == "offline"

    validated = validate_findings_file(tmp_path / "findings_m5.json")
    assert len(validated) == 4

    brief_text = (tmp_path / "executive_brief.md").read_text(encoding="utf-8")
    assert "CausalPulse Executive Decision Brief" in brief_text
    assert "Candidate Hypothesis" in brief_text
    assert "FRED" in brief_text


def test_streamlit_workbench_renders_6_tabs_without_exception() -> None:
    app_path = REPO_ROOT / "app/main.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()

    assert len(at.exception) == 0, f"Streamlit raised exceptions: {at.exception}"
    assert len(at.tabs) == 6
