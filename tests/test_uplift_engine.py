"""Tests for Track 5 CausalForestDML uplift engine, DuckDB data contract, and ROI comparison."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from src.causal_ml.uplift_engine import (
    UpliftConfig,
    assert_leakage_free_features,
    run_uplift_engine,
)
from src.contracts.schema import validate_findings_file
from src.data.duckdb_mart_seed import SEGMENTS, ensure_duckdb_marts

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_uplift_engine_never_reads_csv() -> None:
    """Upstream Data Contract: analytical modules must never read raw CSVs directly."""
    engine_path = REPO_ROOT / "src/causal_ml/uplift_engine.py"
    source = engine_path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    # Check no `csv` module import or `read_csv` attribute call
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "csv"
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "csv"
        elif isinstance(node, ast.Attribute):
            assert node.attr != "read_csv"

    assert ".csv" not in source.lower()
    assert "mart_order_causal" in source


def test_leakage_guardrail_blocks_post_treatment_features() -> None:
    with pytest.raises(ValueError, match="Leakage guardrail violated"):
        assert_leakage_free_features(
            ["basket_value_usd", "post_actual_delivery_delay_days"],
            ["precip_mm"],
        )

    with pytest.raises(ValueError, match="Leakage guardrail violated"):
        assert_leakage_free_features(
            ["basket_value_usd"],
            ["precip_mm", "post_csat_score"],
        )


def test_uplift_engine_end_to_end_on_duckdb_mart(tmp_path: Path) -> None:
    db_path = tmp_path / "causalpulse_test.duckdb"
    ensure_duckdb_marts(db_path=db_path, n_orders=1400, seed=42, rebuild=True)

    findings_path = tmp_path / "findings_m5.json"
    roi_path = tmp_path / "roi_comparison_m5.json"
    overlap_path = tmp_path / "overlap_diagnostics_m5.json"

    cfg = UpliftConfig(
        db_path=db_path,
        findings_output_path=findings_path,
        roi_output_path=roi_path,
        overlap_output_path=overlap_path,
        n_estimators=64,
        refutation_estimators=48,
        min_samples_leaf=20,
        cv=2,
        seed=42,
    )
    result = run_uplift_engine(cfg)

    # 1. Validated 11-key JSON contract
    validated = validate_findings_file(findings_path)
    assert len(validated) == len(SEGMENTS)
    assert {r["segment"] for r in validated} == set(SEGMENTS)
    assert all(r["module"] == "M5" for r in validated)

    # 2. Heterogeneous CATE recovery: VIP_HighValue > Price_Sensitive
    by_seg = {r["segment"]: r for r in validated}
    assert by_seg["VIP_HighValue"]["causal_estimate"] > by_seg["Price_Sensitive"]["causal_estimate"]
    assert by_seg["VIP_HighValue"]["causal_estimate"] > 0.05

    # 3. Treatment overlap verified
    overlap = result["overlap_diagnostics"]
    assert overlap["overall_overlap_share_05_95"] >= 0.85
    assert overlap["all_segments_overlap_passed"] is True

    # 4. Uplift-targeted policy outperforms blanket targeting on net ROI
    policies = {row["policy"]: row for row in result["roi_comparison"]["policy_comparison"]}
    assert policies["CausalForestDML_PositiveROI"]["net_roi_usd"] > policies["Blanket_All_Orders"]["net_roi_usd"]
    assert roi_path.exists()
    assert overlap_path.exists()
