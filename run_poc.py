"""Unified Track 5 & Track 6 PoC runner for CausalPulse.

Executes the end-to-end pipeline:
  1. Ensures DuckDB SQL mart views exist (`data/causalpulse.duckdb`).
  2. Validates `outputs/sample_findings.json` against the 11-key JSON contract.
  3. Runs Track 5 `CausalForestDML` uplift engine against `mart_order_causal`,
     emitting validated `outputs/findings_m5.json`, `outputs/roi_comparison_m5.json`,
     and `outputs/overlap_diagnostics_m5.json`.
  4. Queries monthly FRED macro executive context from DuckDB `mart_monthly_macro`
     and runs Track 6 Grounded AI Copilot (`src/copilot/brief_generator.py`) to
     produce `outputs/executive_brief.md`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import duckdb

from src.causal_ml.uplift_engine import UpliftConfig, run_uplift_engine
from src.contracts.schema import validate_findings_file
from src.copilot.brief_generator import CopilotConfig, generate_executive_brief
from src.data.duckdb_mart_seed import DEFAULT_DB_PATH, ensure_duckdb_marts


def load_macro_context(db_path: Path) -> list[dict[str, Any]]:
    """Read monthly FRED macro executive context from DuckDB view `mart_monthly_macro`."""
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        df = con.execute("SELECT * FROM mart_monthly_macro ORDER BY month_date").fetchdf()
    finally:
        con.close()

    records: list[dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        row["month_date"] = str(row["month_date"])[:10]
        records.append(row)
    return records


def run_poc(
    *,
    db_path: Path = DEFAULT_DB_PATH,
    sample_findings_path: Path = Path("outputs/sample_findings.json"),
    findings_m5_path: Path = Path("outputs/findings_m5.json"),
    roi_m5_path: Path = Path("outputs/roi_comparison_m5.json"),
    overlap_m5_path: Path = Path("outputs/overlap_diagnostics_m5.json"),
    brief_output_path: Path = Path("outputs/executive_brief.md"),
    rebuild_db: bool = False,
    n_orders: int = 6000,
    n_estimators: int = 160,
    refutation_estimators: int = 64,
    provider_override: str | None = None,
) -> dict[str, Any]:
    """Run the unified Track 5 & Track 6 PoC pipeline and return summary artifacts."""
    # 1. Upstream DuckDB SQL mart views
    resolved_db = ensure_duckdb_marts(db_path=db_path, n_orders=n_orders, rebuild=rebuild_db)

    # 2. Validate M1-M5 contract sample file (upstream M1-M4 stubs)
    sample_findings = validate_findings_file(sample_findings_path)
    upstream_m1_m4 = [rec for rec in sample_findings if rec["module"] != "M5"]

    # 3. Run Track 5 CausalForestDML uplift engine strictly against DuckDB view
    uplift_cfg = UpliftConfig(
        db_path=resolved_db,
        findings_output_path=findings_m5_path,
        roi_output_path=roi_m5_path,
        overlap_output_path=overlap_m5_path,
        n_estimators=n_estimators,
        refutation_estimators=refutation_estimators,
    )
    uplift_result = run_uplift_engine(uplift_cfg)
    validated_m5 = validate_findings_file(findings_m5_path)

    # 4. Run Track 6 Grounded AI Copilot over combined validated M1-M5 findings + FRED executive context
    combined_findings = upstream_m1_m4 + validated_m5
    macro_context = load_macro_context(resolved_db)

    copilot_cfg = CopilotConfig.from_env()
    if provider_override:
        copilot_cfg = CopilotConfig(
            provider=provider_override,
            gemini_api_key=copilot_cfg.gemini_api_key,
            gemini_model=copilot_cfg.gemini_model,
            openai_api_key=copilot_cfg.openai_api_key,
            openai_model=copilot_cfg.openai_model,
        )

    brief_result = generate_executive_brief(
        combined_findings,
        roi_comparison=uplift_result["roi_comparison"],
        macro_context=macro_context,
        config=copilot_cfg,
    )
    brief_output_path.parent.mkdir(parents=True, exist_ok=True)
    brief_output_path.write_text(brief_result.markdown_brief, encoding="utf-8")

    return {
        "db_path": str(resolved_db),
        "sample_findings_count": len(sample_findings),
        "m5_findings_count": len(validated_m5),
        "combined_findings_count": len(combined_findings),
        "roi_comparison": uplift_result["roi_comparison"],
        "overlap_diagnostics": uplift_result["overlap_diagnostics"],
        "brief_provider_used": brief_result.provider_used,
        "brief_output_path": str(brief_output_path),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run CausalPulse Track 5 & Track 6 PoC end-to-end.")
    parser.add_argument("--rebuild-db", action="store_true", help="Rebuild data/causalpulse.duckdb SQL marts.")
    parser.add_argument("--provider", choices=["offline", "gemini", "openai"], default=None, help="Override copilot provider.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    summary = run_poc(rebuild_db=args.rebuild_db, provider_override=args.provider)
    print("=" * 72)
    print("CausalPulse Track 5 & Track 6 PoC Completed Successfully")
    print("=" * 72)
    print(f"DuckDB SQL Marts      : {summary['db_path']}")
    print(f"Validated M1-M4 Stubs : {summary['sample_findings_count']} sample records checked")
    print(f"Validated M5 Findings : {summary['m5_findings_count']} segment CATE records -> outputs/findings_m5.json")
    print(f"Copilot Brief         : {summary['brief_output_path']} (provider={summary['brief_provider_used']})")
    print("\nROI Policy Comparison:")
    for row in summary["roi_comparison"]["policy_comparison"]:
        print(
            f"  - {row['policy']:28s} | targeted={row['targeted_orders']:4d} ({row['targeted_share_pct']:5.1f}%) "
            f"| net_roi=${row['net_roi_usd']:9,.2f} | roi={row['roi_pct']:6.1f}%"
        )
