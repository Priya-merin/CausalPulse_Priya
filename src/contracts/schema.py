"""11-key JSON contract validator for CausalPulse analytical modules (M1-M5).

Schema specification (from docs/project_brief.md):
Each analytical finding record emitted by modules M1-M5 must contain the exact
11 top-level keys:
  1. module
  2. business_question
  3. method
  4. segment
  5. external_context_controlled
  6. naive_estimate
  7. causal_estimate
  8. ci_95
  9. statistical_guardrail (p_value, fdr_adjusted_q, bayesian_prob_positive)
 10. refutation_checks (placebo_treatment_passed, random_common_cause_passed,
                        covariate_balance_max_smd)
 11. business_takeaway
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

REQUIRED_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {
        "module",
        "business_question",
        "method",
        "segment",
        "external_context_controlled",
        "naive_estimate",
        "causal_estimate",
        "ci_95",
        "statistical_guardrail",
        "refutation_checks",
        "business_takeaway",
    }
)

STATISTICAL_GUARDRAIL_KEYS: frozenset[str] = frozenset(
    {
        "p_value",
        "fdr_adjusted_q",
        "bayesian_prob_positive",
    }
)

REFUTATION_CHECK_KEYS: frozenset[str] = frozenset(
    {
        "placebo_treatment_passed",
        "random_common_cause_passed",
        "covariate_balance_max_smd",
    }
)

VALID_MODULES: frozenset[str] = frozenset({"M1", "M2", "M3", "M4", "M5"})


class ContractValidationError(ValueError):
    """Raised when one or more findings violate the 11-key JSON contract."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        summary = "; ".join(errors)
        super().__init__(f"CausalPulse JSON contract validation failed: {summary}")


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _is_non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def collect_finding_errors(record: Any, prefix: str = "record") -> list[str]:
    """Validate a single finding record and return a list of error messages."""
    errors: list[str] = []
    if not isinstance(record, dict):
        return [f"{prefix}: expected JSON object (dict), got {type(record).__name__}"]

    actual_keys = set(record.keys())
    missing = sorted(REQUIRED_TOP_LEVEL_KEYS - actual_keys)
    extra = sorted(actual_keys - REQUIRED_TOP_LEVEL_KEYS)
    if missing:
        errors.append(f"{prefix}: missing required top-level keys {missing}")
    if extra:
        errors.append(f"{prefix}: unexpected extra top-level keys {extra}")
    if missing or extra:
        # Still check present fields for helpful diagnostics.
        pass

    if "module" in record:
        mod = record["module"]
        if not isinstance(mod, str) or mod not in VALID_MODULES:
            errors.append(f"{prefix}.module: must be one of {sorted(VALID_MODULES)}, got {mod!r}")

    for field in ("business_question", "method", "segment", "business_takeaway"):
        if field in record and not _is_non_empty_str(record[field]):
            errors.append(f"{prefix}.{field}: must be a non-empty string")

    if "external_context_controlled" in record:
        ctx = record["external_context_controlled"]
        if not isinstance(ctx, list) or len(ctx) == 0 or not all(_is_non_empty_str(item) for item in ctx):
            errors.append(f"{prefix}.external_context_controlled: must be a non-empty list of strings")

    for field in ("naive_estimate", "causal_estimate"):
        if field in record and not _is_finite_number(record[field]):
            errors.append(f"{prefix}.{field}: must be a finite number")

    if "ci_95" in record:
        ci = record["ci_95"]
        if not isinstance(ci, list) or len(ci) != 2 or not all(_is_finite_number(v) for v in ci):
            errors.append(f"{prefix}.ci_95: must be a 2-element list of finite numbers [low, high]")
        elif float(ci[0]) > float(ci[1]):
            errors.append(f"{prefix}.ci_95: lower bound ({ci[0]}) must be <= upper bound ({ci[1]})")

    if "statistical_guardrail" in record:
        sg = record["statistical_guardrail"]
        if not isinstance(sg, dict):
            errors.append(f"{prefix}.statistical_guardrail: must be an object (dict)")
        else:
            sg_missing = sorted(STATISTICAL_GUARDRAIL_KEYS - set(sg.keys()))
            sg_extra = sorted(set(sg.keys()) - STATISTICAL_GUARDRAIL_KEYS)
            if sg_missing:
                errors.append(f"{prefix}.statistical_guardrail: missing keys {sg_missing}")
            if sg_extra:
                errors.append(f"{prefix}.statistical_guardrail: unexpected keys {sg_extra}")
            for prob_key in ("p_value", "fdr_adjusted_q", "bayesian_prob_positive"):
                if prob_key in sg:
                    val = sg[prob_key]
                    if not _is_finite_number(val) or not (0.0 <= float(val) <= 1.0):
                        errors.append(
                            f"{prefix}.statistical_guardrail.{prob_key}: must be a finite number in [0.0, 1.0]"
                        )

    if "refutation_checks" in record:
        rc = record["refutation_checks"]
        if not isinstance(rc, dict):
            errors.append(f"{prefix}.refutation_checks: must be an object (dict)")
        else:
            rc_missing = sorted(REFUTATION_CHECK_KEYS - set(rc.keys()))
            rc_extra = sorted(set(rc.keys()) - REFUTATION_CHECK_KEYS)
            if rc_missing:
                errors.append(f"{prefix}.refutation_checks: missing keys {rc_missing}")
            if rc_extra:
                errors.append(f"{prefix}.refutation_checks: unexpected keys {rc_extra}")
            for bool_key in ("placebo_treatment_passed", "random_common_cause_passed"):
                if bool_key in rc and not isinstance(rc[bool_key], bool):
                    errors.append(f"{prefix}.refutation_checks.{bool_key}: must be a boolean")
            if "covariate_balance_max_smd" in rc:
                smd = rc["covariate_balance_max_smd"]
                if not _is_finite_number(smd) or float(smd) < 0.0:
                    errors.append(
                        f"{prefix}.refutation_checks.covariate_balance_max_smd: must be a finite number >= 0.0"
                    )

    return errors


def validate_finding(record: dict[str, Any]) -> dict[str, Any]:
    """Validate a single finding dictionary against the 11-key contract."""
    errors = collect_finding_errors(record)
    if errors:
        raise ContractValidationError(errors)
    return record


def validate_findings(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Validate a non-empty list of finding records against the 11-key contract."""
    if not isinstance(records, list) or len(records) == 0:
        raise ContractValidationError(["findings payload must be a non-empty JSON list of finding objects"])

    all_errors: list[str] = []
    for idx, rec in enumerate(records):
        all_errors.extend(collect_finding_errors(rec, prefix=f"findings[{idx}]"))

    if all_errors:
        raise ContractValidationError(all_errors)
    return records


def validate_findings_file(path: str | Path) -> list[dict[str, Any]]:
    """Load and validate a JSON file containing a list of CausalPulse findings."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Findings file not found: {file_path}")
    payload = json.loads(file_path.read_text(encoding="utf-8"))
    return validate_findings(payload)


def audit_findings(records: list[Any]) -> list[dict[str, Any]]:
    """Return a structured per-record contract compliance report for UI display."""
    report: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        errs = collect_finding_errors(rec, prefix=f"findings[{idx}]")
        is_dict = isinstance(rec, dict)
        report.append(
            {
                "index": idx,
                "module": rec.get("module", "UNKNOWN") if is_dict else "INVALID",
                "segment": rec.get("segment", "UNKNOWN") if is_dict else "INVALID",
                "key_count": len(rec.keys()) if is_dict else 0,
                "valid": len(errs) == 0,
                "errors": errs,
            }
        )
    return report


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate CausalPulse 11-key findings JSON files.")
    parser.add_argument("files", nargs="+", help="Path(s) to JSON files to validate")
    args = parser.parse_args(argv)

    exit_code = 0
    for file_arg in args.files:
        try:
            records = validate_findings_file(file_arg)
            print(f"VALID: {file_arg} ({len(records)} finding records match 11-key contract)")
        except (FileNotFoundError, json.JSONDecodeError, ContractValidationError) as exc:
            print(f"INVALID: {file_arg} -> {exc}", file=sys.stderr)
            exit_code = 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(_main())
