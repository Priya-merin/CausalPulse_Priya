"""Tests for the CausalPulse 11-key JSON contract validator."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from src.contracts.schema import (
    REQUIRED_TOP_LEVEL_KEYS,
    ContractValidationError,
    audit_findings,
    validate_finding,
    validate_findings_file,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_FINDINGS_PATH = REPO_ROOT / "outputs/sample_findings.json"


def _valid_record() -> dict:
    return {
        "module": "M5",
        "business_question": "Does proactive care lift 90-day retention?",
        "method": "EconML CausalForestDML",
        "segment": "VIP_HighValue",
        "external_context_controlled": ["open_meteo_precip_mm", "nager_is_public_holiday"],
        "naive_estimate": 0.04,
        "causal_estimate": 0.14,
        "ci_95": [0.09, 0.19],
        "statistical_guardrail": {
            "p_value": 0.001,
            "fdr_adjusted_q": 0.004,
            "bayesian_prob_positive": 0.999,
        },
        "refutation_checks": {
            "placebo_treatment_passed": True,
            "random_common_cause_passed": True,
            "covariate_balance_max_smd": 0.045,
        },
        "business_takeaway": "Target VIP_HighValue orders for positive net ROI.",
    }


def test_exact_11_top_level_keys() -> None:
    assert len(REQUIRED_TOP_LEVEL_KEYS) == 11
    record = _valid_record()
    assert validate_finding(record) == record


def test_sample_findings_file_validates_all_modules() -> None:
    records = validate_findings_file(SAMPLE_FINDINGS_PATH)
    assert len(records) >= 5
    assert {r["module"] for r in records} == {"M1", "M2", "M3", "M4", "M5"}


def test_missing_top_level_key_rejected() -> None:
    bad = _valid_record()
    del bad["business_takeaway"]
    with pytest.raises(ContractValidationError, match="missing required top-level keys"):
        validate_finding(bad)


def test_extra_top_level_key_rejected() -> None:
    bad = _valid_record()
    bad["unapproved_extra_field"] = 123
    with pytest.raises(ContractValidationError, match="unexpected extra top-level keys"):
        validate_finding(bad)


def test_inverted_ci_95_rejected() -> None:
    bad = _valid_record()
    bad["ci_95"] = [0.22, 0.08]
    with pytest.raises(ContractValidationError, match="ci_95"):
        validate_finding(bad)


def test_out_of_range_statistical_guardrail_rejected() -> None:
    bad = _valid_record()
    bad["statistical_guardrail"]["fdr_adjusted_q"] = 1.25
    with pytest.raises(ContractValidationError, match="fdr_adjusted_q"):
        validate_finding(bad)


def test_invalid_refutation_checks_rejected() -> None:
    bad = copy.deepcopy(_valid_record())
    bad["refutation_checks"]["placebo_treatment_passed"] = "true"
    bad["refutation_checks"]["covariate_balance_max_smd"] = -0.02
    with pytest.raises(ContractValidationError) as exc_info:
        validate_finding(bad)
    msg = str(exc_info.value)
    assert "placebo_treatment_passed" in msg
    assert "covariate_balance_max_smd" in msg


def test_audit_findings_reports_valid_and_invalid() -> None:
    good = _valid_record()
    bad = _valid_record()
    del bad["method"]
    report = audit_findings([good, bad])
    assert len(report) == 2
    assert report[0]["valid"] is True
    assert report[1]["valid"] is False
    assert any("missing required top-level keys" in err for err in report[1]["errors"])
