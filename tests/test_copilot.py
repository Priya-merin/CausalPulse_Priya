"""Tests for Track 6 Provider-Agnostic Grounded AI Copilot brief generator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from src.contracts.schema import ContractValidationError, validate_findings_file
from src.copilot.brief_generator import CopilotConfig, generate_executive_brief

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_FINDINGS_PATH = REPO_ROOT / "outputs/sample_findings.json"


def test_offline_grounded_brief_deterministic_and_strictly_cited() -> None:
    findings = validate_findings_file(SAMPLE_FINDINGS_PATH)
    cfg = CopilotConfig(provider="offline")

    res_1 = generate_executive_brief(findings, config=cfg)
    res_2 = generate_executive_brief(findings, config=cfg)

    assert res_1.provider_used == "offline"
    assert res_1.fallback_triggered is False
    assert res_1.markdown_brief == res_2.markdown_brief
    assert res_1.cited_records_count == len(findings)

    md = res_1.markdown_brief
    # Strict citation of JSON keys & values
    for rec in findings:
        assert f"module={rec['module']}" in md
        assert f"segment={rec['segment']}" in md
        assert f"causal_estimate={rec['causal_estimate']:.4f}" in md
        assert "statistical_guardrail.fdr_adjusted_q=" in md
        assert "refutation_checks.covariate_balance_max_smd=" in md

    # Untested ideas explicitly labeled Candidate Hypothesis
    assert "Candidate Hypothesis:" in md
    assert len(res_1.candidate_hypotheses) >= 2


def test_copilot_rejects_unvalidated_records() -> None:
    with pytest.raises(ContractValidationError):
        generate_executive_brief([{"module": "M1", "segment": "Broken"}], config=CopilotConfig(provider="offline"))


def test_gemini_adapter_uses_mocked_transport_offline() -> None:
    findings = validate_findings_file(SAMPLE_FINDINGS_PATH)
    captured: dict[str, Any] = {}

    def fake_transport(url: str, headers: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
        captured["url"] = url
        captured["headers"] = headers
        captured["payload"] = payload
        return {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": (
                                    "Grounded Gemini Brief: `module=M5`, `causal_estimate=0.1450`.\n"
                                    "- Candidate Hypothesis: Test SMS-only care tier."
                                )
                            }
                        ]
                    }
                }
            ]
        }

    cfg = CopilotConfig(provider="gemini", gemini_api_key="fake-gemini-key", gemini_model="gemini-2.0-flash")
    res = generate_executive_brief(findings, config=cfg, transport=fake_transport)

    assert res.provider_used == "gemini"
    assert res.fallback_triggered is False
    assert "generativelanguage.googleapis.com" in captured["url"]
    assert "fake-gemini-key" in captured["url"]
    assert "Candidate Hypothesis" in res.markdown_brief


def test_openai_adapter_uses_mocked_transport_offline() -> None:
    findings = validate_findings_file(SAMPLE_FINDINGS_PATH)
    captured: dict[str, Any] = {}

    def fake_transport(url: str, headers: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
        captured["url"] = url
        captured["headers"] = headers
        captured["payload"] = payload
        return {
            "choices": [
                {
                    "message": {
                        "content": "Grounded OpenAI Brief citing `module=M1` and `causal_estimate=-0.0940`."
                    }
                }
            ]
        }

    cfg = CopilotConfig(provider="openai", openai_api_key="fake-openai-key", openai_model="gpt-4o-mini")
    res = generate_executive_brief(findings, config=cfg, transport=fake_transport)

    assert res.provider_used == "openai"
    assert captured["url"] == "https://api.openai.com/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer fake-openai-key"
    # Even if LLM omitted Candidate Hypothesis, brief generator guarantees explicit tag section
    assert "Candidate Hypothesis" in res.markdown_brief


def test_missing_api_key_falls_back_to_offline_mode() -> None:
    findings = validate_findings_file(SAMPLE_FINDINGS_PATH)
    cfg = CopilotConfig(provider="gemini", gemini_api_key="", allow_offline_fallback=True)
    res = generate_executive_brief(findings, config=cfg)

    assert res.provider_requested == "gemini"
    assert res.provider_used == "offline"
    assert res.fallback_triggered is True
    assert "Fallback Notice" in res.markdown_brief
