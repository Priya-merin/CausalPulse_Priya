"""Track 6 Phase 2 PoC: Provider-Agnostic Grounded AI Copilot Brief Generator.

Features:
- Loads optional `.env` configuration via `python-dotenv`.
- Supports `CAUSALPULSE_LLM_PROVIDER` in {"offline", "gemini", "openai"}.
- Defaults to a 100% deterministic offline grounded mode requiring zero API keys.
- Strictly validates every input finding against the 11-key JSON contract first.
- Explicitly cites validated JSON keys for every numeric claim and labels any
  untested operational idea or follow-up experiment as `Candidate Hypothesis`.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv

from src.contracts.schema import validate_findings

TransportFn = Callable[[str, dict[str, str], dict[str, Any]], dict[str, Any]]


@dataclass(frozen=True)
class CopilotConfig:
    """Provider-agnostic configuration resolved from `.env` and environment variables."""

    provider: str = "offline"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.0-flash"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    timeout_seconds: int = 30
    allow_offline_fallback: bool = True

    @classmethod
    def from_env(cls, env_path: str | Path | None = ".env") -> "CopilotConfig":
        if env_path is not None:
            p = Path(env_path)
            if p.exists():
                load_dotenv(dotenv_path=p, override=False)

        provider = os.getenv("CAUSALPULSE_LLM_PROVIDER", "offline").strip().lower() or "offline"
        return cls(
            provider=provider,
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip() or "gemini-2.0-flash",
            openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini",
        )


@dataclass
class BriefResult:
    """Structured output returned by `generate_executive_brief`."""

    provider_requested: str
    provider_used: str
    markdown_brief: str
    cited_records_count: int
    citations: list[str] = field(default_factory=list)
    candidate_hypotheses: list[str] = field(default_factory=list)
    fallback_triggered: bool = False
    fallback_reason: str | None = None


def _default_http_post_json(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: int = 30) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _format_citation(rec: dict[str, Any]) -> str:
    sg = rec["statistical_guardrail"]
    rc = rec["refutation_checks"]
    ci_low, ci_high = rec["ci_95"]
    return (
        f"[module={rec['module']} | segment={rec['segment']} | method={rec['method']} | "
        f"naive_estimate={rec['naive_estimate']:.4f} | causal_estimate={rec['causal_estimate']:.4f} | "
        f"ci_95=[{ci_low:.4f}, {ci_high:.4f}] | "
        f"statistical_guardrail.p_value={sg['p_value']:.4f} | "
        f"statistical_guardrail.fdr_adjusted_q={sg['fdr_adjusted_q']:.4f} | "
        f"statistical_guardrail.bayesian_prob_positive={sg['bayesian_prob_positive']:.4f} | "
        f"refutation_checks.placebo_treatment_passed={rc['placebo_treatment_passed']} | "
        f"refutation_checks.random_common_cause_passed={rc['random_common_cause_passed']} | "
        f"refutation_checks.covariate_balance_max_smd={rc['covariate_balance_max_smd']:.4f}]"
    )


def _passes_all_guardrails(rec: dict[str, Any]) -> bool:
    sg = rec["statistical_guardrail"]
    rc = rec["refutation_checks"]
    return bool(
        sg["fdr_adjusted_q"] < 0.05
        and rc["placebo_treatment_passed"]
        and rc["random_common_cause_passed"]
        and rc["covariate_balance_max_smd"] <= 0.10
    )


def _build_offline_grounded_brief(
    findings: list[dict[str, Any]],
    *,
    roi_comparison: dict[str, Any] | None = None,
    macro_context: list[dict[str, Any]] | None = None,
) -> tuple[str, list[str], list[str]]:
    """Deterministic, zero-hallucination brief strictly citing validated JSON keys."""
    modules_present = sorted({rec["module"] for rec in findings})
    passed = [rec for rec in findings if _passes_all_guardrails(rec)]
    flagged = [rec for rec in findings if not _passes_all_guardrails(rec)]

    citations: list[str] = []
    lines: list[str] = [
        "# CausalPulse Executive Decision Brief (Grounded Offline Mode)",
        "",
        "## Governance & Contract Verification",
        f"- **Schema Validation**: All `{len(findings)}` records validated against the 11-key CausalPulse JSON contract.",
        f"- **Modules Covered**: `{', '.join(modules_present)}`.",
        f"- **Guardrail Summary**: `{len(passed)}` passed strict statistical & refutation guardrails "
        f"(`fdr_adjusted_q < 0.05`, both refutation checks `True`, `covariate_balance_max_smd <= 0.10`); "
        f"`{len(flagged)}` require caution or exclusion.",
        "",
        "## Validated Causal Findings (Naive vs. Causal Audit)",
    ]

    for rec in findings:
        cite = _format_citation(rec)
        citations.append(cite)
        bias = rec["naive_estimate"] - rec["causal_estimate"]
        status_label = "APPROVED" if _passes_all_guardrails(rec) else "CAUTION / HOLD"
        ctx_str = ", ".join(rec["external_context_controlled"])
        lines.extend(
            [
                f"### {rec['module']} — `{rec['segment']}` ({status_label})",
                f"- **Business Question** (`business_question`): {rec['business_question']}",
                f"- **Estimate Comparison**: `naive_estimate={rec['naive_estimate']:+.4f}` vs. "
                f"`causal_estimate={rec['causal_estimate']:+.4f}` (confounding bias = `{bias:+.4f}`, "
                f"`ci_95=[{rec['ci_95'][0]:+.4f}, {rec['ci_95'][1]:+.4f}]`).",
                f"- **External Context Controlled** (`external_context_controlled`): `{ctx_str}`.",
                f"- **Takeaway** (`business_takeaway`): {rec['business_takeaway']}",
                f"- **Citation**: `{cite}`",
                "",
            ]
        )

    if roi_comparison and roi_comparison.get("policy_comparison"):
        assumptions = roi_comparison.get("assumptions", {})
        lines.extend(
            [
                "## Track 5 ROI Targeting Comparison",
                f"- **ROI Assumptions**: `intervention_cost_usd=${assumptions.get('intervention_cost_usd', 0):.2f}`, "
                f"`retained_value_usd=${assumptions.get('retained_value_usd', 0):.2f}`, "
                f"`breakeven_cate={assumptions.get('breakeven_cate', 0):.4f}`.",
                "",
                "| Policy | Targeted Orders | Share (%) | Avg CATE | Net ROI (USD) | ROI (%) |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for row in roi_comparison["policy_comparison"]:
            lines.append(
                f"| `{row['policy']}` | {row['targeted_orders']} | {row['targeted_share_pct']:.1f}% | "
                f"{row['avg_targeted_cate']:+.4f} | ${row['net_roi_usd']:,.2f} | {row['roi_pct']:.1f}% |"
            )
        lines.append("")

    if macro_context:
        latest = macro_context[-1]
        lines.extend(
            [
                "## Monthly Macroeconomic Executive Context (FRED — Non-Confounder Context)",
                f"- **Latest Period** (`month_date`): `{latest.get('month_date')}` — "
                f"`fred_cpi_yoy_pct={latest.get('fred_cpi_yoy_pct')}%`, "
                f"`fred_unemployment_pct={latest.get('fred_unemployment_pct')}%`, "
                f"`fred_retail_sales_index={latest.get('fred_retail_sales_index')}`, "
                f"`fred_consumer_sentiment={latest.get('fred_consumer_sentiment')}`.",
                "- *Data Contract Note*: Monthly FRED series provide macro executive framing and time-series context only; "
                "order-level causal models control for daily weather (Open-Meteo) and holidays (Nager.Date).",
                "",
            ]
        )

    candidate_hypotheses = [
        "Candidate Hypothesis: Testing a lower-cost SMS-only proactive care tier ($4 unit cost instead of $12) "
        "could turn sub-breakeven segments (such as New_Shopper) net-ROI positive; requires a randomized holdout experiment.",
        "Candidate Hypothesis: Adding carrier-specific transit reliability features and SHAP interaction rules in "
        "Full Capstone Phase 3 may further sharpen Persuadables vs. Sure Things separation; untested in current PoC JSON.",
        "Candidate Hypothesis: Pairing proactive care vouchers with dynamic inventory re-allocation during peak "
        "holiday windows may compound retention lift; not estimated in validated M1-M5 outputs.",
    ]

    lines.append("## Untested Follow-Up Ideas (`Candidate Hypothesis`)")
    lines.append(
        "_The items below are NOT derived from causal estimates in the validated JSON contract and are explicitly "
        "tagged as `Candidate Hypothesis` for future experimentation:_"
    )
    for hyp in candidate_hypotheses:
        lines.append(f"- **{hyp}**")
    lines.append("")

    return "\n".join(lines), citations, candidate_hypotheses


def _build_llm_prompt(
    findings: list[dict[str, Any]],
    roi_comparison: dict[str, Any] | None,
    macro_context: list[dict[str, Any]] | None,
) -> tuple[str, str]:
    system_prompt = (
        "You are the CausalPulse Grounded Decision Intelligence Copilot. "
        "STRICT RULES:\n"
        "1. Rely ONLY on the validated 11-key JSON findings, ROI comparison, and macro context supplied.\n"
        "2. Cite exact JSON keys inline for every numeric figure (e.g. `module`, `segment`, `naive_estimate`, "
        "`causal_estimate`, `ci_95`, `statistical_guardrail.fdr_adjusted_q`, `refutation_checks.covariate_balance_max_smd`).\n"
        "3. Never fabricate numbers or extrapolate causal claims beyond validated records.\n"
        "4. Explicitly prefix any untested recommendation or future idea with `Candidate Hypothesis:`."
    )
    payload = {
        "validated_findings": findings,
        "roi_comparison": (roi_comparison or {}).get("policy_comparison"),
        "latest_macro_context": macro_context[-1] if macro_context else None,
    }
    user_prompt = (
        "Generate a concise Markdown executive brief summarizing validated causal decisions, "
        "confounding bias (naive vs causal), guardrail flags, ROI targeting comparison, and 2-3 "
        "explicitly labeled `Candidate Hypothesis` next steps.\n\n"
        f"VALIDATED_INPUT_JSON:\n{json.dumps(payload, indent=2)}"
    )
    return system_prompt, user_prompt


def _call_gemini(
    config: CopilotConfig,
    system_prompt: str,
    user_prompt: str,
    transport: TransportFn | None = None,
) -> str:
    if not config.gemini_api_key:
        raise ValueError("GEMINI_API_KEY is required when CAUSALPULSE_LLM_PROVIDER=gemini")
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{config.gemini_model}:generateContent?key={config.gemini_api_key}"
    )
    headers = {"Content-Type": "application/json"}
    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {"temperature": 0.1},
    }
    sender = transport or (lambda u, h, p: _default_http_post_json(u, h, p, timeout=config.timeout_seconds))
    resp = sender(url, headers, payload)
    candidates = resp.get("candidates") or []
    parts = (candidates[0].get("content") or {}).get("parts") or [] if candidates else []
    text = "".join(str(part.get("text", "")) for part in parts).strip()
    if not text:
        raise ValueError("Gemini API response did not include generated text.")
    return text


def _call_openai(
    config: CopilotConfig,
    system_prompt: str,
    user_prompt: str,
    transport: TransportFn | None = None,
) -> str:
    if not config.openai_api_key:
        raise ValueError("OPENAI_API_KEY is required when CAUSALPULSE_LLM_PROVIDER=openai")
    url = "https://api.openai.com/v1/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {config.openai_api_key}",
    }
    payload = {
        "model": config.openai_model,
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    sender = transport or (lambda u, h, p: _default_http_post_json(u, h, p, timeout=config.timeout_seconds))
    resp = sender(url, headers, payload)
    choices = resp.get("choices") or []
    text = str(((choices[0].get("message") or {}).get("content", "")) if choices else "").strip()
    if not text:
        raise ValueError("OpenAI API response did not include generated text.")
    return text


def generate_executive_brief(
    findings: list[dict[str, Any]],
    *,
    roi_comparison: dict[str, Any] | None = None,
    macro_context: list[dict[str, Any]] | None = None,
    config: CopilotConfig | None = None,
    transport: TransportFn | None = None,
) -> BriefResult:
    """Validate 11-key findings and generate a grounded executive brief.

    Always defaults to deterministic offline grounded mode when provider == 'offline'
    (or falls back safely if an external provider is unconfigured/unreachable and
    `allow_offline_fallback` is True).
    """
    validated = validate_findings(findings)
    cfg = config or CopilotConfig.from_env()

    offline_md, citations, candidate_hypotheses = _build_offline_grounded_brief(
        validated,
        roi_comparison=roi_comparison,
        macro_context=macro_context,
    )

    provider = cfg.provider.lower()
    if provider == "offline":
        return BriefResult(
            provider_requested="offline",
            provider_used="offline",
            markdown_brief=offline_md,
            cited_records_count=len(validated),
            citations=citations,
            candidate_hypotheses=candidate_hypotheses,
        )

    if provider not in {"gemini", "openai"}:
        raise ValueError(f"Unsupported CAUSALPULSE_LLM_PROVIDER={provider!r}. Expected 'offline', 'gemini', or 'openai'.")

    system_prompt, user_prompt = _build_llm_prompt(validated, roi_comparison, macro_context)
    try:
        if provider == "gemini":
            llm_text = _call_gemini(cfg, system_prompt, user_prompt, transport=transport)
        else:
            llm_text = _call_openai(cfg, system_prompt, user_prompt, transport=transport)

        # Ensure Candidate Hypothesis section is explicitly present even if LLM omits label
        if "Candidate Hypothesis" not in llm_text:
            llm_text = (
                llm_text
                + "\n\n## Untested Follow-Up Ideas (`Candidate Hypothesis`)\n"
                + "\n".join(f"- **{h}**" for h in candidate_hypotheses)
            )
        return BriefResult(
            provider_requested=provider,
            provider_used=provider,
            markdown_brief=llm_text,
            cited_records_count=len(validated),
            citations=citations,
            candidate_hypotheses=candidate_hypotheses,
        )
    except (ValueError, urllib.error.URLError, KeyError, IndexError, json.JSONDecodeError) as exc:
        if not cfg.allow_offline_fallback:
            raise
        banner = (
            f"> **Fallback Notice**: Requested provider `{provider}` unavailable ({exc}). "
            f"Generated deterministic offline grounded brief instead.\n\n"
        )
        return BriefResult(
            provider_requested=provider,
            provider_used="offline",
            markdown_brief=banner + offline_md,
            cited_records_count=len(validated),
            citations=citations,
            candidate_hypotheses=candidate_hypotheses,
            fallback_triggered=True,
            fallback_reason=str(exc),
        )
