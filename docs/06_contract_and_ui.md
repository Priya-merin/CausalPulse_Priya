# Track 6 Phase 1: Dependency Pinning, 11-Key JSON Contract & 6-Tab UI Architecture

## 1. Conflict-Free Dependency Strategy (`requirements.txt`)
CausalPulse is 100% open-source and external-ready with zero Google-internal dependencies. All core analytical, causal inference, visualization, and testing packages are pinned to mutually compatible versions verified on Python 3.13 in `requirements.txt`:

- **SQL Mart Engine**: `duckdb` (analytical modules query SQL mart views only; zero raw CSV reads)
- **Causal Inference & Uplift**: `dowhy`, `econml`, `scikit-learn`, `scipy`, `statsmodels`
- **Change-Point / Regime Detection**: `ruptures`
- **Workbench UI & Visualization**: `streamlit`, `plotly`, `pandas`, `numpy`
- **Config, Validation & Testing**: `python-dotenv`, `pydantic`, `pytest`

> See `requirements.txt` for the exact verified pinned versions resolved inside `.venv`.

---

## 2. Downstream 11-Key JSON Contract (`src/contracts/schema.py`)

Every analytical module (`M1`–`M5`) emits a JSON list of finding records conforming strictly to the **exact 11 top-level keys** below. Records with missing keys, unexpected extra keys, inverted confidence intervals, or out-of-range probabilities are rejected by `validate_findings()`.

| # | Key | Type | Constraints |
|---|---|---|---|
| 1 | `module` | `string` | One of `"M1"`, `"M2"`, `"M3"`, `"M4"`, `"M5"` |
| 2 | `business_question` | `string` | Non-empty decision question |
| 3 | `method` | `string` | Non-empty estimator / methodology name |
| 4 | `segment` | `string` | Non-empty population or customer segment label |
| 5 | `external_context_controlled` | `list[string]` | Non-empty list of external confounders/context controls (e.g., Open-Meteo weather, Nager.Date holidays, FRED macro) |
| 6 | `naive_estimate` | `number` | Finite float (unadjusted / naive effect estimate) |
| 7 | `causal_estimate` | `number` | Finite float (confounder-adjusted causal estimate) |
| 8 | `ci_95` | `list[number]` | Exact 2-element list `[low, high]` with `low <= high` |
| 9 | `statistical_guardrail` | `object` | Exact 3 keys: `p_value` $\in [0,1]$, `fdr_adjusted_q` $\in [0,1]$, `bayesian_prob_positive` $\in [0,1]$ |
| 10 | `refutation_checks` | `object` | Exact 3 keys: `placebo_treatment_passed` (`bool`), `random_common_cause_passed` (`bool`), `covariate_balance_max_smd` (`number >= 0`) |
| 11 | `business_takeaway` | `string` | Non-empty plain-language executive recommendation |

### CLI Validation
```bash
python -m src.contracts.schema outputs/sample_findings.json outputs/findings_m5.json
```

---

## 3. Grounded AI Copilot Design (`src/copilot/brief_generator.py`)

- **Provider-Agnostic `.env` Configuration**:
  - `CAUSALPULSE_LLM_PROVIDER=offline` (default) — deterministic offline grounded generator requiring zero API keys and zero external network calls.
  - `CAUSALPULSE_LLM_PROVIDER=gemini` — optional public Gemini REST adapter (`GEMINI_API_KEY`, `GEMINI_MODEL`).
  - `CAUSALPULSE_LLM_PROVIDER=openai` — optional OpenAI Chat Completions REST adapter (`OPENAI_API_KEY`, `OPENAI_MODEL`).
- **Strict Grounding Rules**:
  1. Input records are always validated against the 11-key schema before brief generation.
  2. Every numerical claim cites exact JSON keys (`module`, `segment`, `naive_estimate`, `causal_estimate`, `ci_95`, `statistical_guardrail.fdr_adjusted_q`, `refutation_checks.*`).
  3. Any untested recommendation or follow-up experiment not directly estimated in validated JSON outputs is explicitly labeled **`Candidate Hypothesis`**.

---

## 4. Six-Tab Streamlit + Plotly Workbench Design (`app/main.py`)

| Tab | Title | Primary Data Sources | Key Visuals & Controls |
|---|---|---|---|
| 1 | **Executive Overview** | `findings_m5.json` + `sample_findings.json` (M1–M4) + DuckDB `mart_monthly_macro` | Portfolio KPI cards, Naive vs. Causal confounding bias chart (Plotly), monthly FRED macro executive context trends |
| 2 | **Observational Causal (M1–M2)** | Validated M1–M2 records | Naive vs. Causal estimate + 95% CI error bars, weather/holiday confounders controlled, refutation & SMD audit |
| 3 | **Time-Series & Regimes (M3–M4)** | Validated M3–M4 records + DuckDB `mart_monthly_macro` | Regime/DiD causal estimates + monthly retention overlaid with FRED CPI & Retail Sales |
| 4 | **Uplift & CATE (M5)** | `outputs/findings_m5.json` + `outputs/overlap_diagnostics_m5.json` | Segment CATE forest plot with 95% CIs & ROI break-even line, propensity overlap histogram, IPW Max SMD table |
| 5 | **ROI & Targeting Simulator (M5)** | `outputs/roi_comparison_m5.json` | Interactive sliders (`Intervention Cost`, `Retained Value`, `Max Coverage %`) recomputing Blanket vs. Random vs. Naive vs. Uplift-Targeted Net ROI live |
| 6 | **Grounded AI Copilot & Contract Audit** | `brief_generator.py` + `schema.py` audit | Deterministic offline / `.env` provider brief generator, `Candidate Hypothesis` callouts, Markdown export, live 11-key contract audit table |
