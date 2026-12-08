# CausalPulse Project Brief (Tracks 5 & 6)

- Goal: 100% open-source, external-ready Context-Aware Causal AI Decision Intelligence Workbench (zero Google-internal dependencies).
- Data Contract (Upstream): Never read raw CSVs directly inside analytical modules; query DuckDB SQL mart views (`data/causalpulse.duckdb`). Daily weather (Open-Meteo) & holidays (Nager.Date) are order-level confounders; monthly FRED macro series are reserved for time-series forecasting & executive context.
- JSON Contract (Downstream): Modules M1–M5 emit validated JSON records matching the 11-key schema:
  `module`, `business_question`, `method`, `segment`, `external_context_controlled`, `naive_estimate`, `causal_estimate`, `ci_95`, `statistical_guardrail` (`p_value`, `fdr_adjusted_q`, `bayesian_prob_positive`), `refutation_checks` (`placebo_treatment_passed`, `random_common_cause_passed`, `covariate_balance_max_smd`), `business_takeaway`.

## Track 5: Causal ML, Uplift Modeling & ROI Simulation
- Phase 1 (`docs/05_uplift_and_roi.md`): Select leakage-free pre-treatment features (X) for `CausalForestDML`, verify treatment overlap across segments, and define the intervention cost vs. retained value ROI equation.
- Phase 2 PoC (`src/causal_ml/uplift_engine.py`): Fit `econml` `CausalForestDML` to estimate segment-level CATE and output a targeting ROI comparison table + `outputs/findings_m5.json`.
- Full Capstone: Add `LinearDML`, SHAP feature interactions, Persuadables vs. Sure Things segmentation, out-of-sample Qini/AUUC uplift curves, and ROI budget simulator.

## Track 6: Grounded AI Copilot, Streamlit Workbench & Integration
- Phase 1 (`docs/06_contract_and_ui.md`): Pin conflict-free `requirements.txt` (`duckdb`, `dowhy`, `econml`, `ruptures`, `statsmodels`, `streamlit`, `plotly`, `pytest`), build 11-key JSON validator + `outputs/sample_findings.json`, and design 6 Streamlit tabs.
- Phase 2 PoC (`src/copilot/brief_generator.py`, `run_poc.py`, `app/main.py`): Provider-agnostic `.env` Gemini/OpenAI adapter defaulting to a deterministic offline grounded mode (strictly citing JSON keys; untested ideas labeled `Candidate Hypothesis`), unified `run_poc.py`, and 6-tab Streamlit + Plotly app.
