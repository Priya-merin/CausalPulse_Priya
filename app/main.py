"""CausalPulse Track 6 Phase 2 PoC: 6-Tab Streamlit + Plotly Decision Intelligence Workbench.

Reads exclusively from:
- DuckDB SQL mart views (`data/causalpulse.duckdb`: `mart_monthly_macro`, `mart_order_causal`)
- Validated 11-key JSON outputs (`outputs/findings_m5.json`, `outputs/sample_findings.json`)
- Track 5 ROI & overlap JSON artifacts (`outputs/roi_comparison_m5.json`, `outputs/overlap_diagnostics_m5.json`)
- Track 6 Grounded AI Copilot (`src/copilot/brief_generator.py`)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# Ensure repo root is on sys.path when invoked via `streamlit run app/main.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.contracts.schema import audit_findings, validate_findings  # noqa: E402
from src.copilot.brief_generator import CopilotConfig, generate_executive_brief  # noqa: E402
from src.data.duckdb_mart_seed import DEFAULT_DB_PATH, ensure_duckdb_marts  # noqa: E402

DB_PATH = REPO_ROOT / DEFAULT_DB_PATH
SAMPLE_FINDINGS_PATH = REPO_ROOT / "outputs/sample_findings.json"
M5_FINDINGS_PATH = REPO_ROOT / "outputs/findings_m5.json"
ROI_M5_PATH = REPO_ROOT / "outputs/roi_comparison_m5.json"
OVERLAP_M5_PATH = REPO_ROOT / "outputs/overlap_diagnostics_m5.json"


def _load_json_safe(path: Path) -> Any | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_macro_df(db_path: Path) -> pd.DataFrame:
    """Query DuckDB view `mart_monthly_macro` for executive macroeconomic context."""
    resolved = ensure_duckdb_marts(db_path=db_path)
    con = duckdb.connect(str(resolved), read_only=True)
    try:
        df = con.execute("SELECT * FROM mart_monthly_macro ORDER BY month_date").fetchdf()
    finally:
        con.close()
    df["month_date"] = pd.to_datetime(df["month_date"])
    return df


def load_workbench_data() -> dict[str, Any]:
    """Load validated findings, ROI/overlap diagnostics, and DuckDB monthly macro context."""
    sample_raw = _load_json_safe(SAMPLE_FINDINGS_PATH) or []
    m5_raw = _load_json_safe(M5_FINDINGS_PATH)

    upstream_m1_m4 = [rec for rec in sample_raw if isinstance(rec, dict) and rec.get("module") != "M5"]
    if m5_raw:
        active_m5 = m5_raw
        m5_source = "outputs/findings_m5.json (Live CausalForestDML)"
    else:
        active_m5 = [rec for rec in sample_raw if isinstance(rec, dict) and rec.get("module") == "M5"]
        m5_source = "outputs/sample_findings.json (Sample Fallback — run `python run_poc.py`)"

    combined = upstream_m1_m4 + active_m5
    audit_rows = audit_findings(combined)
    valid_records = [rec for rec, row in zip(combined, audit_rows) if row["valid"]]

    roi_data = _load_json_safe(ROI_M5_PATH)
    overlap_data = _load_json_safe(OVERLAP_M5_PATH)
    macro_df = load_macro_df(DB_PATH)

    return {
        "combined_raw": combined,
        "valid_records": valid_records,
        "audit_rows": audit_rows,
        "m5_source": m5_source,
        "roi_data": roi_data,
        "overlap_data": overlap_data,
        "macro_df": macro_df,
    }


def _recompute_interactive_roi(
    order_scores: list[dict[str, Any]],
    intervention_cost: float,
    retained_value: float,
    max_coverage_pct: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recompute policy comparison & segment ROI dynamically from slider parameters."""
    df_scores = pd.DataFrame(order_scores)
    n = len(df_scores)
    cates = df_scores["cate"].to_numpy(dtype=float)
    breakeven = intervention_cost / max(retained_value, 1e-6)
    max_k = max(1, int(round(n * (max_coverage_pct / 100.0))))

    # Uplift-targeted policy: positive ROI orders capped by budget coverage slider
    positive_idx = np.where(cates > breakeven)[0]
    if len(positive_idx) > max_k:
        top_order = positive_idx[np.argsort(cates[positive_idx])[::-1][:max_k]]
        uplift_mask = np.zeros(n, dtype=bool)
        uplift_mask[top_order] = True
    else:
        uplift_mask = cates > breakeven

    rng = np.random.default_rng(42)
    policies = {
        "Blanket_All_Orders": np.ones(n, dtype=bool),
        "Random_30pct": rng.random(n) < 0.30,
        "Naive_WeatherHoliday_Risk": df_scores["is_weather_or_holiday"].to_numpy(dtype=bool),
        "CausalForestDML_Targeted": uplift_mask,
    }

    rows: list[dict[str, Any]] = []
    for name, mask in policies.items():
        targeted_n = int(np.sum(mask))
        inc_retained = float(np.sum(cates[mask])) if targeted_n > 0 else 0.0
        gross_val = inc_retained * retained_value
        total_cost = targeted_n * intervention_cost
        net_roi = gross_val - total_cost
        roi_pct = (net_roi / total_cost * 100.0) if total_cost > 0 else 0.0
        rows.append(
            {
                "Policy": name,
                "Targeted Orders": targeted_n,
                "Coverage (%)": round(targeted_n / n * 100.0, 1) if n else 0.0,
                "Expected Retained": round(inc_retained, 1),
                "Total Cost ($)": round(total_cost, 2),
                "Gross Value ($)": round(gross_val, 2),
                "Net ROI ($)": round(net_roi, 2),
                "ROI (%)": round(roi_pct, 1),
            }
        )

    seg_rows: list[dict[str, Any]] = []
    for seg, grp in df_scores.groupby("segment", sort=True):
        seg_cates = grp["cate"].to_numpy(dtype=float)
        seg_idx = grp.index.to_numpy()
        seg_targeted = uplift_mask[seg_idx]
        t_n = int(np.sum(seg_targeted))
        seg_net = float(np.sum(seg_cates[seg_targeted]) * retained_value - t_n * intervention_cost)
        seg_blanket = float(np.sum(seg_cates) * retained_value - len(seg_cates) * intervention_cost)
        seg_rows.append(
            {
                "Segment": seg,
                "Orders": len(seg_cates),
                "Mean CATE": round(float(np.mean(seg_cates)), 4),
                "Targeted Orders": t_n,
                "Blanket Net ROI ($)": round(seg_blanket, 2),
                "Targeted Net ROI ($)": round(seg_net, 2),
            }
        )

    return pd.DataFrame(rows), pd.DataFrame(seg_rows)


def render_app() -> None:
    """Render the 6-tab CausalPulse Streamlit workbench."""
    st.set_page_config(
        page_title="CausalPulse Decision Intelligence Workbench",
        page_icon="📊",
        layout="wide",
    )

    data = load_workbench_data()
    valid_records: list[dict[str, Any]] = data["valid_records"]
    audit_rows: list[dict[str, Any]] = data["audit_rows"]
    roi_data: dict[str, Any] | None = data["roi_data"]
    overlap_data: dict[str, Any] | None = data["overlap_data"]
    macro_df: pd.DataFrame = data["macro_df"]
    copilot_cfg = CopilotConfig.from_env(REPO_ROOT / ".env")

    # Sidebar Governance Panel
    with st.sidebar:
        st.title("CausalPulse")
        st.caption("Context-Aware Causal AI Decision Intelligence Workbench (100% Open-Source)")
        st.divider()
        st.markdown("**Data & Contract Status**")
        st.success(f"DuckDB Marts Connected: `{DB_PATH.name}`")
        st.info(f"M5 Source: {data['m5_source']}")
        all_valid = all(r["valid"] for r in audit_rows) and len(audit_rows) > 0
        if all_valid:
            st.success(f"11-Key Contract: {len(valid_records)}/{len(audit_rows)} Valid")
        else:
            st.error(f"11-Key Contract: {len(valid_records)}/{len(audit_rows)} Valid")
        st.markdown(f"**Copilot Provider**: `{copilot_cfg.provider}`")
        st.caption("Configure `.env` to optionally enable Gemini or OpenAI; defaults to deterministic offline mode.")

    st.title("CausalPulse — Causal AI Decision Intelligence Workbench")
    st.caption(
        "Upstream DuckDB SQL Marts (Open-Meteo Weather + Nager.Date Holidays + Monthly FRED Macro) "
        "→ Validated 11-Key JSON Contract (M1–M5) → Grounded Executive Copilot"
    )

    tabs = st.tabs(
        [
            "1. Executive Overview",
            "2. Observational Causal (M1–M2)",
            "3. Time-Series & Regimes (M3–M4)",
            "4. Uplift & CATE (M5)",
            "5. ROI & Targeting Simulator",
            "6. Grounded AI Copilot & Audit",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Executive Overview & Monthly FRED Macro Context
    # ------------------------------------------------------------------
    with tabs[0]:
        st.subheader("Portfolio Causal Summary & Macroeconomic Executive Context")
        if valid_records:
            df_all = pd.DataFrame(
                [
                    {
                        "Module": r["module"],
                        "Segment": r["segment"],
                        "Label": f"{r['module']}: {r['segment']}",
                        "Method": r["method"],
                        "Naive Estimate": r["naive_estimate"],
                        "Causal Estimate": r["causal_estimate"],
                        "Bias (Naive - Causal)": r["naive_estimate"] - r["causal_estimate"],
                        "FDR q-value": r["statistical_guardrail"]["fdr_adjusted_q"],
                        "Max SMD": r["refutation_checks"]["covariate_balance_max_smd"],
                        "Refutations Passed": (
                            r["refutation_checks"]["placebo_treatment_passed"]
                            and r["refutation_checks"]["random_common_cause_passed"]
                        ),
                    }
                    for r in valid_records
                ]
            )

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Validated Findings", len(df_all))
            col2.metric(
                "Avg |Confounding Bias|",
                f"{df_all['Bias (Naive - Causal)'].abs().mean() * 100:.1f} pp",
            )
            col3.metric(
                "Refutation Pass Rate",
                f"{df_all['Refutations Passed'].mean() * 100:.0f}%",
            )
            best_roi_str = "N/A"
            if roi_data and roi_data.get("policy_comparison"):
                best_row = max(roi_data["policy_comparison"], key=lambda x: x["net_roi_usd"])
                best_roi_str = f"${best_row['net_roi_usd']:,.0f}"
            col4.metric("Best Targeting Net ROI", best_roi_str)

            fig_bias = go.Figure()
            fig_bias.add_bar(
                name="Naive Estimate",
                x=df_all["Label"],
                y=df_all["Naive Estimate"],
                marker_color="#94a3b8",
            )
            fig_bias.add_bar(
                name="Causal Estimate (Confounder-Adjusted)",
                x=df_all["Label"],
                y=df_all["Causal Estimate"],
                marker_color="#2563eb",
            )
            fig_bias.update_layout(
                title="Naive vs. Confounder-Adjusted Causal Estimates Across Modules M1–M5",
                barmode="group",
                yaxis_title="Estimated Retention Effect (Probability Lift)",
                height=380,
                margin=dict(t=45, b=40),
            )
            st.plotly_chart(fig_bias, use_container_width=True)
        else:
            st.warning("No validated findings available yet.")

        st.markdown("#### Monthly FRED Macro Executive Context (`mart_monthly_macro`)")
        st.caption("Reserved for time-series forecasting & executive context (never leaked as order-level causal confounders).")
        if not macro_df.empty:
            fig_macro = make_subplots(specs=[[{"secondary_y": True}]])
            fig_macro.add_trace(
                go.Scatter(
                    x=macro_df["month_date"],
                    y=macro_df["fred_cpi_yoy_pct"],
                    name="FRED CPI YoY (%)",
                    line=dict(color="#dc2626", width=2),
                ),
                secondary_y=False,
            )
            fig_macro.add_trace(
                go.Scatter(
                    x=macro_df["month_date"],
                    y=macro_df["fred_unemployment_pct"],
                    name="FRED Unemployment (%)",
                    line=dict(color="#ea580c", width=2, dash="dot"),
                ),
                secondary_y=False,
            )
            fig_macro.add_trace(
                go.Scatter(
                    x=macro_df["month_date"],
                    y=macro_df["fred_retail_sales_index"],
                    name="FRED Retail Sales Index",
                    line=dict(color="#0d9488", width=2.5),
                ),
                secondary_y=True,
            )
            fig_macro.update_yaxes(title_text="Rate (%)", secondary_y=False)
            fig_macro.update_yaxes(title_text="Retail Sales Index", secondary_y=True)
            fig_macro.update_layout(title="Monthly Macroeconomic Backdrop (24 Months)", height=340, margin=dict(t=40, b=30))
            st.plotly_chart(fig_macro, use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 2: Observational Causal Inference (M1–M2)
    # ------------------------------------------------------------------
    with tabs[1]:
        st.subheader("Observational ATE & Confounding Controls (Modules M1–M2)")
        m1_m2 = [r for r in valid_records if r["module"] in {"M1", "M2"}]
        if m1_m2:
            df_obs = pd.DataFrame(
                [
                    {
                        "Label": f"{r['module']}: {r['segment']}",
                        "Method": r["method"],
                        "Naive": r["naive_estimate"],
                        "Causal": r["causal_estimate"],
                        "CI Low": r["ci_95"][0],
                        "CI High": r["ci_95"][1],
                        "FDR q": r["statistical_guardrail"]["fdr_adjusted_q"],
                        "Max SMD": r["refutation_checks"]["covariate_balance_max_smd"],
                        "Placebo": r["refutation_checks"]["placebo_treatment_passed"],
                        "RCC": r["refutation_checks"]["random_common_cause_passed"],
                        "Confounders": ", ".join(r["external_context_controlled"]),
                        "Takeaway": r["business_takeaway"],
                    }
                    for r in m1_m2
                ]
            )
            fig_obs = go.Figure()
            fig_obs.add_trace(
                go.Scatter(
                    x=df_obs["Label"],
                    y=df_obs["Causal"],
                    error_y=dict(
                        type="data",
                        symmetric=False,
                        array=(df_obs["CI High"] - df_obs["Causal"]).tolist(),
                        arrayminus=(df_obs["Causal"] - df_obs["CI Low"]).tolist(),
                    ),
                    mode="markers",
                    marker=dict(size=12, color="#2563eb"),
                    name="Causal Estimate (95% CI)",
                )
            )
            fig_obs.add_trace(
                go.Scatter(
                    x=df_obs["Label"],
                    y=df_obs["Naive"],
                    mode="markers",
                    marker=dict(size=10, symbol="diamond", color="#64748b"),
                    name="Naive Estimate",
                )
            )
            fig_obs.add_hline(y=0, line_dash="dash", line_color="#94a3b8")
            fig_obs.update_layout(title="M1–M2 Observational Causal vs. Naive Estimates (95% CI)", height=360)
            st.plotly_chart(fig_obs, use_container_width=True)
            st.dataframe(df_obs, use_container_width=True, hide_index=True)
        else:
            st.info("No validated M1–M2 records loaded.")

    # ------------------------------------------------------------------
    # TAB 3: Time-Series & Regime Detection (M3–M4)
    # ------------------------------------------------------------------
    with tabs[2]:
        st.subheader("Time-Series Regime Shifts & Quasi-Experimental DiD (Modules M3–M4)")
        m3_m4 = [r for r in valid_records if r["module"] in {"M3", "M4"}]
        if m3_m4:
            for r in m3_m4:
                sg = r["statistical_guardrail"]
                rc = r["refutation_checks"]
                with st.container(border=True):
                    st.markdown(f"**{r['module']} — {r['segment']}** (`{r['method']}`)")
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Causal Estimate", f"{r['causal_estimate']:+.3f}", f"vs {r['naive_estimate']:+.3f} naive")
                    c2.metric("95% CI", f"[{r['ci_95'][0]:+.3f}, {r['ci_95'][1]:+.3f}]")
                    c3.metric("FDR q-value", f"{sg['fdr_adjusted_q']:.4f}")
                    c4.metric(
                        "Refutations",
                        "PASS" if (rc["placebo_treatment_passed"] and rc["random_common_cause_passed"]) else "FAIL",
                    )
                    st.write(r["business_takeaway"])

        if not macro_df.empty:
            fig_ts = make_subplots(specs=[[{"secondary_y": True}]])
            fig_ts.add_trace(
                go.Bar(
                    x=macro_df["month_date"],
                    y=macro_df["monthly_order_volume"],
                    name="Monthly Order Volume",
                    marker_color="rgba(148, 163, 184, 0.45)",
                ),
                secondary_y=False,
            )
            fig_ts.add_trace(
                go.Scatter(
                    x=macro_df["month_date"],
                    y=macro_df["monthly_retention_rate"] * 100.0,
                    name="Monthly 90d Retention (%)",
                    line=dict(color="#1d4ed8", width=2.5),
                ),
                secondary_y=True,
            )
            fig_ts.update_yaxes(title_text="Order Volume", secondary_y=False)
            fig_ts.update_yaxes(title_text="Retention Rate (%)", secondary_y=True)
            fig_ts.update_layout(title="Monthly Order Volume & 90-Day Retention Trend (`mart_monthly_macro`)", height=340)
            st.plotly_chart(fig_ts, use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 4: Track 5 Uplift Modeling & CATE Explorer (M5)
    # ------------------------------------------------------------------
    with tabs[3]:
        st.subheader("Track 5 CausalForestDML — Segment CATE & Treatment Overlap Diagnostics")
        m5_records = [r for r in valid_records if r["module"] == "M5"]
        breakeven_cate = (
            roi_data["assumptions"]["breakeven_cate"]
            if roi_data and "assumptions" in roi_data
            else 12.0 / 180.0
        )

        if m5_records:
            df_m5 = pd.DataFrame(
                [
                    {
                        "Segment": r["segment"],
                        "Naive Estimate": r["naive_estimate"],
                        "Causal CATE": r["causal_estimate"],
                        "CI Low": r["ci_95"][0],
                        "CI High": r["ci_95"][1],
                        "p-value": r["statistical_guardrail"]["p_value"],
                        "FDR q-value": r["statistical_guardrail"]["fdr_adjusted_q"],
                        "Prob(>0)": r["statistical_guardrail"]["bayesian_prob_positive"],
                        "Placebo OK": r["refutation_checks"]["placebo_treatment_passed"],
                        "RCC OK": r["refutation_checks"]["random_common_cause_passed"],
                        "IPW Max SMD": r["refutation_checks"]["covariate_balance_max_smd"],
                        "Takeaway": r["business_takeaway"],
                    }
                    for r in m5_records
                ]
            ).sort_values("Causal CATE", ascending=True)

            fig_forest = go.Figure()
            fig_forest.add_trace(
                go.Scatter(
                    x=df_m5["Causal CATE"],
                    y=df_m5["Segment"],
                    error_x=dict(
                        type="data",
                        symmetric=False,
                        array=(df_m5["CI High"] - df_m5["Causal CATE"]).tolist(),
                        arrayminus=(df_m5["Causal CATE"] - df_m5["CI Low"]).tolist(),
                    ),
                    mode="markers",
                    marker=dict(size=12, color="#16a34a"),
                    name="CausalForestDML CATE (95% CI)",
                )
            )
            fig_forest.add_trace(
                go.Scatter(
                    x=df_m5["Naive Estimate"],
                    y=df_m5["Segment"],
                    mode="markers",
                    marker=dict(size=10, symbol="x", color="#64748b"),
                    name="Naive Difference-in-Means",
                )
            )
            fig_forest.add_vline(x=0.0, line_dash="dot", line_color="#64748b", annotation_text="Zero Effect")
            fig_forest.add_vline(
                x=breakeven_cate,
                line_dash="dash",
                line_color="#dc2626",
                annotation_text=f"ROI Break-Even ({breakeven_cate:.3f})",
            )
            fig_forest.update_layout(
                title="Segment-Level CATE Forest Plot vs. Naive Estimate & ROI Break-Even",
                xaxis_title="90-Day Retention Lift (Probability Points)",
                height=370,
            )
            st.plotly_chart(fig_forest, use_container_width=True)
            st.dataframe(df_m5, use_container_width=True, hide_index=True)

        if overlap_data:
            st.markdown("#### Treatment Overlap & Positivity Verification")
            hist = overlap_data["propensity_histogram"]
            fig_ov = go.Figure()
            fig_ov.add_bar(x=hist["bin_centers"], y=hist["control_counts"], name="Control (T=0)", opacity=0.65, marker_color="#64748b")
            fig_ov.add_bar(x=hist["bin_centers"], y=hist["treated_counts"], name="Treated (T=1)", opacity=0.65, marker_color="#2563eb")
            fig_ov.update_layout(
                title="Cross-Fitted Propensity Score Overlap P(T=1 | X, W)",
                barmode="overlay",
                xaxis_title="Estimated Propensity Score",
                yaxis_title="Order Count",
                height=320,
            )
            st.plotly_chart(fig_ov, use_container_width=True)
            st.dataframe(pd.DataFrame(overlap_data["segments"]), use_container_width=True, hide_index=True)
        else:
            st.info("Run `python run_poc.py` to populate live Track 5 overlap diagnostics.")

    # ------------------------------------------------------------------
    # TAB 5: ROI & Targeting Simulator (M5)
    # ------------------------------------------------------------------
    with tabs[4]:
        st.subheader("Track 5 ROI & Targeting Policy Simulator")
        if roi_data and roi_data.get("order_scores"):
            c_cost, c_val, c_cap = st.columns(3)
            cost_slider = c_cost.slider(
                "Intervention Unit Cost ($)",
                min_value=2.0,
                max_value=40.0,
                value=float(roi_data["assumptions"]["intervention_cost_usd"]),
                step=1.0,
            )
            val_slider = c_val.slider(
                "Retained Customer 90d Value ($)",
                min_value=50.0,
                max_value=400.0,
                value=float(roi_data["assumptions"]["retained_value_usd"]),
                step=10.0,
            )
            cap_slider = c_cap.slider(
                "Max Uplift Targeting Coverage (%)",
                min_value=10,
                max_value=100,
                value=100,
                step=5,
            )

            breakeven_live = cost_slider / val_slider
            st.caption(
                f"Live Break-Even CATE Threshold: **+{breakeven_live * 100:.2f} pp** "
                f"(`cost / retained_value = ${cost_slider:.0f} / ${val_slider:.0f}`)"
            )

            df_pol, df_seg_roi = _recompute_interactive_roi(
                roi_data["order_scores"],
                intervention_cost=cost_slider,
                retained_value=val_slider,
                max_coverage_pct=cap_slider,
            )

            fig_roi = px.bar(
                df_pol,
                x="Policy",
                y="Net ROI ($)",
                color="ROI (%)",
                text="Net ROI ($)",
                color_continuous_scale="RdYlGn",
                title="Targeting Policy Net ROI Comparison (USD)",
            )
            fig_roi.update_traces(texttemplate="$%{text:,.0f}", textposition="outside")
            fig_roi.update_layout(height=370)
            st.plotly_chart(fig_roi, use_container_width=True)

            st.markdown("#### Policy Comparison Table")
            st.dataframe(df_pol, use_container_width=True, hide_index=True)

            st.markdown("#### Segment-Level ROI Breakdown (Blanket vs. Uplift-Targeted)")
            st.dataframe(df_seg_roi, use_container_width=True, hide_index=True)
        else:
            st.info("Run `python run_poc.py` to generate `outputs/roi_comparison_m5.json` for interactive ROI simulation.")

    # ------------------------------------------------------------------
    # TAB 6: Grounded AI Copilot & 11-Key JSON Contract Audit
    # ------------------------------------------------------------------
    with tabs[5]:
        st.subheader("Track 6 Grounded AI Copilot & 11-Key JSON Contract Audit")

        macro_records = [
            {**row, "month_date": str(row["month_date"])[:10]}
            for row in macro_df.to_dict(orient="records")
        ] if not macro_df.empty else None

        provider_choice = st.selectbox(
            "Copilot Provider Mode (defaults to deterministic offline grounded mode)",
            options=["offline", "gemini", "openai"],
            index=["offline", "gemini", "openai"].index(
                copilot_cfg.provider if copilot_cfg.provider in {"offline", "gemini", "openai"} else "offline"
            ),
        )

        if valid_records:
            active_cfg = CopilotConfig(
                provider=provider_choice,
                gemini_api_key=copilot_cfg.gemini_api_key,
                gemini_model=copilot_cfg.gemini_model,
                openai_api_key=copilot_cfg.openai_api_key,
                openai_model=copilot_cfg.openai_model,
                allow_offline_fallback=True,
            )
            brief_res = generate_executive_brief(
                valid_records,
                roi_comparison=roi_data,
                macro_context=macro_records,
                config=active_cfg,
            )
            if brief_res.fallback_triggered:
                st.warning(
                    f"Provider `{brief_res.provider_requested}` unavailable ({brief_res.fallback_reason}); "
                    "served deterministic offline grounded brief."
                )
            else:
                st.success(
                    f"Generated grounded brief via `{brief_res.provider_used}` citing "
                    f"`{brief_res.cited_records_count}` schema-validated JSON records."
                )

            st.download_button(
                label="Download Executive Brief (.md)",
                data=brief_res.markdown_brief,
                file_name="causalpulse_executive_brief.md",
                mime="text/markdown",
            )
            with st.container(border=True):
                st.markdown(brief_res.markdown_brief)
        else:
            st.error("Cannot generate brief: no valid 11-key JSON findings available.")

        st.divider()
        st.markdown("#### Live 11-Key JSON Contract Audit")
        st.dataframe(pd.DataFrame(audit_rows), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    render_app()
