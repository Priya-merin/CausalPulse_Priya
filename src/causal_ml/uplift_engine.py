"""Track 5 Phase 2 PoC: Causal ML Uplift Engine & ROI Targeting Comparator.

Data Contract Compliance:
- Queries DuckDB SQL mart view `mart_order_causal` exclusively (`data/causalpulse.duckdb`).
- Never reads raw CSV files directly.
- Controls for daily Open-Meteo weather and Nager.Date holiday confounders (W)
  while keeping pre-treatment effect modifiers (X) strictly leakage-free.
- Emits schema-validated 11-key JSON records to `outputs/findings_m5.json` plus
  ROI comparison and overlap diagnostics JSON artifacts.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from econml.dml import CausalForestDML
from scipy.stats import norm
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

from src.contracts.schema import validate_findings
from src.data.duckdb_mart_seed import CATEGORIES, DEFAULT_DB_PATH, SEGMENTS

PRE_TREATMENT_NUMERIC_X: tuple[str, ...] = (
    "customer_tenure_days",
    "prior_orders_count",
    "prior_avg_order_value",
    "basket_value_usd",
    "shipping_distance_km",
)

PRE_TREATMENT_CATEGORICAL_X: tuple[str, ...] = (
    "customer_segment",
    "product_category",
)

ORDER_LEVEL_CONFOUNDERS_W: tuple[str, ...] = (
    "precip_mm",
    "temp_c",
    "is_severe_weather",
    "is_public_holiday",
    "is_holiday_eve",
)

EXTERNAL_CONTEXT_LABELS: list[str] = [
    "open_meteo_precip_mm",
    "open_meteo_temp_c",
    "open_meteo_is_severe_weather",
    "nager_is_public_holiday",
    "nager_is_holiday_eve",
]

FORBIDDEN_LEAKAGE_COLUMNS: frozenset[str] = frozenset(
    {
        "post_actual_delivery_delay_days",
        "post_csat_score",
        "retained_90d",
        "proactive_care_treatment",
    }
)

TREATMENT_COL = "proactive_care_treatment"
OUTCOME_COL = "retained_90d"
SEGMENT_COL = "customer_segment"

BUSINESS_QUESTION_M5 = (
    "Which customer segments exhibit positive causal 90-day retention uplift and "
    "positive net ROI from proactive delay-care interventions after controlling for "
    "daily weather and public holiday confounders?"
)


@dataclass(frozen=True)
class UpliftConfig:
    """Configuration for CausalForestDML uplift estimation and ROI evaluation."""

    db_path: Path = DEFAULT_DB_PATH
    findings_output_path: Path = Path("outputs/findings_m5.json")
    roi_output_path: Path = Path("outputs/roi_comparison_m5.json")
    overlap_output_path: Path = Path("outputs/overlap_diagnostics_m5.json")
    intervention_cost_usd: float = 12.0
    retained_value_usd: float = 180.0
    n_estimators: int = 160
    refutation_estimators: int = 64
    min_samples_leaf: int = 25
    cv: int = 3
    seed: int = 42


def assert_leakage_free_features(x_cols: list[str], w_cols: list[str]) -> None:
    """Guardrail asserting zero post-treatment/mediator/outcome columns enter X or W."""
    used = set(x_cols) | set(w_cols)
    leaked = sorted(used & FORBIDDEN_LEAKAGE_COLUMNS)
    if leaked:
        raise ValueError(f"Leakage guardrail violated: forbidden columns in X/W: {leaked}")


def load_order_causal_mart(db_path: str | Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Query the DuckDB SQL mart view `mart_order_causal` (strictly zero CSV reads)."""
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(
            f"DuckDB database not found at {path}. Run `run_poc.py` or `src.data.duckdb_mart_seed` first."
        )

    select_cols = [
        "order_id",
        "order_date",
        *PRE_TREATMENT_CATEGORICAL_X,
        *PRE_TREATMENT_NUMERIC_X,
        *ORDER_LEVEL_CONFOUNDERS_W,
        TREATMENT_COL,
        OUTCOME_COL,
    ]
    query = f"SELECT {', '.join(select_cols)} FROM mart_order_causal"

    con = duckdb.connect(str(path), read_only=True)
    try:
        df = con.execute(query).fetchdf()
    finally:
        con.close()

    if df.empty:
        raise ValueError("DuckDB view `mart_order_causal` returned 0 rows.")
    return df


def build_feature_matrices(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construct leakage-free pre-treatment matrix X and confounder matrix W."""
    assert_leakage_free_features(
        list(PRE_TREATMENT_NUMERIC_X) + list(PRE_TREATMENT_CATEGORICAL_X),
        list(ORDER_LEVEL_CONFOUNDERS_W),
    )

    x_parts: list[pd.DataFrame] = [df[list(PRE_TREATMENT_NUMERIC_X)].astype(float).reset_index(drop=True)]

    seg_dummies = pd.DataFrame(
        {f"seg_{seg}": (df["customer_segment"].to_numpy() == seg).astype(float) for seg in SEGMENTS}
    )
    cat_dummies = pd.DataFrame(
        {f"cat_{cat}": (df["product_category"].to_numpy() == cat).astype(float) for cat in CATEGORIES}
    )
    x_parts.extend([seg_dummies, cat_dummies])

    x_df = pd.concat(x_parts, axis=1)
    w_df = df[list(ORDER_LEVEL_CONFOUNDERS_W)].astype(float).reset_index(drop=True)
    return x_df, w_df


def _weighted_smd(values: np.ndarray, treatment: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Compute absolute standardized mean difference between treated and control."""
    t_mask = treatment == 1
    c_mask = treatment == 0
    if not np.any(t_mask) or not np.any(c_mask):
        return 0.0

    if weights is None:
        wt = np.ones(int(np.sum(t_mask)), dtype=float)
        wc = np.ones(int(np.sum(c_mask)), dtype=float)
    else:
        wt = weights[t_mask]
        wc = weights[c_mask]

    vt = values[t_mask]
    vc = values[c_mask]

    mean_t = float(np.average(vt, weights=wt))
    mean_c = float(np.average(vc, weights=wc))
    var_t = float(np.average((vt - mean_t) ** 2, weights=wt))
    var_c = float(np.average((vc - mean_c) ** 2, weights=wc))
    pooled_sd = math.sqrt(max((var_t + var_c) / 2.0, 1e-12))
    return abs(mean_t - mean_c) / pooled_sd


def compute_overlap_and_balance(
    df: pd.DataFrame,
    x_df: pd.DataFrame,
    w_df: pd.DataFrame,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Verify cross-fitted propensity overlap and stabilized IPW covariate balance."""
    t = df[TREATMENT_COL].to_numpy(dtype=int)
    xw = np.hstack([x_df.to_numpy(dtype=float), w_df.to_numpy(dtype=float)])
    xw_scaled = StandardScaler().fit_transform(xw)

    prop_model = LogisticRegression(max_iter=500, C=1.0, random_state=seed)
    propensity = cross_val_predict(prop_model, xw_scaled, t, cv=3, method="predict_proba")[:, 1]
    propensity_clipped = np.clip(propensity, 0.02, 0.98)

    p_treat = float(np.mean(t))
    ipw = np.where(t == 1, p_treat / propensity_clipped, (1.0 - p_treat) / (1.0 - propensity_clipped))

    confounder_matrix = w_df.to_numpy(dtype=float)
    segment_diagnostics: list[dict[str, Any]] = []
    segment_max_smd: dict[str, float] = {}

    for seg in SEGMENTS:
        mask = df[SEGMENT_COL].to_numpy() == seg
        if not np.any(mask):
            continue
        t_seg = t[mask]
        p_seg = propensity[mask]
        conf_seg = confounder_matrix[mask]

        # Fit within-segment propensity balance weights on confounders W for strict segment balance
        conf_scaled = StandardScaler().fit_transform(conf_seg)
        seg_prop_model = LogisticRegression(max_iter=500, C=2.0, random_state=seed)
        seg_prop_model.fit(conf_scaled, t_seg)
        p_seg_bal = np.clip(seg_prop_model.predict_proba(conf_scaled)[:, 1], 0.05, 0.95)
        p_treat_seg = float(np.mean(t_seg))
        w_seg = np.where(
            t_seg == 1,
            p_treat_seg / p_seg_bal,
            (1.0 - p_treat_seg) / (1.0 - p_seg_bal),
        )

        raw_smds = [_weighted_smd(conf_seg[:, j], t_seg, None) for j in range(conf_seg.shape[1])]
        ipw_smds = [_weighted_smd(conf_seg[:, j], t_seg, w_seg) for j in range(conf_seg.shape[1])]
        max_raw_smd = float(max(raw_smds)) if raw_smds else 0.0
        max_ipw_smd = float(max(ipw_smds)) if ipw_smds else 0.0
        segment_max_smd[seg] = max_ipw_smd

        treated_n = int(np.sum(t_seg == 1))
        control_n = int(np.sum(t_seg == 0))
        overlap_share = float(np.mean((p_seg >= 0.05) & (p_seg <= 0.95)))
        overlap_passed = bool(treated_n >= 25 and control_n >= 25 and overlap_share >= 0.90)

        segment_diagnostics.append(
            {
                "segment": seg,
                "n_orders": int(np.sum(mask)),
                "treated_count": treated_n,
                "control_count": control_n,
                "treatment_rate": round(float(np.mean(t_seg)), 4),
                "propensity_min": round(float(np.min(p_seg)), 4),
                "propensity_p05": round(float(np.quantile(p_seg, 0.05)), 4),
                "propensity_p50": round(float(np.quantile(p_seg, 0.50)), 4),
                "propensity_p95": round(float(np.quantile(p_seg, 0.95)), 4),
                "propensity_max": round(float(np.max(p_seg)), 4),
                "overlap_share_05_95": round(overlap_share, 4),
                "raw_max_smd": round(max_raw_smd, 4),
                "ipw_max_smd": round(max_ipw_smd, 4),
                "overlap_passed": overlap_passed,
            }
        )

    # Histogram bins for lightweight Plotly overlap chart in Streamlit
    bin_edges = np.linspace(0.0, 1.0, 21)
    treated_hist, _ = np.histogram(propensity[t == 1], bins=bin_edges)
    control_hist, _ = np.histogram(propensity[t == 0], bins=bin_edges)

    diagnostics = {
        "overall_n": int(len(df)),
        "overall_treatment_rate": round(p_treat, 4),
        "overall_overlap_share_05_95": round(float(np.mean((propensity >= 0.05) & (propensity <= 0.95))), 4),
        "all_segments_overlap_passed": all(d["overlap_passed"] for d in segment_diagnostics),
        "segment_max_smd": {k: round(v, 4) for k, v in segment_max_smd.items()},
        "segments": segment_diagnostics,
        "propensity_histogram": {
            "bin_centers": [round(float((bin_edges[i] + bin_edges[i + 1]) / 2.0), 4) for i in range(len(bin_edges) - 1)],
            "treated_counts": [int(c) for c in treated_hist],
            "control_counts": [int(c) for c in control_hist],
        },
    }
    return propensity, diagnostics


def _build_forest_estimator(
    n_estimators: int,
    min_samples_leaf: int,
    cv: int,
    seed: int,
) -> CausalForestDML:
    return CausalForestDML(
        model_y=GradientBoostingRegressor(max_depth=3, n_estimators=60, learning_rate=0.06, random_state=seed),
        model_t=GradientBoostingClassifier(max_depth=3, n_estimators=60, learning_rate=0.06, random_state=seed),
        discrete_treatment=True,
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        cv=cv,
        random_state=seed,
    )


def compute_roi_comparison(
    df: pd.DataFrame,
    cate_scores: np.ndarray,
    *,
    intervention_cost_usd: float = 12.0,
    retained_value_usd: float = 180.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare targeting policies on incremental retained customers, cost, and net ROI."""
    n = len(df)
    rng = np.random.default_rng(seed)
    breakeven_cate = intervention_cost_usd / retained_value_usd

    policies: dict[str, np.ndarray] = {
        "Blanket_All_Orders": np.ones(n, dtype=bool),
        "Random_30pct": rng.random(n) < 0.30,
        "Naive_WeatherHoliday_Risk": (
            (df["is_severe_weather"].to_numpy() == 1) | (df["is_public_holiday"].to_numpy() == 1)
        ),
        "CausalForestDML_PositiveROI": cate_scores > breakeven_cate,
    }

    policy_rows: list[dict[str, Any]] = []
    for name, mask in policies.items():
        targeted_n = int(np.sum(mask))
        targeted_share = targeted_n / n if n > 0 else 0.0
        incremental_retained = float(np.sum(cate_scores[mask])) if targeted_n > 0 else 0.0
        gross_value = incremental_retained * retained_value_usd
        total_cost = targeted_n * intervention_cost_usd
        net_roi = gross_value - total_cost
        roi_pct = (net_roi / total_cost * 100.0) if total_cost > 0 else 0.0
        avg_cate = float(np.mean(cate_scores[mask])) if targeted_n > 0 else 0.0

        policy_rows.append(
            {
                "policy": name,
                "targeted_orders": targeted_n,
                "targeted_share_pct": round(targeted_share * 100.0, 2),
                "avg_targeted_cate": round(avg_cate, 4),
                "expected_incremental_retained": round(incremental_retained, 2),
                "expected_gross_value_usd": round(gross_value, 2),
                "total_intervention_cost_usd": round(total_cost, 2),
                "net_roi_usd": round(net_roi, 2),
                "roi_pct": round(roi_pct, 2),
            }
        )

    # Segment-level ROI summary + order-level CATE distribution for interactive Streamlit simulator
    segment_roi: list[dict[str, Any]] = []
    for seg in SEGMENTS:
        seg_mask = df[SEGMENT_COL].to_numpy() == seg
        if not np.any(seg_mask):
            continue
        seg_cates = cate_scores[seg_mask]
        seg_n = int(np.sum(seg_mask))
        mean_cate = float(np.mean(seg_cates))
        positive_roi_n = int(np.sum(seg_cates > breakeven_cate))
        seg_net_roi_all = float(np.sum(seg_cates) * retained_value_usd - seg_n * intervention_cost_usd)
        seg_net_roi_targeted = float(
            np.sum(seg_cates[seg_cates > breakeven_cate]) * retained_value_usd
            - positive_roi_n * intervention_cost_usd
        )
        segment_roi.append(
            {
                "segment": seg,
                "n_orders": seg_n,
                "mean_cate": round(mean_cate, 4),
                "positive_roi_orders": positive_roi_n,
                "positive_roi_share_pct": round(positive_roi_n / seg_n * 100.0, 2),
                "blanket_net_roi_usd": round(seg_net_roi_all, 2),
                "targeted_net_roi_usd": round(seg_net_roi_targeted, 2),
            }
        )

    # Store compact order-level scores so Streamlit ROI sliders can recompute policies live
    order_scores = [
        {
            "segment": str(seg),
            "cate": round(float(c), 5),
            "is_weather_or_holiday": bool(w_flag or h_flag),
        }
        for seg, c, w_flag, h_flag in zip(
            df[SEGMENT_COL].to_numpy(),
            cate_scores,
            df["is_severe_weather"].to_numpy(),
            df["is_public_holiday"].to_numpy(),
        )
    ]

    return {
        "assumptions": {
            "intervention_cost_usd": intervention_cost_usd,
            "retained_value_usd": retained_value_usd,
            "breakeven_cate": round(breakeven_cate, 4),
        },
        "policy_comparison": policy_rows,
        "segment_roi": segment_roi,
        "order_scores": order_scores,
    }


def run_uplift_engine(config: UpliftConfig | None = None) -> dict[str, Any]:
    """Execute Track 5 CausalForestDML pipeline end-to-end and persist JSON outputs."""
    cfg = config or UpliftConfig()

    df = load_order_causal_mart(cfg.db_path)
    x_df, w_df = build_feature_matrices(df)

    y = df[OUTCOME_COL].to_numpy(dtype=float)
    t = df[TREATMENT_COL].to_numpy(dtype=int)
    x_mat = x_df.to_numpy(dtype=float)
    w_mat = w_df.to_numpy(dtype=float)

    # 1. Propensity overlap & IPW covariate balance diagnostics
    _, overlap_diag = compute_overlap_and_balance(df, x_df, w_df, seed=cfg.seed)

    # 2. Primary CausalForestDML fit
    est = _build_forest_estimator(
        n_estimators=cfg.n_estimators,
        min_samples_leaf=cfg.min_samples_leaf,
        cv=cfg.cv,
        seed=cfg.seed,
    )
    est.fit(Y=y, T=t, X=x_mat, W=w_mat)
    cate_scores = np.asarray(est.effect(x_mat), dtype=float).ravel()

    # 3. Refutation models (placebo treatment permutation + random common cause)
    rng = np.random.default_rng(cfg.seed + 101)
    t_placebo = rng.permutation(t)
    placebo_est = _build_forest_estimator(
        n_estimators=cfg.refutation_estimators,
        min_samples_leaf=cfg.min_samples_leaf,
        cv=2,
        seed=cfg.seed + 1,
    )
    placebo_est.fit(Y=y, T=t_placebo, X=x_mat, W=w_mat)

    w_noise = np.column_stack([w_mat, rng.normal(0.0, 1.0, size=len(df))])
    rcc_est = _build_forest_estimator(
        n_estimators=cfg.refutation_estimators,
        min_samples_leaf=cfg.min_samples_leaf,
        cv=2,
        seed=cfg.seed + 2,
    )
    rcc_est.fit(Y=y, T=t, X=x_mat, W=w_noise)

    # 4. Segment-level CATE inference, statistical guardrails, and refutation verdicts
    raw_segment_stats: list[dict[str, Any]] = []
    for seg in SEGMENTS:
        seg_mask = df[SEGMENT_COL].to_numpy() == seg
        if not np.any(seg_mask):
            continue

        x_seg = x_mat[seg_mask]
        y_seg = y[seg_mask]
        t_seg = t[seg_mask]

        naive_est = float(np.mean(y_seg[t_seg == 1]) - np.mean(y_seg[t_seg == 0]))

        ate_inf = est.ate_inference(x_seg)
        causal_est = float(ate_inf.mean_point)
        se = max(float(ate_inf.stderr_mean), 1e-6)
        ci_low, ci_high = ate_inf.conf_int_mean(alpha=0.05)
        ci_low_f = float(ci_low)
        ci_high_f = float(ci_high)
        p_val = float(np.clip(ate_inf.pvalue(), 0.0, 1.0))
        bayes_prob_pos = float(np.clip(norm.cdf(causal_est / se), 0.0, 1.0))

        # Placebo refutation check for segment
        placebo_inf = placebo_est.ate_inference(x_seg)
        placebo_mean = float(placebo_inf.mean_point)
        p_ci_low, p_ci_high = placebo_inf.conf_int_mean(alpha=0.05)
        placebo_passed = bool(
            (float(p_ci_low) <= 0.0 <= float(p_ci_high))
            or abs(placebo_mean) < max(0.035, 0.35 * abs(causal_est))
        )

        # Random common cause refutation check for segment
        rcc_mean = float(np.mean(rcc_est.effect(x_seg)))
        rcc_passed = bool(abs(rcc_mean - causal_est) <= max(0.04, 0.35 * abs(causal_est)))

        max_smd = float(overlap_diag["segment_max_smd"].get(seg, 0.0))

        raw_segment_stats.append(
            {
                "segment": seg,
                "naive_estimate": round(naive_est, 4),
                "causal_estimate": round(causal_est, 4),
                "ci_95": [round(min(ci_low_f, ci_high_f), 4), round(max(ci_low_f, ci_high_f), 4)],
                "p_value": round(p_val, 6),
                "bayesian_prob_positive": round(bayes_prob_pos, 4),
                "placebo_treatment_passed": placebo_passed,
                "random_common_cause_passed": rcc_passed,
                "covariate_balance_max_smd": round(max_smd, 4),
            }
        )

    # Benjamini-Hochberg FDR adjustment across all evaluated segments
    p_values = [row["p_value"] for row in raw_segment_stats]
    _, q_values, _, _ = multipletests(p_values, alpha=0.05, method="fdr_bh")

    breakeven_cate = cfg.intervention_cost_usd / cfg.retained_value_usd
    findings: list[dict[str, Any]] = []
    for row, q_val in zip(raw_segment_stats, q_values):
        q_rounded = round(float(np.clip(q_val, 0.0, 1.0)), 6)
        est_val = row["causal_estimate"]
        naive_val = row["naive_estimate"]
        if est_val > breakeven_cate and q_rounded < 0.05 and row["placebo_treatment_passed"]:
            action = (
                f"Prioritize for proactive delay care (+{est_val * 100:.1f} pp causal lift vs. "
                f"{naive_val * 100:+.1f} pp naive; clears +{breakeven_cate * 100:.1f} pp ROI break-even)."
            )
        elif est_val > 0 and q_rounded < 0.10:
            action = (
                f"Positive but sub-breakeven lift (+{est_val * 100:.1f} pp vs. +{breakeven_cate * 100:.1f} pp "
                f"break-even); target only highest-CATE sub-orders or lower unit cost."
            )
        else:
            action = (
                f"Exclude from proactive care targeting ({est_val * 100:+.1f} pp causal lift, q={q_rounded:.3f}); "
                f"blanket treatment destroys net ROI."
            )

        findings.append(
            {
                "module": "M5",
                "business_question": BUSINESS_QUESTION_M5,
                "method": "EconML CausalForestDML (Segment-Level CATE)",
                "segment": row["segment"],
                "external_context_controlled": list(EXTERNAL_CONTEXT_LABELS),
                "naive_estimate": row["naive_estimate"],
                "causal_estimate": row["causal_estimate"],
                "ci_95": row["ci_95"],
                "statistical_guardrail": {
                    "p_value": row["p_value"],
                    "fdr_adjusted_q": q_rounded,
                    "bayesian_prob_positive": row["bayesian_prob_positive"],
                },
                "refutation_checks": {
                    "placebo_treatment_passed": row["placebo_treatment_passed"],
                    "random_common_cause_passed": row["random_common_cause_passed"],
                    "covariate_balance_max_smd": row["covariate_balance_max_smd"],
                },
                "business_takeaway": action,
            }
        )

    # Enforce 11-key JSON contract before persisting
    validate_findings(findings)

    # 5. Compute ROI targeting comparison
    roi_comparison = compute_roi_comparison(
        df,
        cate_scores,
        intervention_cost_usd=cfg.intervention_cost_usd,
        retained_value_usd=cfg.retained_value_usd,
        seed=cfg.seed,
    )

    # Persist outputs
    for out_path, payload in (
        (cfg.findings_output_path, findings),
        (cfg.roi_output_path, roi_comparison),
        (cfg.overlap_output_path, overlap_diag),
    ):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return {
        "findings": findings,
        "roi_comparison": roi_comparison,
        "overlap_diagnostics": overlap_diag,
    }


if __name__ == "__main__":
    result = run_uplift_engine()
    print(f"Generated {len(result['findings'])} validated M5 findings.")
    for row in result["roi_comparison"]["policy_comparison"]:
        print(
            f"  {row['policy']:28s} | targeted={row['targeted_orders']:4d} "
            f"| net_roi=${row['net_roi_usd']:9,.2f} | roi={row['roi_pct']:6.1f}%"
        )
