"""Deterministic DuckDB SQL mart bootstrapper for CausalPulse Tracks 5 & 6 PoC.

Upstream Data Contract:
- Analytical modules must NEVER read raw CSVs directly; they query DuckDB SQL
  mart views in `data/causalpulse.duckdb`.
- Daily weather (Open-Meteo) and public holidays (Nager.Date) are order-level
  confounders joined inside `mart_order_causal`.
- Monthly FRED macroeconomic series live strictly in `mart_monthly_macro` for
  time-series forecasting and executive context.

When upstream Tracks 1-4 supply `data/causalpulse.duckdb` with the same SQL mart
views, this seed module is skipped automatically unless `--rebuild-db` is used.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

DEFAULT_DB_PATH = Path("data/causalpulse.duckdb")

SEGMENTS: tuple[str, ...] = (
    "VIP_HighValue",
    "Growth_MidTier",
    "New_Shopper",
    "Price_Sensitive",
)

CATEGORIES: tuple[str, ...] = (
    "electronics",
    "home_living",
    "apparel",
    "beauty_health",
)

# Ground-truth heterogeneous treatment effect (retention probability lift) per segment
# used purely to synthesize realistic DuckDB tables when upstream DB is absent.
TRUE_SEGMENT_BASE_CATE: dict[str, float] = {
    "VIP_HighValue": 0.20,
    "Growth_MidTier": 0.135,
    "New_Shopper": 0.04,
    "Price_Sensitive": -0.035,
}


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def ensure_duckdb_marts(
    db_path: str | Path = DEFAULT_DB_PATH,
    *,
    n_orders: int = 6000,
    seed: int = 42,
    rebuild: bool = False,
) -> Path:
    """Create `data/causalpulse.duckdb` with SQL mart views if missing (or if rebuild=True).

    Returns the resolved Path to the DuckDB database file.
    """
    target = Path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.exists() and not rebuild:
        con = duckdb.connect(str(target), read_only=True)
        try:
            views = {
                row[0]
                for row in con.execute(
                    "SELECT table_name FROM information_schema.tables WHERE table_type = 'VIEW'"
                ).fetchall()
            }
            if {"mart_order_causal", "mart_monthly_macro"}.issubset(views):
                return target
        finally:
            con.close()

    if target.exists() and rebuild:
        target.unlink()

    rng = np.random.default_rng(seed)

    # 1. Daily external confounders: Open-Meteo weather + Nager.Date public holidays (2024-01-01 to 2025-12-31)
    dates = pd.date_range("2024-01-01", "2025-12-31", freq="D")
    n_days = len(dates)
    day_of_year = dates.day_of_year.to_numpy()
    temp_c = 16.0 + 11.0 * np.sin(2.0 * np.pi * (day_of_year - 105) / 365.25) + rng.normal(0.0, 3.2, n_days)
    rain_event = rng.binomial(1, 0.28, n_days)
    precip_mm = np.where(rain_event == 1, rng.gamma(shape=2.0, scale=9.5, size=n_days), 0.0)
    is_severe_weather = ((precip_mm >= 18.0) | (temp_c >= 31.0) | (temp_c <= 2.0)).astype(int)

    # Fixed major US/international holiday month-days (Nager.Date style)
    holiday_mmdd = {
        (1, 1),
        (1, 15),
        (2, 19),
        (5, 27),
        (7, 4),
        (9, 2),
        (11, 28),
        (11, 29),
        (12, 24),
        (12, 25),
        (12, 31),
    }
    is_public_holiday = np.array([1 if (d.month, d.day) in holiday_mmdd else 0 for d in dates], dtype=int)
    is_holiday_eve = np.roll(is_public_holiday, -1)
    is_holiday_eve[-1] = 0

    weather_df = pd.DataFrame(
        {
            "order_date": dates.date,
            "precip_mm": np.round(precip_mm, 2),
            "temp_c": np.round(temp_c, 2),
            "is_severe_weather": is_severe_weather,
        }
    )

    holidays_df = pd.DataFrame(
        {
            "order_date": dates.date,
            "is_public_holiday": is_public_holiday,
            "is_holiday_eve": is_holiday_eve,
        }
    )

    # 2. Order-level e-commerce data with pre-treatment covariates X, confounders W, treatment T, outcome Y
    order_dates = rng.choice(dates, size=n_orders)
    order_date_series = pd.to_datetime(order_dates).date

    segment_probs = [0.22, 0.30, 0.23, 0.25]
    segments = rng.choice(SEGMENTS, size=n_orders, p=segment_probs)
    categories = rng.choice(CATEGORIES, size=n_orders, p=[0.28, 0.26, 0.24, 0.22])

    # Segment-conditioned realistic pre-treatment features (strictly leakage-free)
    seg_tenure_mean = {
        "VIP_HighValue": 540.0,
        "Growth_MidTier": 260.0,
        "New_Shopper": 35.0,
        "Price_Sensitive": 190.0,
    }
    seg_orders_mean = {
        "VIP_HighValue": 11.0,
        "Growth_MidTier": 5.0,
        "New_Shopper": 1.2,
        "Price_Sensitive": 3.5,
    }
    seg_aov_mean = {
        "VIP_HighValue": 185.0,
        "Growth_MidTier": 105.0,
        "New_Shopper": 72.0,
        "Price_Sensitive": 58.0,
    }

    customer_tenure_days = np.array(
        [max(1.0, rng.normal(seg_tenure_mean[s], seg_tenure_mean[s] * 0.30)) for s in segments]
    )
    prior_orders_count = np.array(
        [max(0, int(round(rng.normal(seg_orders_mean[s], max(1.0, seg_orders_mean[s] * 0.35))))) for s in segments]
    )
    prior_avg_order_value = np.array(
        [max(15.0, rng.normal(seg_aov_mean[s], seg_aov_mean[s] * 0.25)) for s in segments]
    )
    basket_value_usd = np.clip(prior_avg_order_value * rng.uniform(0.70, 1.35, n_orders), 18.0, 650.0)
    shipping_distance_km = np.clip(rng.gamma(shape=2.4, scale=220.0, size=n_orders), 15.0, 2400.0)

    orders_df = pd.DataFrame(
        {
            "order_id": [f"ORD-{i + 1:06d}" for i in range(n_orders)],
            "order_date": order_date_series,
            "customer_segment": segments,
            "product_category": categories,
            "customer_tenure_days": np.round(customer_tenure_days, 1),
            "prior_orders_count": prior_orders_count,
            "prior_avg_order_value": np.round(prior_avg_order_value, 2),
            "basket_value_usd": np.round(basket_value_usd, 2),
            "shipping_distance_km": np.round(shipping_distance_km, 1),
        }
    )

    # Merge daily confounders purely for generating realistic observational treatment & outcome
    merged = orders_df.merge(weather_df, on="order_date", how="left").merge(holidays_df, on="order_date", how="left")

    # Confounded treatment assignment (proactive care triggered more often in severe weather,
    # public holidays, long shipping distances, and higher basket values), bounded for positivity
    logit_t = (
        -0.95
        + 1.15 * merged["is_severe_weather"].to_numpy()
        + 0.85 * merged["is_public_holiday"].to_numpy()
        + 0.35 * merged["is_holiday_eve"].to_numpy()
        + 0.012 * merged["precip_mm"].to_numpy()
        + 0.00045 * (merged["shipping_distance_km"].to_numpy() - 500.0)
        + 0.0022 * (merged["basket_value_usd"].to_numpy() - 100.0)
    )
    true_propensity = np.clip(_sigmoid(logit_t), 0.12, 0.88)
    proactive_care_treatment = rng.binomial(1, true_propensity)

    # True heterogeneous CATE: segment effect + modest continuous basket/distance modulation
    base_cate = np.array([TRUE_SEGMENT_BASE_CATE[s] for s in merged["customer_segment"]])
    basket_mod = 0.025 * np.tanh((merged["basket_value_usd"].to_numpy() - 110.0) / 80.0)
    dist_mod = 0.015 * np.tanh((merged["shipping_distance_km"].to_numpy() - 550.0) / 400.0)
    true_cate = base_cate + basket_mod + dist_mod

    # Baseline retention probability heavily confounded negatively by severe weather & holiday congestion
    seg_baseline_ret = {
        "VIP_HighValue": 0.62,
        "Growth_MidTier": 0.48,
        "New_Shopper": 0.34,
        "Price_Sensitive": 0.42,
    }
    baseline_prob = np.array([seg_baseline_ret[s] for s in merged["customer_segment"]])
    weather_holiday_penalty = (
        -0.22 * merged["is_severe_weather"].to_numpy()
        - 0.16 * merged["is_public_holiday"].to_numpy()
        - 0.06 * merged["is_holiday_eve"].to_numpy()
        - 0.003 * merged["precip_mm"].to_numpy()
        - 0.00005 * (merged["shipping_distance_km"].to_numpy() - 500.0)
    )
    retention_prob = np.clip(baseline_prob + weather_holiday_penalty + proactive_care_treatment * true_cate, 0.03, 0.97)
    retained_90d = rng.binomial(1, retention_prob)

    # Post-treatment / mediator columns explicitly kept separate to test leakage guards
    post_actual_delivery_delay_days = np.clip(
        rng.normal(
            loc=1.2
            + 2.8 * merged["is_severe_weather"].to_numpy()
            + 1.9 * merged["is_public_holiday"].to_numpy()
            - 1.4 * proactive_care_treatment,
            scale=1.1,
        ),
        0.0,
        14.0,
    )
    post_csat_score = np.clip(
        np.round(
            4.2 - 0.35 * post_actual_delivery_delay_days + 0.45 * retained_90d + rng.normal(0.0, 0.5, n_orders),
            2,
        ),
        1.0,
        5.0,
    )

    orders_df["proactive_care_treatment"] = proactive_care_treatment.astype(int)
    orders_df["retained_90d"] = retained_90d.astype(int)
    orders_df["post_actual_delivery_delay_days"] = np.round(post_actual_delivery_delay_days, 2)
    orders_df["post_csat_score"] = post_csat_score

    # 3. Monthly FRED macroeconomic indicators (strictly reserved for forecasting & executive context)
    months = pd.date_range("2024-01-01", "2025-12-01", freq="MS")
    n_months = len(months)
    t_idx = np.arange(n_months, dtype=float)
    macro_df = pd.DataFrame(
        {
            "month_date": months.date,
            "fred_cpi_yoy_pct": np.round(3.4 - 0.045 * t_idx + 0.18 * np.sin(t_idx / 3.0) + rng.normal(0, 0.08, n_months), 2),
            "fred_unemployment_pct": np.round(3.8 + 0.02 * t_idx + 0.12 * np.cos(t_idx / 4.0) + rng.normal(0, 0.05, n_months), 2),
            "fred_retail_sales_index": np.round(104.0 + 0.45 * t_idx + 1.8 * np.sin(2 * np.pi * t_idx / 12.0) + rng.normal(0, 0.5, n_months), 2),
            "fred_consumer_sentiment": np.round(71.0 + 0.25 * t_idx - 1.5 * np.cos(2 * np.pi * t_idx / 12.0) + rng.normal(0, 0.9, n_months), 2),
        }
    )

    # Persist into DuckDB and expose canonical SQL mart views
    con = duckdb.connect(str(target))
    try:
        con.register("df_orders", orders_df)
        con.register("df_weather", weather_df)
        con.register("df_holidays", holidays_df)
        con.register("df_macro", macro_df)

        con.execute("CREATE OR REPLACE TABLE raw_orders AS SELECT * FROM df_orders")
        con.execute("CREATE OR REPLACE TABLE ext_weather_daily AS SELECT * FROM df_weather")
        con.execute("CREATE OR REPLACE TABLE ext_holidays_daily AS SELECT * FROM df_holidays")
        con.execute("CREATE OR REPLACE TABLE ext_macro_monthly AS SELECT * FROM df_macro")

        con.execute(
            """
            CREATE OR REPLACE VIEW mart_order_causal AS
            SELECT
                o.order_id,
                o.order_date,
                o.customer_segment,
                o.product_category,
                o.customer_tenure_days,
                o.prior_orders_count,
                o.prior_avg_order_value,
                o.basket_value_usd,
                o.shipping_distance_km,
                w.precip_mm,
                w.temp_c,
                w.is_severe_weather,
                h.is_public_holiday,
                h.is_holiday_eve,
                o.proactive_care_treatment,
                o.retained_90d,
                o.post_actual_delivery_delay_days,
                o.post_csat_score
            FROM raw_orders o
            INNER JOIN ext_weather_daily w ON o.order_date = w.order_date
            INNER JOIN ext_holidays_daily h ON o.order_date = h.order_date
            """
        )

        con.execute(
            """
            CREATE OR REPLACE VIEW mart_monthly_macro AS
            WITH monthly_orders AS (
                SELECT
                    DATE_TRUNC('month', order_date)::DATE AS month_date,
                    COUNT(*) AS monthly_order_volume,
                    AVG(retained_90d) AS monthly_retention_rate,
                    AVG(basket_value_usd) AS monthly_avg_basket_usd,
                    AVG(proactive_care_treatment) AS monthly_treatment_rate
                FROM raw_orders
                GROUP BY 1
            )
            SELECT
                m.month_date,
                m.fred_cpi_yoy_pct,
                m.fred_unemployment_pct,
                m.fred_retail_sales_index,
                m.fred_consumer_sentiment,
                COALESCE(o.monthly_order_volume, 0) AS monthly_order_volume,
                COALESCE(o.monthly_retention_rate, 0.0) AS monthly_retention_rate,
                COALESCE(o.monthly_avg_basket_usd, 0.0) AS monthly_avg_basket_usd,
                COALESCE(o.monthly_treatment_rate, 0.0) AS monthly_treatment_rate
            FROM ext_macro_monthly m
            LEFT JOIN monthly_orders o ON m.month_date = o.month_date
            ORDER BY m.month_date
            """
        )
    finally:
        con.close()

    return target


if __name__ == "__main__":
    out_path = ensure_duckdb_marts(rebuild=True)
    print(f"Seeded DuckDB SQL mart views at: {out_path}")
