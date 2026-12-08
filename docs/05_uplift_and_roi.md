# Track 5 Phase 1: Uplift Feature Design, Overlap Verification & ROI Equation

## 1. Upstream Data Contract
All Track 5 analyses strictly query the DuckDB SQL mart view `mart_order_causal` inside `data/causalpulse.duckdb`. Raw CSV files are never read inside analytical code.

- **Order-level confounders ($W$)**: Daily weather features from Open-Meteo (`precip_mm`, `temp_c`, `is_severe_weather`) and daily public holiday indicators from Nager.Date (`is_public_holiday`, `is_holiday_eve`).
- **Monthly macroeconomic series (excluded from $W$)**: FRED monthly series (`fred_cpi_yoy_pct`, `fred_unemployment_pct`, `fred_retail_sales_index`, `fred_consumer_sentiment`) live exclusively in `mart_monthly_macro` for time-series forecasting and executive context—not as order-level causal confounders.

---

## 2. Leakage-Free Pre-Treatment Feature Selection ($X$)

We estimate Conditional Average Treatment Effects (CATE) of **Proactive Delay-Care Intervention** ($T \in \{0, 1\}$) on **90-Day Customer Retention** ($Y \in \{0, 1\}$) using `econml.dml.CausalForestDML`.

### Included Pre-Treatment Effect Modifiers ($X$)
All features in $X$ are observed strictly **before** the intervention decision is triggered:

| Feature | Type | Business Rationale |
|---|---|---|
| `customer_tenure_days` | Numeric | Distinguishes loyal multi-year customers from newly acquired shoppers |
| `prior_orders_count` | Numeric | Baseline purchase habit strength |
| `prior_avg_order_value` | Numeric | Historical customer value tier |
| `basket_value_usd` | Numeric | Current order stakes and sensitivity to delivery friction |
| `shipping_distance_km` | Numeric | Baseline logistics exposure known at checkout |
| `customer_segment` | Categorical (OHE) | Primary decision granularity (`VIP_HighValue`, `Growth_MidTier`, `New_Shopper`, `Price_Sensitive`) |
| `product_category` | Categorical (OHE) | Category-level urgency and churn sensitivity (`electronics`, `home_living`, `apparel`, `beauty_health`) |

### Included Order-Level Confounders ($W$)
Controlled via orthogonalization inside Double Machine Learning (`model_y` and `model_t`):
- `precip_mm` (Open-Meteo daily rainfall in mm)
- `temp_c` (Open-Meteo daily mean temperature in °C)
- `is_severe_weather` (Open-Meteo severe precipitation/temperature flag)
- `is_public_holiday` (Nager.Date public holiday flag)
- `is_holiday_eve` (Nager.Date pre-holiday congestion flag)

### Explicitly Excluded Leakage / Post-Treatment Variables
`uplift_engine.py` programmatically asserts that none of the following post-treatment or mediator columns enter $X$ or $W$:
- `post_actual_delivery_delay_days` (affected directly by treatment $T$ — mediator leakage)
- `post_csat_score` (measured after delivery and retention behavior — collider/outcome leakage)
- `retained_90d` (target outcome $Y$)
- `proactive_care_treatment` (treatment indicator $T$)

---

## 3. Treatment Overlap & Positivity Protocol

Causal identification of $\tau(x) = \mathbb{E}[Y(1) - Y(0) \mid X = x]$ requires positivity: $0 < P(T = 1 \mid X = x, W = w) < 1$ across every evaluated segment.

Before interpreting `CausalForestDML` CATE estimates, `src/causal_ml/uplift_engine.py` computes cross-fitted propensity scores $\hat{e}(x_i, w_i)$ via logistic regression over $[X, W]$ and verifies per segment:
1. **Minimum support**: At least 25 treated orders and 25 control orders per segment.
2. **Common support share**: At least 90% of segment observations fall inside the safe overlap region $\hat{e}(x, w) \in [0.05, 0.95]$.
3. **Covariate balance guardrail**: Stabilized inverse-propensity-weighted (IPW) Maximum Standardized Mean Difference (`covariate_balance_max_smd`) across confounders $W$ is recorded in `refutation_checks` (target threshold `< 0.10`).

---

## 4. Intervention Cost vs. Retained Value ROI Equation

Let:
- $\widehat{\tau}(x_i)$ be the estimated individual CATE (incremental 90-day retention probability lift) for order $i$,
- $V_{\text{retained}}$ be the expected incremental 90-day contribution margin of a retained customer (PoC default: **\$180.00**),
- $C_{\text{intervention}}$ be the fully loaded unit cost of proactive delay care (PoC default: **\$12.00** per treated order).

### Break-Even Uplift Threshold
Treating order $i$ is expected to be net-ROI positive if and only if:

$$\widehat{\tau}(x_i) \cdot V_{\text{retained}} > C_{\text{intervention}} \iff \widehat{\tau}(x_i) > \tau^* = \frac{C_{\text{intervention}}}{V_{\text{retained}}}$$

At PoC defaults (\$12 cost / \$180 retained value), the break-even uplift threshold is $\tau^* = 0.0667$ (**+6.67 percentage points**).

### Policy-Level Net ROI & ROI %
For any targeting policy selecting subset $\mathcal{S} \subseteq \{1, \dots, N\}$ of orders:

$$\text{Incremental Retained Customers}(\mathcal{S}) = \sum_{i \in \mathcal{S}} \widehat{\tau}(x_i)$$

$$\text{Expected Gross Value}(\mathcal{S}) = V_{\text{retained}} \sum_{i \in \mathcal{S}} \widehat{\tau}(x_i), \qquad \text{Total Cost}(\mathcal{S}) = |\mathcal{S}| \cdot C_{\text{intervention}}$$

$$\text{Net ROI}(\mathcal{S}) = \text{Expected Gross Value}(\mathcal{S}) - \text{Total Cost}(\mathcal{S})$$

$$\text{ROI \%}(\mathcal{S}) = \frac{\text{Net ROI}(\mathcal{S})}{\text{Total Cost}(\mathcal{S})} \times 100$$

`src/causal_ml/uplift_engine.py` benchmarks four policies side-by-side:
1. **Blanket_All_Orders** (treat 100% of orders)
2. **Random_30pct** (treat 30% uniformly at random)
3. **Naive_WeatherHoliday_Risk** (treat all orders occurring on severe weather or holiday days)
4. **CausalForestDML_PositiveROI** (treat only orders with $\widehat{\tau}(x_i) > \tau^*$)

---

## 5. Full Capstone Extension Roadmap (Post-PoC)
Planned follow-on enhancements beyond the Phase 2 PoC:
- Side-by-side `LinearDML` benchmark vs. `CausalForestDML`
- TreeSHAP feature interaction explanations on individual CATE scores
- Four-quadrant uplift segmentation (Persuadables, Sure Things, Lost Causes, Sleeping Dogs)
- Out-of-sample Qini / AUUC uplift curve evaluation
- Multi-constraint ROI budget optimizer across channels
