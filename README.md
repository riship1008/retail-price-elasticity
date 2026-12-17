# Retail Price Elasticity & Brand Substitution

**When a wholesale price goes up, how much do retailers cut their orders, do they stockpile first, and do they switch to rival brands?**
A quasi-experimental read on **1,170 statewide wholesale price increases** in Iowa's state-run liquor distribution system (34.0M transactions, 2012–2026).

`BigQuery SQL` · `Python (pandas, pyfixest PPML, statsmodels, SciPy)` · `Streamlit` · `pytest`

---

## TL;DR

- **Retailers' wholesale orders barely respond to price.** A typical +9.0% price increase changes steady-state orders by just **-3.3%**, an elasticity of **-0.41** (95% CI -1.04 to +0.23). Value-tier SKUs are the least sensitive (-0.09); Mid-tier (-1.10) and Whiskey (-1.14) are the only family- or tier-level estimates whose 95% CI excludes zero.
- **No stockpiling, no brand switching.** Orders in the two weeks before a hike move +0.1% (95% CI -3.9% to +4.2%). Flat-price rival brands in the same category *lose* volume too (cross elasticity **-0.60**, 95% CI -1.07 to -0.13). 90% of hikes arrive in same-category price-list waves, and buyers trim the whole category instead of switching brands.
- **Recommendation: raise prices about 10% in 4 segments with decision-grade evidence** (Vodka · Value, Liqueur · Mid, Tequila · Value, Tequila · Mid). Simulated expected gross-profit lift is **$8.3M/year** (95% interval $5.1M to $11.6M; P(lift > 0) = 100%). The other segments hold, or need a test first. *(Dollar figures are SIMULATED; see [Limitations](#limitations).)*

### Recommended repricing (SIMULATED)

| Segment | Action | Own-price elasticity (shrunk) | Shocks | E[GP lift] at +10% / yr | 95% interval | P(lift > 0) |
|---|---|---|---|---|---|---|
| Vodka · Value | **Raise price (high confidence)** | +0.32 ± 0.49 | 84 | $3.1M | $1.3M to $5.0M | 100% |
| Liqueur · Mid | **Raise price (high confidence)** | +0.37 ± 0.85 | 79 | $2.4M | $681K to $4.2M | 100% |
| Tequila · Value | **Raise price (high confidence)** | -0.61 ± 0.57 | 104 | $1.7M | $564K to $2.9M | 100% |
| Tequila · Mid | **Raise price (high confidence)** | -0.84 ± 1.20 | 50 | $1.1M | -$360K to $2.7M | 92% |
| Gin · Value | **Test discount** | -0.35 ± 0.98 | 36 | -$106K | -$381K to $191K | 23% |
| Whiskey · Mid | **Test discount** | -1.22 ± 0.91 | 108 | -$1.5M | -$5.7M to $2.8M | 24% |
| Whiskey · Premium | **Test discount** | +0.07 ± 1.22 | 76 | -$2.8M | -$7.0M to $1.8M | 11% |
| Vodka · Premium | **Hold price** | -2.35 ± 0.74 | 34 | $551K | -$1.8M to $3.1M | 66% |
| Rum · Value | **Hold price** | +0.34 ± 0.71 | 64 | $199K | -$886K to $1.4M | 62% |

<sub>12 other segments are **Hold (insufficient evidence)**: fewer than 30 shocks or a failed pre-trend test. "Test discount" segments come out ahead on a price *cut* only because their category shrinks after hikes. That pattern was estimated from increases only, so it needs an experiment before anyone acts on it. Margin = Iowa's statutory 1.5× markup (33.4% of the wholesale price). Expected profit keeps rising up to the +20% ceiling of the tested range, because demand is inelastic. +10% is the in-support scenario (observed shocks average +9.0%).</sub>

![Event study](assets/hero_event_study.png)

**Dashboard:** `make app` runs the 4-view Streamlit app: event-study explorer, elasticity forest plot, substitution breakdown and live Monte Carlo profit simulator.

---

## 1 · The question
In pricing, raising one SKU's price rarely affects that SKU alone. Buyers may **forward-buy before the hike**, **cut orders afterwards**, or **move volume to competing brands**. Pricing teams rarely get clean A/B tests for list prices, because of catalog rules, supplier pass-throughs and spillovers onto other SKUs. This project estimates the causal effect from natural experiments instead.

**Why Iowa is a good natural experiment.** The Iowa Alcoholic Beverages Division is the state's monopoly wholesaler. It sets **one statewide price per SKU** and changes it on **discrete list dates** (cost changes cluster on the 1st of the month: [`01_explore_schema`](reports/bigquery_outputs/01_explore_schema__price_change_day_of_month.csv)). Its retail price is a fixed **1.5× markup** on cost (exact on 99.98% of rows since 2017). No store can negotiate, so store-level price endogeneity is ruled out.

> **Scope.** These are **B2B wholesale orders** that 3,431 Iowa retail stores placed with the state distributor. They are not consumer checkout scans. Elasticities describe how *retail buyers* re-order, which is the relevant demand for a distributor, a marketplace or a supplier.

## 2 · Data and pipeline
`bigquery-public-data.iowa_liquor_sales.sales`: 34,016,839 order lines, 2012-01-03 to 2026-04-30. The analysis uses 23,308,845 lines from 2017 on.

| Layer | File | What it does |
|---|---|---|
| Explore | [`sql/01_explore_schema.sql`](sql/01_explore_schema.sql) | Row counts, null rates, markup check, returns (0.03% of rows), price-change timing |
| Staging | [`sql/02_stg_transactions.sql`](sql/02_stg_transactions.sql) | Item × week aggregates, item dimension (category families, SKU-split flags), **zero-filled calendar spine** (1,812,742 item-weeks, 39% of them zero-order weeks), size-banded price tiers, store-tier slice, assertions |
| Shocks | [`sql/03_int_price_shocks.sql`](sql/03_int_price_shocks.sql) | **Pre-registered** shock definition, filter funnel |
| Controls | [`sql/04_int_control_match.sql`](sql/04_int_control_match.sql) | Cross-category matched controls, same-category audit controls, rival cohort |
| Mart | [`sql/05_mart_stacked_panel.sql`](sql/05_mart_stacked_panel.sql) | Stacked event-study panel (cohort × unit × week k ∈ [−20, +12]) |

Every SQL statement runs on BigQuery through [`scripts/run_sql.py`](scripts/run_sql.py), with results saved to [`reports/bigquery_outputs/`](reports/bigquery_outputs/). A full run scans about 17 GB, well inside the free tier. The marts are exported once to Parquet, so the whole Python analysis runs offline. **14/14 automated assertions pass** ([`data_checks.py`](src/elasticity/data_checks.py)): no duplicate keys, complete 21-week windows, price stability, no control sharing the treated category, and others.

### Pre-registered shock definition
Locked in [`config/shock_criteria.yaml`](config/shock_criteria.yaml) after inspecting **only the price-change histogram** (git tag `preregistration`, committed before any outcome was built):
**+5% to +25%** cost increase; price flat within ±1% for 8 weeks before and 13 weeks from the change; no bottle-size or pack change; at least 10 bottles/week before the shock. One amendment, made before any estimation, is disclosed in the file: price tiers are cost-per-liter terciles **within size band**, so that 50 ml minis don't read as "Premium".

| Filter stage | Price changes remaining |
|---|---|
| 1. all weekly cost increases > 1% | 3793 |
| 2. size within +5%..+25% | 2106 |
| 3. + full [-8,+12] window listed | 2011 |
| 4. + price stable pre and post (+/-1%) | 1604 |
| 5. + no size/pack change, price observed | 1249 |
| 6. + pre-period volume >= 10 bottles/wk (final) | 1170 |

## 3 · Method
**Stacked event-study DiD with Poisson pseudo-maximum likelihood**:

$$E[Y_{i,s,t}] = \exp\Big(\alpha_{i,s} + \gamma_{s,t} + \sum_{k\neq -3}\beta_k\,\text{Treated}_{i,s}\,\mathbb 1[t-t_s=k]\Big)$$

| Failure mode | How it is handled |
|---|---|
| **SUTVA / substitution spillovers** | Primary controls come from a *different* category family in the same price tier: shocked vodka is compared with flat-price tequila or rum, never vodka. Each shock gets 5 nearest neighbours on pre-period log volume, pre-trend and **seasonal trajectory**. Max \|SMD\| = 0.10. |
| **Staggered timing (TWFE bias)** | Each shock is its own cohort with cohort-specific unit and week fixed effects, so already-treated units are never used as controls. |
| **Zero-order weeks** | Complete calendar spine plus PPML, with no `ln(y+1)` transform. |
| **Stockpiling** | Reference week k = −3; anticipation measured at k = −2, −1; pricing decisions use **steady-state** weeks k = +5…+12. |

Elasticity = mean β over the window ÷ volume-weighted mean ln(1 + ΔP) (log-point elasticity; %ΔQ = e^β̄ − 1). SEs are clustered by item, with delta-method intervals.

## 4 · Results

![Elasticities](assets/elasticity_forest.png)

| | Elasticity | 95% CI | %ΔQ |
|---|---|---|---|
| Naive before/after (no controls) | -0.46 | -1.22 to +0.38 | -3.7% |
| Short run (k = +1…+4) | +0.74 | -0.08 to +1.56 | +6.2% |
| **Steady state (k = +5…+12), primary** | **-0.41** | **-1.04 to +0.23** | **-3.3%** |
| Donut DiD (drop k = −2…+2) | -0.24 | -0.84 to +0.35 | -2.0% |

The short-run estimate is *positive*: orders rise in the first weeks after a hike, the opposite of the stockpiling-and-drawdown pattern the PRD anticipated. Steady state is the only window fit for pricing decisions. By tier: Value -0.09 (-0.57 to +0.39), Mid -1.10 (-2.00 to -0.19), Premium -1.03 (-4.29 to +2.23). Family × tier cells are shrunk toward their family by empirical Bayes (DerSimonian–Laird τ² = 2.96) before they reach the simulator.

### Brand substitution
![Substitution](assets/substitution_event_study.png)

Each shock has about 44 flat-price rivals: same category, bottle size and tier. Their orders show **no pre-trend**, then a gradual post-hike decline of -4.7% per SKU. The PRD's "recaptured vs. exited" split is therefore **not identified**: there is no positive rival response to share out. The likely reason is that 90% of shocks share their week and category with other hikes (ABD price-list waves). The rival estimate measures how a category reacts to a *wave*, and buyers cut the whole category. Rivals are de-duplicated per category-week, so their volume is counted only once.

## 5 · Validation and SUTVA audit

| Check | Result | p-value | Verdict |
|---|---|---|---|
| Parallel pre-trends (joint Wald, k=-8..-4) | chi2(5) = 9.97 | 0.076 | Pass |
| Anticipation: volume lift at k=-2,-1 | +0.1% (95% CI -3.9% to +4.2%) | 0.976 | No detectable stockpiling |
| Post-hike drawdown at k=+1,+2 | +6.5% (95% CI -1.5% to +15.2%) | 0.115 | No detectable drawdown |
| In-time placebo (fake shock 12 wks early, 1052 cohorts) | placebo elasticity +0.34 (95% CI -0.45 to +1.14) | 0.396 | Pass |
| In-space placebo (200 fake shocks on control SKUs) | true steady beta -0.040 vs placebo SD 0.017 | 0.005 | Effect outside placebo distribution |
| SUTVA bias audit (same-family minus cross-family controls) | steady elasticity -0.51 vs -0.41 (bias -0.10) |  | Same-family controls overstate sensitivity |

| Specification | Steady-state elasticity | 95% CI | Short run | Pre-trend p |
|---|---|---|---|---|
| Primary: cross-family controls, seasonal match | -0.41 | -1.04 to +0.23 | +0.74 | 0.076 |
| SUTVA-contaminated: same-family controls | -0.51 | -0.98 to -0.04 | +0.43 | 0.033 |
| Cross-family controls, no seasonal match | -0.33 | -0.99 to +0.33 | +0.73 | 0.084 |
| Primary, outcomes winsorized at 10x pre-mean | -0.41 | -1.04 to +0.23 | +0.74 | 0.077 |

- **SUTVA audit.** Using same-category controls (contaminated by substitution) moves the steady-state elasticity by -0.10, to -0.51 (95% CI -0.98 to -0.04), with a failing pre-trend test (p = 0.033). Contaminated controls make demand look more price-sensitive and more certain than it is. Cross-category controls are the defensible choice.
- **Inference is method-dependent, and the README leads with the conservative method.** In the 200-draw in-space placebo, only a 0.005 share of fake shocks are as extreme as the true effect. The item-clustered CI includes zero (p = 0.21). Clustered SEs are reported as primary.
- **Pre-trends pass, barely** (p = 0.076), and several small cells fail. Those cells are kept out of the playbook by the decision-grade gate.

![Placebo](assets/placebo_in_space.png)

## 6 · Profit simulator (SIMULATED)
For a candidate change ΔP ∈ [−15%, +20%] to a category × tier segment, the simulator projects segment units with the shrunk own-price elasticity and the rest of the category with the cross elasticity. It values both at the statutory margin and propagates **10,000 Monte Carlo draws** of both elasticities. A segment is marked **Raise** only if it has ≥30 shocks, a passing pre-trend test, and P(lift > 0) ≥ 90%. Code: [`profit_simulator.py`](src/elasticity/profit_simulator.py).

![Profit curves](assets/profit_curves_SIMULATED.png)

## Limitations
- **Wholesale, not retail.** These are retailer re-order elasticities. Shelf prices, promotions and consumer demand are unobserved.
- **Precision.** Weekly SKU orders are lumpy. Most segment CIs are wide, and only Mid-tier and Whiskey exclude zero.
- **Concurrent price waves.** Most shocks coincide with same-category hikes. Own-price effects are SKU-specific, but rival effects reflect waves, not a single SKU.
- **Simulator assumptions.** Constant elasticity, a 2025 volume baseline, uniform margins, and no retailer or vendor reaction beyond the estimated window. Discount scenarios extrapolate from price increases.
- **External validity.** A state monopoly with a fixed markup. Elsewhere, negotiated wholesale prices bring endogeneity that this design avoids.

## Reproduce
```bash
make setup                    # venv + pinned deps + Jupyter kernel
gcloud auth login             # BigQuery: any project with the API enabled (sandbox works)
BQ_PROJECT=<your-project> make sql export    # ~17 GB scanned; builds data/*.parquet
make analysis test notebooks  # checks -> estimates -> validation -> substitution -> simulator -> metrics -> figures -> README
make app                      # Streamlit dashboard
```
Every number in this README is rendered from [`reports/metrics.json`](reports/metrics.json) and [`reports/results/`](reports/results/) by [`src/elasticity/readme.py`](src/elasticity/readme.py). None are typed by hand.

`PRD.md` holds the original product requirements.
