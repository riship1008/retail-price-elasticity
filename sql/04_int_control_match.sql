-- 04 · Control and rival cohorts for every shock (dual-cohort design, SUTVA protection).
--   control       PRIMARY. Flat-price SKUs from a DIFFERENT family (non-competing category), same price tier.
--                 The n_controls nearest neighbours on pre-period log volume, pre-period trend and
--                 seasonal trajectory (the control family's typical seasonal growth over the same calendar window).
--   control_noseason  Sensitivity: same as `control` but matched without the seasonal term.
--   control_same  SUTVA audit only. Same matching, but from the SAME family (contaminated by substitution).
--   rival         Outcome cohort for P5: ALL flat-price SKUs in the same family, same bottle size, same tier.
-- "Flat" = cost within +/-1% of its pre-shock level over the whole [-8,+12] window, and no size/pack change.
-- Matching uses only pre-period information.

-- name: create_family_seasonal_index
-- Week-of-year seasonal index per family: mean over years of (log weekly family bottles - that year's mean).
-- seasonal_growth(t0) = mean index over weeks t0+5..t0+12 minus mean index over t0-8..t0-1 (by week of year).
CREATE OR REPLACE TABLE `${project}.${dataset}.int_family_seasonal` AS
WITH fw AS (
  SELECT family, week_start, EXTRACT(YEAR FROM week_start) AS y, EXTRACT(ISOWEEK FROM week_start) AS woy,
         LN(SUM(bottles) + 1) AS lv
  FROM `${project}.${dataset}.panel_item_week` WHERE family != 'OTHER' GROUP BY 1, 2
), dm AS (
  SELECT family, woy, lv - AVG(lv) OVER (PARTITION BY family, y) AS dev FROM fw
), idx AS (
  SELECT family, woy, AVG(dev) AS season FROM dm GROUP BY family, woy
), weeks AS (SELECT DISTINCT shock_week AS week_start FROM `${project}.${dataset}.int_price_shocks`)
SELECT i.family, w.week_start AS shock_week,
       AVG(IF(d BETWEEN 5 AND ${post}, i.season, NULL)) - AVG(IF(d BETWEEN -${pre} AND -1, i.season, NULL)) AS seasonal_growth
FROM weeks w, UNNEST(GENERATE_ARRAY(-${pre}, ${post})) AS d
JOIN idx i ON i.woy = EXTRACT(ISOWEEK FROM DATE_ADD(w.week_start, INTERVAL d WEEK))
GROUP BY 1, 2;

-- name: create_int_control_match
CREATE OR REPLACE TABLE `${project}.${dataset}.int_control_match` AS
WITH flat AS (
  SELECT w.*
  FROM `${project}.${dataset}.int_item_week_windows` w
  WHERE family != 'OTHER' AND tier IS NOT NULL
    AND n_rows_window = ${pre} + ${post} + 1 AND size_pack_stable
    AND cost_prev IS NOT NULL
    AND pre_max  <= cost_prev * (1 + ${stab_tol}) AND pre_min  >= cost_prev * (1 - ${stab_tol})
    AND post_max <= cost_prev * (1 + ${stab_tol}) AND post_min >= cost_prev * (1 - ${stab_tol})
    AND pre_mean_bottles >= ${min_pre_bottles} AND n_obs_pre >= ${min_obs_pre}
), sd AS (
  SELECT STDDEV(pre_mean_log) AS sd_log, STDDEV(pre_trend) AS sd_trend,
         (SELECT STDDEV(seasonal_growth) FROM `${project}.${dataset}.int_family_seasonal`) AS sd_season
  FROM flat
), pairs AS (
  SELECT
    s.cohort_id, f.item_id,
    CASE WHEN f.family != s.family THEN 'control'
         WHEN f.volume_ml = s.volume_ml THEN 'rival_or_same' ELSE 'control_same' END AS pool,
    f.family, f.tier, f.volume_ml, f.pre_mean_bottles, f.pre_mean_log, f.pre_trend, f.cost_prev AS cost,
    SQRT(POW((f.pre_mean_log - s.pre_mean_log) / sd.sd_log, 2)
       + POW((f.pre_trend    - s.pre_trend)    / sd.sd_trend, 2)
       + POW((sf.seasonal_growth - st.seasonal_growth) / sd.sd_season, 2)) AS distance,
    SQRT(POW((f.pre_mean_log - s.pre_mean_log) / sd.sd_log, 2)
       + POW((f.pre_trend    - s.pre_trend)    / sd.sd_trend, 2)) AS distance_noseason
  FROM `${project}.${dataset}.int_price_shocks` s
  JOIN flat f ON f.week_start = s.shock_week AND f.tier = s.tier AND f.item_id != s.item_id
  JOIN `${project}.${dataset}.int_family_seasonal` st ON st.family = s.family AND st.shock_week = s.shock_week
  JOIN `${project}.${dataset}.int_family_seasonal` sf ON sf.family = f.family AND sf.shock_week = s.shock_week
  CROSS JOIN sd
), controls AS (
  -- nearest neighbours; same-family pool includes same-size SKUs (they are also rivals)
  SELECT cohort_id, item_id, IF(pool = 'control', 'control', 'control_same') AS role,
         family, tier, volume_ml, pre_mean_bottles, pre_mean_log, pre_trend, cost, distance,
         ROW_NUMBER() OVER (PARTITION BY cohort_id, pool = 'control' ORDER BY distance, item_id) AS rnk
  FROM pairs
), controls_noseason AS (
  SELECT cohort_id, item_id, 'control_noseason' AS role,
         family, tier, volume_ml, pre_mean_bottles, pre_mean_log, pre_trend, cost, distance_noseason AS distance,
         ROW_NUMBER() OVER (PARTITION BY cohort_id ORDER BY distance_noseason, item_id) AS rnk
  FROM pairs WHERE pool = 'control'
), rivals AS (
  SELECT cohort_id, item_id, 'rival' AS role, family, tier, volume_ml, pre_mean_bottles, pre_mean_log,
         pre_trend, cost, distance, CAST(NULL AS INT64) AS rnk
  FROM pairs WHERE pool = 'rival_or_same'
)
SELECT * FROM controls WHERE rnk <= ${n_controls}
UNION ALL SELECT * FROM controls_noseason WHERE rnk <= ${n_controls}
UNION ALL SELECT * FROM rivals;

-- name: seasonal_balance
-- Seasonal trajectory of treated family vs matched control families (mean seasonal_growth).
SELECT m.role, ROUND(AVG(sf.seasonal_growth - st.seasonal_growth), 4) AS mean_seasonal_gap,
       ROUND(AVG(ABS(sf.seasonal_growth - st.seasonal_growth)), 4) AS mean_abs_seasonal_gap
FROM `${project}.${dataset}.int_control_match` m
JOIN `${project}.${dataset}.int_price_shocks` s USING (cohort_id)
JOIN `${project}.${dataset}.int_family_seasonal` st ON st.family = s.family AND st.shock_week = s.shock_week
JOIN `${project}.${dataset}.int_family_seasonal` sf ON sf.family = m.family AND sf.shock_week = s.shock_week
WHERE m.role IN ('control', 'control_noseason')
GROUP BY 1;

-- name: cohort_sizes
SELECT role, COUNT(*) AS n_pairs, COUNT(DISTINCT cohort_id) AS n_cohorts_with_any,
       ROUND(COUNT(*) / COUNT(DISTINCT cohort_id), 2) AS mean_per_cohort,
       COUNT(DISTINCT item_id) AS n_distinct_items
FROM `${project}.${dataset}.int_control_match` GROUP BY role ORDER BY role;

-- name: balance_table
-- Pre-period balance: treated shocks vs matched units (standardized mean difference uses the treated SD).
WITH t AS (
  SELECT 'treated' AS role, pre_mean_log, pre_trend, pre_mean_bottles, cost_before AS cost FROM `${project}.${dataset}.int_price_shocks`
), u AS (
  SELECT * FROM t
  UNION ALL SELECT role, pre_mean_log, pre_trend, pre_mean_bottles, cost FROM `${project}.${dataset}.int_control_match`
), ref AS (SELECT STDDEV(pre_mean_log) s_log, STDDEV(pre_trend) s_tr, STDDEV(LN(cost)) s_c FROM t),
agg AS (
  SELECT role, COUNT(*) AS n, AVG(pre_mean_log) AS mean_pre_log_volume, AVG(pre_trend) AS mean_pre_trend,
         APPROX_QUANTILES(pre_mean_bottles, 2)[OFFSET(1)] AS median_pre_bottles, AVG(LN(cost)) AS mean_log_cost
  FROM u GROUP BY role
)
SELECT a.role, a.n,
       ROUND(a.mean_pre_log_volume, 3) AS mean_pre_log_volume, ROUND(a.mean_pre_trend, 4) AS mean_pre_trend,
       ROUND(a.median_pre_bottles, 1) AS median_pre_bottles, ROUND(a.mean_log_cost, 3) AS mean_log_cost,
       ROUND((a.mean_pre_log_volume - tr.mean_pre_log_volume) / ref.s_log, 3) AS smd_pre_log_volume,
       ROUND((a.mean_pre_trend - tr.mean_pre_trend) / ref.s_tr, 3)            AS smd_pre_trend,
       ROUND((a.mean_log_cost - tr.mean_log_cost) / ref.s_c, 3)               AS smd_log_cost
FROM agg a CROSS JOIN ref CROSS JOIN (SELECT * FROM agg WHERE role = 'treated') tr
ORDER BY a.role DESC;

-- name: tier_balance
-- Treated and controls share the price tier by construction; family mix of primary controls:
SELECT c.treated_family, m.family AS control_family, COUNT(*) AS n
FROM `${project}.${dataset}.int_control_match` m
JOIN (SELECT cohort_id, family AS treated_family FROM `${project}.${dataset}.int_price_shocks`) c USING (cohort_id)
WHERE m.role = 'control'
GROUP BY 1, 2 ORDER BY 1, n DESC;
