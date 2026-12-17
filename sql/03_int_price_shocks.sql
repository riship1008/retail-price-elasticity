-- 03 · Shock detection.
-- Step A (create_int_item_week_windows, price_change_histogram, candidate_shock_counts) uses ONLY prices
-- and pre-period volume. It was run BEFORE config/shock_criteria.yaml existed, to pre-register the shock
-- definition without viewing any post-shock outcome.
-- Step B (create_int_price_shocks) applies the locked criteria.

-- name: create_int_item_week_windows
-- Rolling window features at every item-week t. The spine is gap-free, so ROWS offsets == weeks.
CREATE OR REPLACE TABLE `${project}.${dataset}.int_item_week_windows`
CLUSTER BY item_id AS
WITH base AS (
  SELECT p.*, LN(1 + p.bottles) AS lb, t.tier
  FROM `${project}.${dataset}.panel_item_week` p
  LEFT JOIN `${project}.${dataset}.item_year_tier` t
    ON t.item_id = p.item_id AND t.year = EXTRACT(YEAR FROM p.week_start)
)
SELECT
  item_id, week_start, family, tier, volume_ml, pack, cost, retail, bottles, price_observed,
  LAG(cost) OVER w                                                     AS cost_prev,
  LN(SAFE_DIVIDE(cost, LAG(cost) OVER w))                              AS dln_cost,
  -- price stability windows
  MAX(cost) OVER (w ROWS BETWEEN ${pre} PRECEDING AND 1 PRECEDING)     AS pre_max,
  MIN(cost) OVER (w ROWS BETWEEN ${pre} PRECEDING AND 1 PRECEDING)     AS pre_min,
  MAX(cost) OVER (w ROWS BETWEEN CURRENT ROW AND ${post} FOLLOWING)    AS post_max,
  MIN(cost) OVER (w ROWS BETWEEN CURRENT ROW AND ${post} FOLLOWING)    AS post_min,
  MAX(cost) OVER (w ROWS BETWEEN ${placebo_pre} PRECEDING AND 1 PRECEDING) AS ext_pre_max,
  MIN(cost) OVER (w ROWS BETWEEN ${placebo_pre} PRECEDING AND 1 PRECEDING) AS ext_pre_min,
  -- window completeness (item listed through the whole window)
  COUNT(*) OVER (w ROWS BETWEEN ${pre} PRECEDING AND ${post} FOLLOWING)         AS n_rows_window,
  COUNT(*) OVER (w ROWS BETWEEN ${placebo_pre} PRECEDING AND 1 PRECEDING)       AS n_rows_ext_pre,
  COUNTIF(price_observed) OVER (w ROWS BETWEEN ${pre} PRECEDING AND 1 PRECEDING)  AS n_obs_pre,
  COUNTIF(price_observed) OVER (w ROWS BETWEEN CURRENT ROW AND ${post} FOLLOWING) AS n_obs_post,
  -- no concurrent size / pack change
  MAX(volume_ml) OVER (w ROWS BETWEEN ${pre} PRECEDING AND ${post} FOLLOWING)
    = MIN(volume_ml) OVER (w ROWS BETWEEN ${pre} PRECEDING AND ${post} FOLLOWING)
  AND MAX(pack) OVER (w ROWS BETWEEN ${pre} PRECEDING AND ${post} FOLLOWING)
    = MIN(pack) OVER (w ROWS BETWEEN ${pre} PRECEDING AND ${post} FOLLOWING)
  AND MAX(n_volumes) OVER (w ROWS BETWEEN ${pre} PRECEDING AND ${post} FOLLOWING) = 1
  AND MAX(n_packs) OVER (w ROWS BETWEEN ${pre} PRECEDING AND ${post} FOLLOWING) = 1  AS size_pack_stable,
  -- pre-period volume features (pre-treatment only: used for filters and matching)
  AVG(bottles) OVER (w ROWS BETWEEN ${pre} PRECEDING AND 1 PRECEDING)  AS pre_mean_bottles,
  AVG(lb)      OVER (w ROWS BETWEEN ${pre} PRECEDING AND 1 PRECEDING)  AS pre_mean_log,
  AVG(lb) OVER (w ROWS BETWEEN 4 PRECEDING AND 1 PRECEDING)
    - AVG(lb) OVER (w ROWS BETWEEN ${pre} PRECEDING AND 5 PRECEDING)   AS pre_trend
FROM base
WINDOW w AS (PARTITION BY item_id ORDER BY week_start);

-- name: price_change_histogram
-- All week-over-week cost changes (|dlnP| > 1%) by 1-pp bin, with and without the stability filters.
-- No outcome (bottles) information beyond the pre-period mean is used.
WITH x AS (
  SELECT *,
    pre_max <= cost_prev * 1.01 AND pre_min >= cost_prev * 0.99
      AND post_max <= cost * 1.01 AND post_min >= cost * 0.99
      AND n_rows_window = ${pre} + ${post} + 1 AND size_pack_stable AND price_observed AS stable
  FROM `${project}.${dataset}.int_item_week_windows`
  WHERE ABS(dln_cost) > 0.01 AND family != 'OTHER'
)
SELECT CAST(FLOOR((EXP(dln_cost) - 1) * 100) AS INT64) AS pct_change_bin,
       COUNT(*) AS n_changes, COUNTIF(stable) AS n_stable_changes
FROM x
WHERE EXP(dln_cost) - 1 BETWEEN -0.5 AND 1.0
GROUP BY 1 ORDER BY 1;

-- name: candidate_shock_counts
-- Shock counts for candidate thresholds x pre-period volume floors (pre-registration grid).
WITH x AS (
  SELECT *, EXP(dln_cost) - 1 AS pct
  FROM `${project}.${dataset}.int_item_week_windows`
  WHERE dln_cost > 0 AND family != 'OTHER' AND tier IS NOT NULL
    AND pre_max <= cost_prev * 1.01 AND pre_min >= cost_prev * 0.99
    AND post_max <= cost * 1.01 AND post_min >= cost * 0.99
    AND n_rows_window = ${pre} + ${post} + 1 AND size_pack_stable AND price_observed
)
SELECT min_pct, min_vol,
       COUNTIF(pct BETWEEN min_pct AND 0.25 AND pre_mean_bottles >= min_vol) AS n_shocks,
       COUNT(DISTINCT IF(pct BETWEEN min_pct AND 0.25 AND pre_mean_bottles >= min_vol, CONCAT(family, tier), NULL)) AS n_family_tier_cells,
       COUNT(DISTINCT IF(pct BETWEEN min_pct AND 0.25 AND pre_mean_bottles >= min_vol, week_start, NULL)) AS n_distinct_weeks
FROM x, UNNEST([0.03, 0.05, 0.07, 0.10]) AS min_pct, UNNEST([5, 10, 20, 50]) AS min_vol
GROUP BY 1, 2 ORDER BY 1, 2;

-- name: candidate_shocks_by_family_tier
WITH x AS (
  SELECT *, EXP(dln_cost) - 1 AS pct
  FROM `${project}.${dataset}.int_item_week_windows`
  WHERE dln_cost > 0 AND family != 'OTHER' AND tier IS NOT NULL
    AND pre_max <= cost_prev * 1.01 AND pre_min >= cost_prev * 0.99
    AND post_max <= cost * 1.01 AND post_min >= cost * 0.99
    AND n_rows_window = ${pre} + ${post} + 1 AND size_pack_stable AND price_observed
)
SELECT family, tier,
       COUNTIF(pct BETWEEN 0.03 AND 0.25 AND pre_mean_bottles >= 10) AS n_ge3pct_vol10,
       COUNTIF(pct BETWEEN 0.05 AND 0.25 AND pre_mean_bottles >= 10) AS n_ge5pct_vol10,
       COUNTIF(pct BETWEEN 0.05 AND 0.25 AND pre_mean_bottles >= 20) AS n_ge5pct_vol20
FROM x GROUP BY 1, 2 ORDER BY 1, 2;

-- name: create_int_price_shocks
-- Step B: apply the locked, pre-registered criteria (config/shock_criteria.yaml).
CREATE OR REPLACE TABLE `${project}.${dataset}.int_price_shocks` AS
SELECT
  CONCAT(item_id, '_', FORMAT_DATE('%Y%m%d', week_start)) AS cohort_id,
  item_id, week_start AS shock_week, family, tier, volume_ml, pack,
  cost_prev AS cost_before, cost AS cost_after, dln_cost AS dlnp, EXP(dln_cost) - 1 AS pct_change,
  pre_mean_bottles, pre_mean_log, pre_trend,
  -- extra-stable 20-week pre window -> eligible for the in-time placebo
  (n_rows_ext_pre = ${placebo_pre} AND ext_pre_max <= cost_prev * (1 + ${stab_tol})
     AND ext_pre_min >= cost_prev * (1 - ${stab_tol})) AS placebo_eligible
FROM `${project}.${dataset}.int_item_week_windows`
WHERE family != 'OTHER' AND tier IS NOT NULL
  AND EXTRACT(YEAR FROM week_start) >= ${min_year}
  AND EXP(dln_cost) - 1 BETWEEN ${min_shock} AND ${max_shock}
  AND pre_max  <= cost_prev * (1 + ${stab_tol}) AND pre_min  >= cost_prev * (1 - ${stab_tol})
  AND post_max <= cost      * (1 + ${stab_tol}) AND post_min >= cost      * (1 - ${stab_tol})
  AND n_rows_window = ${pre} + ${post} + 1
  AND size_pack_stable AND price_observed
  AND n_obs_pre >= ${min_obs_pre} AND n_obs_post >= ${min_obs_post}
  AND pre_mean_bottles >= ${min_pre_bottles};

-- name: shock_funnel
-- Row counts after each pre-registered filter stage.
WITH x AS (SELECT * FROM `${project}.${dataset}.int_item_week_windows` WHERE family != 'OTHER' AND tier IS NOT NULL)
SELECT '1. all weekly cost increases > 1%' AS stage, COUNTIF(dln_cost > 0.01) AS n FROM x
UNION ALL SELECT '2. size within +5%..+25%', COUNTIF(EXP(dln_cost) - 1 BETWEEN ${min_shock} AND ${max_shock}) FROM x
UNION ALL SELECT '3. + full [-8,+12] window listed', COUNTIF(EXP(dln_cost) - 1 BETWEEN ${min_shock} AND ${max_shock} AND n_rows_window = ${pre} + ${post} + 1) FROM x
UNION ALL SELECT '4. + price stable pre and post (+/-1%)', COUNTIF(EXP(dln_cost) - 1 BETWEEN ${min_shock} AND ${max_shock} AND n_rows_window = ${pre} + ${post} + 1
    AND pre_max <= cost_prev * (1 + ${stab_tol}) AND pre_min >= cost_prev * (1 - ${stab_tol})
    AND post_max <= cost * (1 + ${stab_tol}) AND post_min >= cost * (1 - ${stab_tol})) FROM x
UNION ALL SELECT '5. + no size/pack change, price observed', COUNTIF(EXP(dln_cost) - 1 BETWEEN ${min_shock} AND ${max_shock} AND n_rows_window = ${pre} + ${post} + 1
    AND pre_max <= cost_prev * (1 + ${stab_tol}) AND pre_min >= cost_prev * (1 - ${stab_tol})
    AND post_max <= cost * (1 + ${stab_tol}) AND post_min >= cost * (1 - ${stab_tol})
    AND size_pack_stable AND price_observed AND n_obs_pre >= ${min_obs_pre} AND n_obs_post >= ${min_obs_post}) FROM x
UNION ALL SELECT '6. + pre-period volume >= 10 bottles/wk (final)', COUNT(*) FROM `${project}.${dataset}.int_price_shocks`
ORDER BY stage;

-- name: shocks_by_family_tier
SELECT family, tier, COUNT(*) AS n_shocks, COUNT(DISTINCT item_id) AS n_items,
       ROUND(AVG(pct_change), 4) AS mean_pct_change, ROUND(AVG(pre_mean_bottles), 1) AS mean_pre_bottles,
       COUNTIF(placebo_eligible) AS n_placebo_eligible
FROM `${project}.${dataset}.int_price_shocks`
GROUP BY 1, 2 ORDER BY 1, 2;
