-- 05 · Final stacked event-study panel: one row per (cohort, unit, relative week k).
-- k runs from -20 to +12. The main analysis uses k in [-8,+12]; k in [-20,-9] exists only for the in-time placebo.
-- Weeks with no orders are explicit zeros (inherited from the zero-filled panel).

-- name: create_mart_stacked_panel
CREATE OR REPLACE TABLE `${project}.${dataset}.mart_stacked_panel`
CLUSTER BY cohort_id AS
WITH members AS (
  SELECT cohort_id, item_id, 'treated' AS role, family, tier, volume_ml, pre_mean_bottles
  FROM `${project}.${dataset}.int_price_shocks`
  UNION ALL
  SELECT cohort_id, item_id, role, family, tier, volume_ml, pre_mean_bottles
  FROM `${project}.${dataset}.int_control_match`
)
SELECT
  m.cohort_id, m.role, m.item_id,
  DATE_DIFF(p.week_start, s.shock_week, WEEK) AS k,
  p.week_start, p.bottles, p.cost, p.retail, p.price_observed,
  m.family, m.tier, m.volume_ml, m.pre_mean_bottles,
  s.family AS cohort_family, s.tier AS cohort_tier, s.shock_week, s.dlnp AS cohort_dlnp,
  s.pct_change AS cohort_pct_change, s.placebo_eligible AS cohort_placebo_eligible
FROM members m
JOIN `${project}.${dataset}.int_price_shocks` s USING (cohort_id)
JOIN `${project}.${dataset}.panel_item_week` p
  ON p.item_id = m.item_id
 AND p.week_start BETWEEN DATE_SUB(s.shock_week, INTERVAL ${placebo_pre} WEEK)
                      AND DATE_ADD(s.shock_week, INTERVAL ${post} WEEK);

-- name: create_unit_ext_flags
-- Is each (cohort, unit) also price-flat over the extended pre window [-20,-1]? (needed for the in-time placebo)
CREATE OR REPLACE TABLE `${project}.${dataset}.mart_unit_ext_flags` AS
SELECT cohort_id, role, item_id,
       COUNTIF(k BETWEEN -${placebo_pre} AND -1) = ${placebo_pre}
       AND MAX(IF(k BETWEEN -${placebo_pre} AND -1, cost, NULL))
           <= ANY_VALUE(IF(k = -1, cost, NULL)) * (1 + ${stab_tol})
       AND MIN(IF(k BETWEEN -${placebo_pre} AND -1, cost, NULL))
           >= ANY_VALUE(IF(k = -1, cost, NULL)) * (1 - ${stab_tol}) AS ext_flat
FROM `${project}.${dataset}.mart_stacked_panel`
GROUP BY 1, 2, 3;

-- name: mart_row_counts
SELECT role, COUNT(*) AS n_rows, COUNT(DISTINCT cohort_id) AS n_cohorts,
       COUNTIF(k BETWEEN -${pre} AND ${post}) AS n_rows_main_window,
       ROUND(COUNTIF(bottles = 0 AND k BETWEEN -${pre} AND ${post}) / COUNTIF(k BETWEEN -${pre} AND ${post}), 4) AS zero_share_main_window
FROM `${project}.${dataset}.mart_stacked_panel` GROUP BY role ORDER BY role;

-- name: assert_mart_keys_and_windows
-- No duplicate keys; every unit has all 21 weeks of the main window.
SELECT
  (SELECT COUNT(*) - COUNT(DISTINCT CONCAT(cohort_id, role, item_id, CAST(k AS STRING)))
     FROM `${project}.${dataset}.mart_stacked_panel`) AS n_duplicate_keys,
  (SELECT COUNTIF(n != ${pre} + ${post} + 1) FROM (
     SELECT cohort_id, role, item_id, COUNTIF(k BETWEEN -${pre} AND ${post}) AS n
     FROM `${project}.${dataset}.mart_stacked_panel` GROUP BY 1, 2, 3)) AS n_units_incomplete_window;

-- name: segment_baselines
-- Baselines for the profit simulator: the most recent full calendar year, SKUs with >= 52 bottles that year.
WITH last_year AS (
  SELECT EXTRACT(YEAR FROM MAX(week_start)) - 1 AS y FROM `${project}.${dataset}.panel_item_week`
), sku AS (
  SELECT t.family, t.tier, p.item_id, SUM(p.bottles) AS annual_bottles,
         AVG(p.cost) AS cost, AVG(p.retail) AS retail
  FROM `${project}.${dataset}.panel_item_week` p
  JOIN `${project}.${dataset}.item_year_tier` t
    ON t.item_id = p.item_id AND t.year = EXTRACT(YEAR FROM p.week_start)
  CROSS JOIN last_year
  WHERE EXTRACT(YEAR FROM p.week_start) = last_year.y
  GROUP BY 1, 2, 3
)
SELECT family, tier, (SELECT y FROM last_year) AS year, COUNT(*) AS n_skus,
       SUM(annual_bottles) AS total_bottles,
       APPROX_QUANTILES(annual_bottles, 2)[OFFSET(1)] AS median_sku_bottles,
       ROUND(SUM(annual_bottles * cost) / SUM(annual_bottles), 2)   AS wavg_cost,
       ROUND(SUM(annual_bottles * retail) / SUM(annual_bottles), 2) AS wavg_retail
FROM sku GROUP BY 1, 2 ORDER BY 1, 2;
