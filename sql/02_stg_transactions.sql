-- 02 · Staging: clean weekly item aggregates, item dimension, zero-filled item × week panel,
--      store-tier slice, and quality assertions.
-- Analysis window starts 2017-01-02: the statutory 1.5x markup holds on >=99.9% of rows from 2017 on
-- (01_explore_schema::statutory_markup_by_year), versus 90-99% in 2012-2016.
-- Weeks are Monday-start; the final partial week of the extract is dropped.
-- Tables are CLUSTERED by item_id but not date-partitioned: in a BigQuery sandbox project, date partitions
-- older than 60 days expire immediately, which would silently empty a historical panel.

-- name: create_stg_item_week
CREATE OR REPLACE TABLE `${project}.${dataset}.stg_item_week`
CLUSTER BY item_id AS
WITH src AS (
  SELECT
    item_number                                   AS item_id,
    DATE_TRUNC(date, WEEK(MONDAY))                AS week_start,
    store_number,
    UPPER(TRIM(category_name))                    AS category_name,
    item_description, vendor_name,
    bottle_volume_ml, pack,
    state_bottle_cost, state_bottle_retail, bottles_sold, sale_dollars
  FROM `${source}`
  WHERE date >= '2017-01-02'
    AND state_bottle_cost > 0
    AND item_number IS NOT NULL
), bounds AS (
  SELECT DATE_SUB(DATE_TRUNC(DATE_ADD(MAX(date), INTERVAL 1 DAY), WEEK(MONDAY)), INTERVAL 7 DAY) AS last_full_week
  FROM `${source}`
)
SELECT
  item_id, week_start,
  SUM(bottles_sold)                                         AS bottles_net,
  SUM(IF(bottles_sold > 0, bottles_sold, 0))                AS bottles_gross,
  -SUM(IF(bottles_sold < 0, bottles_sold, 0))               AS bottles_returned,
  COUNTIF(bottles_sold < -100)                              AS n_extreme_returns,
  COUNT(*)                                                  AS n_order_lines,
  COUNT(DISTINCT store_number)                              AS n_stores,
  SUM(sale_dollars)                                         AS sale_dollars,
  APPROX_TOP_COUNT(state_bottle_cost, 1)[OFFSET(0)].value   AS cost,          -- modal wholesale cost
  APPROX_TOP_COUNT(state_bottle_retail, 1)[OFFSET(0)].value AS retail,
  MIN(state_bottle_cost)                                    AS cost_min,
  MAX(state_bottle_cost)                                    AS cost_max,
  APPROX_TOP_COUNT(bottle_volume_ml, 1)[OFFSET(0)].value    AS volume_ml,
  APPROX_TOP_COUNT(pack, 1)[OFFSET(0)].value                AS pack,
  COUNT(DISTINCT bottle_volume_ml)                          AS n_volumes,
  COUNT(DISTINCT pack)                                      AS n_packs,
  APPROX_TOP_COUNT(category_name, 1)[OFFSET(0)].value       AS category_name,
  APPROX_TOP_COUNT(item_description, 1)[OFFSET(0)].value    AS item_description,
  APPROX_TOP_COUNT(vendor_name, 1)[OFFSET(0)].value         AS vendor_name
FROM src, bounds
WHERE week_start <= bounds.last_full_week
GROUP BY item_id, week_start;

-- name: create_dim_item
-- One row per item_number: canonical description/size/pack, category family, SKU-split flags.
CREATE OR REPLACE TABLE `${project}.${dataset}.dim_item` AS
WITH fam AS (
  SELECT item_id, week_start, bottles_gross, volume_ml, pack, item_description, vendor_name, category_name,
    CASE
      WHEN category_name IS NULL                                                     THEN 'OTHER'
      WHEN REGEXP_CONTAINS(category_name, r'COCKTAIL|RTD|SPECIALTY|SPECIAL ORDER|DECANTER|TEMPORARY|NEUTRAL GRAIN|DISTILLED SPIRITS') THEN 'OTHER'
      WHEN REGEXP_CONTAINS(category_name, r'LIQUEUR|SCHNAPPS|CORDIAL|AMARETTO|TRIPLE SEC|CREME|ANISETTE|ROCK & RYE') THEN 'LIQUEUR'
      WHEN REGEXP_CONTAINS(category_name, r'VODKA')                                  THEN 'VODKA'
      WHEN REGEXP_CONTAINS(category_name, r'WHISK|BOURBON|SCOTCH|\bRYE\b')           THEN 'WHISKEY'
      WHEN REGEXP_CONTAINS(category_name, r'\bRUMS?\b')                              THEN 'RUM'
      WHEN REGEXP_CONTAINS(category_name, r'TEQUILA|MEZCAL')                         THEN 'TEQUILA'
      WHEN REGEXP_CONTAINS(category_name, r'\bGINS?\b')                              THEN 'GIN'
      WHEN REGEXP_CONTAINS(category_name, r'BRAND|COGNAC|ARMAGNAC')                  THEN 'BRANDY'
      ELSE 'OTHER'
    END AS family
  FROM `${project}.${dataset}.stg_item_week`
)
SELECT
  item_id,
  APPROX_TOP_COUNT(family, 1)[OFFSET(0)].value           AS family,
  APPROX_TOP_COUNT(category_name, 1)[OFFSET(0)].value    AS category_name,
  APPROX_TOP_COUNT(item_description, 1)[OFFSET(0)].value AS item_description,
  APPROX_TOP_COUNT(vendor_name, 1)[OFFSET(0)].value      AS vendor_name,
  APPROX_TOP_COUNT(volume_ml, 1)[OFFSET(0)].value        AS volume_ml,
  APPROX_TOP_COUNT(pack, 1)[OFFSET(0)].value             AS pack,
  COUNT(DISTINCT family)                                 AS n_families,
  COUNT(DISTINCT volume_ml)                              AS n_volumes_ever,
  COUNT(DISTINCT pack)                                   AS n_packs_ever,
  COUNT(DISTINCT volume_ml) > 1 OR COUNT(DISTINCT pack) > 1 AS sku_split_flag,
  MIN(week_start)                                        AS first_week,
  MAX(week_start)                                        AS last_week,
  SUM(bottles_gross)                                     AS lifetime_bottles
FROM fam
GROUP BY item_id;

-- name: create_panel_item_week
-- Zero-filled calendar spine: every item gets every week between its first and last order week.
-- Weeks with no orders get 0 bottles. Price in those weeks carries forward (ABD list prices are statewide,
-- so the price exists even when no store reorders); price is only *observed* in weeks with orders.
CREATE OR REPLACE TABLE `${project}.${dataset}.panel_item_week`
CLUSTER BY item_id AS
WITH spine AS (
  SELECT d.item_id, w AS week_start
  FROM `${project}.${dataset}.dim_item` d,
       UNNEST(GENERATE_DATE_ARRAY(d.first_week, d.last_week, INTERVAL 7 DAY)) AS w
), filled AS (
  SELECT
    s.item_id, s.week_start,
    COALESCE(w.bottles_net, 0)           AS bottles_raw_net,
    GREATEST(COALESCE(w.bottles_net, 0), 0) AS bottles,          -- outcome: net units, floored at 0
    COALESCE(w.bottles_returned, 0)      AS bottles_returned,
    COALESCE(w.n_extreme_returns, 0)     AS n_extreme_returns,
    COALESCE(w.n_stores, 0)              AS n_stores,
    COALESCE(w.sale_dollars, 0)          AS sale_dollars,
    w.cost IS NOT NULL                   AS price_observed,
    LAST_VALUE(w.cost IGNORE NULLS)   OVER (PARTITION BY s.item_id ORDER BY s.week_start
                                            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cost,
    LAST_VALUE(w.retail IGNORE NULLS) OVER (PARTITION BY s.item_id ORDER BY s.week_start
                                            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS retail,
    COALESCE(w.n_volumes, 1) AS n_volumes, COALESCE(w.n_packs, 1) AS n_packs,
    LAST_VALUE(w.volume_ml IGNORE NULLS) OVER (PARTITION BY s.item_id ORDER BY s.week_start
                                            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS volume_ml,
    LAST_VALUE(w.pack IGNORE NULLS)   OVER (PARTITION BY s.item_id ORDER BY s.week_start
                                            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS pack
  FROM spine s
  LEFT JOIN `${project}.${dataset}.stg_item_week` w USING (item_id, week_start)
)
SELECT
  f.*,
  d.family,
  SAFE_DIVIDE(f.cost, LAG(f.cost) OVER w) - 1                              AS cost_pct_change,
  LN(SAFE_DIVIDE(f.cost, LAG(f.cost) OVER w))                              AS dln_cost,
  AVG(f.bottles) OVER (PARTITION BY f.item_id ORDER BY f.week_start ROWS BETWEEN 7 PRECEDING AND CURRENT ROW) AS bottles_ma8
FROM filled f
JOIN `${project}.${dataset}.dim_item` d USING (item_id)
WINDOW w AS (PARTITION BY f.item_id ORDER BY f.week_start);

-- name: create_item_year_tier
-- Price tier = tercile of cost-per-liter within (family, size band, year) among items selling >= 52 bottles
-- that year. Banding by size keeps 50ml minis (high cost per liter) from being labelled "Premium":
-- tiers compare a SKU with same-size peers in its category.
CREATE OR REPLACE TABLE `${project}.${dataset}.item_year_tier` AS
WITH iy AS (
  SELECT item_id, family, EXTRACT(YEAR FROM week_start) AS year,
         CASE WHEN APPROX_TOP_COUNT(volume_ml, 1)[OFFSET(0)].value <= 200 THEN 'mini (<=200ml)'
              WHEN APPROX_TOP_COUNT(volume_ml, 1)[OFFSET(0)].value <= 500 THEN 'half (201-500ml)'
              WHEN APPROX_TOP_COUNT(volume_ml, 1)[OFFSET(0)].value <= 1000 THEN 'standard (501-1000ml)'
              ELSE 'large (>1000ml)' END AS size_band,
         APPROX_QUANTILES(cost / (volume_ml / 1000), 2)[OFFSET(1)] AS cost_per_liter,
         SUM(bottles) AS year_bottles
  FROM `${project}.${dataset}.panel_item_week`
  WHERE volume_ml > 0 AND family != 'OTHER'
  GROUP BY 1, 2, 3
  HAVING SUM(bottles) >= 52
)
SELECT item_id, family, year, size_band, cost_per_liter, year_bottles,
       CASE NTILE(3) OVER (PARTITION BY family, size_band, year ORDER BY cost_per_liter)
         WHEN 1 THEN 'Value' WHEN 2 THEN 'Mid' ELSE 'Premium' END AS tier
FROM iy;

-- name: create_store_tier_item_week
-- Store-tier slice for heterogeneity: stores split into terciles by 2017+ total bottles.
CREATE OR REPLACE TABLE `${project}.${dataset}.stg_store_tier_item_week`
CLUSTER BY item_id AS
WITH st AS (
  SELECT store_number,
         CASE NTILE(3) OVER (ORDER BY SUM(bottles_sold)) WHEN 1 THEN 'Small' WHEN 2 THEN 'Medium' ELSE 'Large' END AS store_tier
  FROM `${source}` WHERE date >= '2017-01-02' GROUP BY store_number
)
SELECT s.item_number AS item_id, DATE_TRUNC(s.date, WEEK(MONDAY)) AS week_start, st.store_tier,
       SUM(s.bottles_sold) AS bottles_net
FROM `${source}` s JOIN st USING (store_number)
WHERE s.date >= '2017-01-02' AND s.state_bottle_cost > 0
GROUP BY 1, 2, 3;

-- name: assert_no_duplicate_keys
SELECT 'stg_item_week' AS tbl, COUNT(*) - COUNT(DISTINCT CONCAT(item_id, '|', CAST(week_start AS STRING))) AS n_duplicate_keys
FROM `${project}.${dataset}.stg_item_week`
UNION ALL
SELECT 'panel_item_week', COUNT(*) - COUNT(DISTINCT CONCAT(item_id, '|', CAST(week_start AS STRING)))
FROM `${project}.${dataset}.panel_item_week`;

-- name: assert_spine_complete
-- Each item's panel must have exactly one row per week between first and last week.
SELECT COUNTIF(n_rows != expected) AS n_items_with_gaps, COUNT(*) AS n_items, SUM(n_rows) AS panel_rows
FROM (
  SELECT p.item_id, COUNT(*) AS n_rows, DATE_DIFF(d.last_week, d.first_week, WEEK) + 1 AS expected
  FROM `${project}.${dataset}.panel_item_week` p JOIN `${project}.${dataset}.dim_item` d USING (item_id)
  GROUP BY p.item_id, d.last_week, d.first_week
);

-- name: price_outlier_audit
-- Week-over-week cost jumps > +100% or drops > -50% (likely data entry errors or SKU re-use).
SELECT
  COUNTIF(cost_pct_change IS NOT NULL)        AS n_weekly_price_obs,
  COUNTIF(ABS(cost_pct_change) > 0.01)        AS n_price_changes,
  COUNTIF(cost_pct_change > 1.0)              AS n_jumps_over_100pct,
  COUNTIF(cost_pct_change < -0.5)             AS n_drops_over_50pct,
  COUNT(DISTINCT IF(cost_pct_change > 1.0 OR cost_pct_change < -0.5, item_id, NULL)) AS n_items_flagged
FROM `${project}.${dataset}.panel_item_week`;

-- name: stage_row_counts
SELECT 'source rows (all years)' AS stage, COUNT(*) AS n FROM `${source}`
UNION ALL SELECT 'source rows 2017+ with cost > 0', COUNT(*) FROM `${source}` WHERE date >= '2017-01-02' AND state_bottle_cost > 0
UNION ALL SELECT 'stg_item_week rows (item-weeks with orders)', COUNT(*) FROM `${project}.${dataset}.stg_item_week`
UNION ALL SELECT 'dim_item rows (items)', COUNT(*) FROM `${project}.${dataset}.dim_item`
UNION ALL SELECT 'panel_item_week rows (zero-filled)', COUNT(*) FROM `${project}.${dataset}.panel_item_week`
UNION ALL SELECT 'panel zero-order weeks', COUNTIF(bottles = 0) FROM `${project}.${dataset}.panel_item_week`
UNION ALL SELECT 'items flagged sku_split', COUNTIF(sku_split_flag) FROM `${project}.${dataset}.dim_item`
UNION ALL SELECT 'item-weeks with extreme returns (< -100 bottles in a line)', COUNTIF(n_extreme_returns > 0) FROM `${project}.${dataset}.panel_item_week`;

-- name: family_summary
SELECT family, COUNT(*) AS n_items, SUM(lifetime_bottles) AS bottles_2017_on
FROM `${project}.${dataset}.dim_item` GROUP BY family ORDER BY bottles_2017_on DESC;

-- name: weekly_total_volume
SELECT week_start, SUM(bottles) AS bottles, COUNTIF(price_observed) AS n_items_ordered
FROM `${project}.${dataset}.panel_item_week` GROUP BY week_start ORDER BY week_start;
