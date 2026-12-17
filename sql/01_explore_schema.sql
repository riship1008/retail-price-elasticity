-- 01 · Day-1 verification checks on the raw Iowa wholesale order log.
-- Everything here reads the public source table once per query, touching only the columns it needs.

-- name: row_count_and_coverage
SELECT
  COUNT(*)                         AS n_rows,
  MIN(date)                        AS min_date,
  MAX(date)                        AS max_date,
  COUNT(DISTINCT store_number)     AS n_stores,
  COUNT(DISTINCT item_number)      AS n_items,
  COUNT(DISTINCT category_name)    AS n_category_names,
  SUM(bottles_sold)                AS total_bottles,
  ROUND(SUM(sale_dollars) / 1e9, 3) AS total_sales_billion_usd
FROM `${source}`;

-- name: null_rates
SELECT
  ROUND(COUNTIF(date IS NULL)              / COUNT(*), 6) AS null_date,
  ROUND(COUNTIF(store_number IS NULL)      / COUNT(*), 6) AS null_store,
  ROUND(COUNTIF(zip_code IS NULL)          / COUNT(*), 6) AS null_zip,
  ROUND(COUNTIF(item_number IS NULL)       / COUNT(*), 6) AS null_item,
  ROUND(COUNTIF(category_name IS NULL)     / COUNT(*), 6) AS null_category,
  ROUND(COUNTIF(bottle_volume_ml IS NULL)  / COUNT(*), 6) AS null_volume,
  ROUND(COUNTIF(pack IS NULL)              / COUNT(*), 6) AS null_pack,
  ROUND(COUNTIF(state_bottle_cost IS NULL) / COUNT(*), 6) AS null_cost,
  ROUND(COUNTIF(state_bottle_retail IS NULL) / COUNT(*), 6) AS null_retail,
  ROUND(COUNTIF(bottles_sold IS NULL)      / COUNT(*), 6) AS null_bottles
FROM `${source}`;

-- name: statutory_markup_by_year
-- Iowa ABD's statutory markup: state_bottle_retail = 1.5 * state_bottle_cost (rounded to the cent).
SELECT
  EXTRACT(YEAR FROM date)                                                     AS year,
  COUNT(*)                                                                    AS n_rows,
  ROUND(AVG(SAFE_DIVIDE(state_bottle_retail, state_bottle_cost)), 4)          AS mean_retail_to_cost,
  ROUND(COUNTIF(ABS(state_bottle_retail - 1.5 * state_bottle_cost) <= 0.011) / COUNT(*), 4) AS share_exact_1_5x,
  ROUND(COUNTIF(ABS(SAFE_DIVIDE(state_bottle_retail, state_bottle_cost) - 1.5) <= 0.01) / COUNT(*), 4) AS share_within_1pct
FROM `${source}`
WHERE state_bottle_cost > 0
GROUP BY year
ORDER BY year;

-- name: returns_and_negatives
SELECT
  COUNTIF(bottles_sold < 0)                                AS n_negative_rows,
  ROUND(COUNTIF(bottles_sold < 0) / COUNT(*), 6)           AS share_negative_rows,
  -SUM(IF(bottles_sold < 0, bottles_sold, 0))              AS returned_bottles,
  ROUND(-SUM(IF(bottles_sold < 0, bottles_sold, 0)) / SUM(IF(bottles_sold > 0, bottles_sold, 0)), 6) AS returned_share_of_gross,
  MIN(bottles_sold)                                        AS min_bottles,
  COUNTIF(bottles_sold = 0)                                AS n_zero_rows,
  COUNTIF(state_bottle_cost <= 0)                          AS n_nonpositive_cost
FROM `${source}`;

-- name: within_week_price_dispersion
-- How often does one item carry more than one wholesale cost inside a single week?
-- (ABD price lists change on discrete dates, so this should be rare and concentrated at list boundaries.)
WITH iw AS (
  SELECT item_number, DATE_TRUNC(date, WEEK(MONDAY)) AS week_start,
         COUNT(DISTINCT state_bottle_cost) AS n_prices
  FROM `${source}`
  WHERE state_bottle_cost > 0
  GROUP BY 1, 2
)
SELECT COUNT(*) AS item_weeks,
       ROUND(COUNTIF(n_prices = 1) / COUNT(*), 4) AS share_single_price,
       ROUND(COUNTIF(n_prices = 2) / COUNT(*), 4) AS share_two_prices,
       ROUND(COUNTIF(n_prices > 2) / COUNT(*), 4) AS share_3plus_prices
FROM iw;

-- name: price_change_day_of_month
-- Day of month on which an item's daily modal cost first differs from its previous order day.
WITH d AS (
  SELECT item_number, date, APPROX_TOP_COUNT(state_bottle_cost, 1)[OFFSET(0)].value AS cost
  FROM `${source}` WHERE state_bottle_cost > 0 GROUP BY 1, 2
), c AS (
  SELECT date, cost, LAG(cost) OVER (PARTITION BY item_number ORDER BY date) AS prev_cost FROM d
)
SELECT EXTRACT(DAY FROM date) AS day_of_month, COUNT(*) AS n_price_changes
FROM c WHERE prev_cost IS NOT NULL AND ABS(cost / prev_cost - 1) > 0.01
GROUP BY 1 ORDER BY 1;

-- name: category_names_top
SELECT category_name, COUNT(DISTINCT item_number) AS n_items, SUM(bottles_sold) AS bottles
FROM `${source}` GROUP BY 1 ORDER BY bottles DESC LIMIT 60;
