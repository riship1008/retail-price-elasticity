"""Collect every headline number into reports/metrics.json (the single source for README, app and resume).

Usage: python -m elasticity.report
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config
from .did_estimator import RESULTS


def _f(x):
    if isinstance(x, (np.floating, float)):
        return None if np.isnan(x) else round(float(x), 4)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def rec(df: pd.DataFrame) -> list[dict]:
    return [{k: _f(v) for k, v in r.items()} for r in df.to_dict("records")]


def main() -> None:
    bo = config.BQ_OUT
    cov = pd.read_csv(bo / "01_explore_schema__row_count_and_coverage.csv").iloc[0]
    markup = pd.read_csv(bo / "01_explore_schema__statutory_markup_by_year.csv")
    stages = pd.read_csv(bo / "02_stg_transactions__stage_row_counts.csv").set_index("stage").n
    funnel = pd.read_csv(bo / "03_int_price_shocks__shock_funnel.csv")
    shocks = pd.read_parquet(config.DATA_DIR / "int_price_shocks.parquet")
    el = pd.read_csv(RESULTS / "elasticities.csv")
    diag = pd.read_csv(RESULTS / "event_study_diagnostics.csv")
    val = pd.read_csv(RESULTS / "validation_summary.csv")
    vstats = pd.read_csv(RESULTS / "validation_stats.csv").iloc[0]
    rob = pd.read_csv(RESULTS / "robustness.csv")
    sub = pd.read_csv(RESULTS / "substitution.csv")
    play = pd.read_csv(RESULTS / "playbook.csv")
    simsum = pd.read_csv(RESULTS / "simulator_summary.csv").iloc[0]
    checks = pd.read_csv(RESULTS / "data_checks.csv")
    bal = pd.read_csv(RESULTS / "balance_table.csv")
    bytes_ = json.loads((bo / "_bytes_processed.json").read_text())

    def est(seg, name):
        r = el[(el.segment == seg) & el.estimate.str.startswith(name)].iloc[0]
        return {k: _f(r[k]) for k in ["elasticity", "se", "ci_lo", "ci_hi", "pct_dq", "p_value", "n_shocks"]}

    tiers = {t: est(t, "Steady") for t in ["Value", "Mid", "Premium"]}
    fams = {f: est(f, "Steady") for f in ["VODKA", "WHISKEY", "LIQUEUR", "RUM", "TEQUILA", "BRANDY", "GIN"]}
    all_sub = sub[sub.segment == "All shocks"].iloc[0]
    raise_rows = play[play.portfolio_action.str.startswith("Raise")]
    m = {
        "data": {
            "source_rows": int(cov.n_rows), "min_date": cov.min_date, "max_date": cov.max_date,
            "n_stores": int(cov.n_stores), "n_items_all_years": int(cov.n_items),
            "rows_2017_on": int(stages["source rows 2017+ with cost > 0"]),
            "panel_rows": int(stages["panel_item_week rows (zero-filled)"]),
            "panel_zero_weeks": int(stages["panel zero-order weeks"]),
            "panel_items": int(stages["dim_item rows (items)"]),
            "markup_share_exact_2017_on": _f(np.average(markup.loc[markup.year >= 2017, "share_exact_1_5x"],
                                                        weights=markup.loc[markup.year >= 2017, "n_rows"])),
            "bigquery_gb_processed_last_run": round(sum(bytes_.values()), 1),
        },
        "shocks": {
            "n_shocks": int(len(shocks)), "n_items": int(shocks.item_id.nunique()),
            "n_shock_weeks": int(shocks.shock_week.nunique()),
            "mean_pct_change": _f(shocks["pct_change"].mean()), "median_pct_change": _f(shocks["pct_change"].median()),
            "funnel": rec(funnel), "first_shock": str(shocks.shock_week.min().date()),
            "last_shock": str(shocks.shock_week.max().date()),
        },
        "quality": {"assertions_passed": int(checks.passed.sum()), "assertions_total": int(len(checks)),
                    "max_abs_smd_primary_controls": _f(bal.loc[bal.role == "control", ["smd_pre_log_volume", "smd_pre_trend", "smd_log_cost"]].abs().max().max())},
        "elasticity": {
            "all_naive": est("All shocks", "Naive"), "all_short_run": est("All shocks", "Short-run"),
            "all_steady": est("All shocks", "Steady"), "all_donut": est("All shocks", "Donut"),
            "by_tier_steady": tiers, "by_family_steady": fams,
            "n_family_tier_cells": int((el.segment_type == "Family x Tier").sum() / 4),
            "mid_premium_vs_value_ratio": _f(np.mean([tiers["Mid"]["elasticity"], tiers["Premium"]["elasticity"]]) / tiers["Value"]["elasticity"]),
        },
        "validation": {
            "table": rec(val),
            "pretrend_p": _f(diag.loc[diag.segment == "All shocks", "wald_p"].iloc[0]),
            "in_time_placebo_elasticity": _f(vstats.in_time_elasticity), "in_time_placebo_p": _f(vstats.in_time_p_value),
            "in_time_n_cohorts": int(vstats.in_time_n_cohorts),
            "in_space_perm_p": _f(vstats.perm_p), "in_space_true_beta": _f(vstats.true_beta),
            "in_space_placebo_sd": _f(vstats.placebo_sd), "sutva_bias": _f(vstats.sutva_bias),
            "robustness": rec(rob),
        },
        "substitution": {
            "cross_elasticity": _f(all_sub.cross_elasticity), "cross_ci_lo": _f(all_sub.cross_ci_lo),
            "cross_ci_hi": _f(all_sub.cross_ci_hi), "cross_p": _f(all_sub.cross_p_value),
            "rival_pct_change_per_sku": _f(all_sub.rival_pct_change_per_sku),
            "focal_pct_change": _f(all_sub.focal_pct_change),
            "rivals_per_cohort": _f(all_sub.rivals_per_cohort),
            "share_concurrent_same_family": _f(all_sub.share_concurrent_same_family),
            "recapture_identified": bool(all_sub.rival_change_lo > 0),
            "by_family": rec(sub[["segment", "n_cohorts", "own_elasticity", "cross_elasticity", "cross_ci_lo",
                                  "cross_ci_hi", "focal_change_bottles_wk", "rival_change_bottles_wk",
                                  "recapture_point", "recapture_lo", "recapture_hi"]]),
        },
        "simulator": {
            **{k: _f(v) for k, v in simsum.items()},
            "raise_segments": [f"{r.family.title()} · {r.tier}" for r in raise_rows.itertuples()],
            "playbook": rec(play),
        },
    }
    config.METRICS.write_text(json.dumps(m, indent=1, default=str))
    print(json.dumps({k: m[k] for k in ["data", "quality"]}, indent=1, default=str))
    print("steady:", m["elasticity"]["all_steady"], "\nraise:", m["simulator"]["raise_segments"])


if __name__ == "__main__":
    main()
