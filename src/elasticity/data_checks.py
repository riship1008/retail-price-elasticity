"""Automated assertions on the exported BigQuery marts (P1/P2 quality gates).

Usage: python -m elasticity.data_checks      (exits non-zero on any failed assertion)
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from . import config

ROLES = {"treated", "control", "control_noseason", "control_same", "rival"}


def load() -> dict[str, pd.DataFrame]:
    return {n: pd.read_parquet(config.DATA_DIR / f"{n}.parquet")
            for n in ["mart_stacked_panel", "int_price_shocks", "int_control_match", "mart_unit_ext_flags"]}


def run_checks(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    crit = config.criteria()
    m, s, c = t["mart_stacked_panel"], t["int_price_shocks"], t["int_control_match"]
    main = m[m.k.between(-config.PRE_WEEKS, config.POST_WEEKS)].sort_values(["cohort_id", "role", "item_id", "k"])
    per_unit = main.groupby(["cohort_id", "role", "item_id"]).size()
    treated_flat = main[main.role == "treated"].groupby("cohort_id")
    ctrl = main[main.role != "treated"]
    ctrl_base = ctrl[ctrl.k == -1].set_index(["cohort_id", "role", "item_id"]).cost
    ctrl_dev = (ctrl.groupby(["cohort_id", "role", "item_id"]).cost.agg(["min", "max"])
                .join(ctrl_base.rename("base")))
    pre = main[(main.role == "treated") & main.k.between(-config.PRE_WEEKS, -1)]
    post = main[(main.role == "treated") & main.k.between(0, config.POST_WEEKS)]
    tol = crit["stab_tol"] + 1e-9

    checks = [
        ("no duplicate (cohort, role, item, k) keys",
         int(m.duplicated(["cohort_id", "role", "item_id", "k"]).sum()) == 0),
        ("every unit has all 21 weeks of the [-8,+12] window",
         bool((per_unit == config.PRE_WEEKS + config.POST_WEEKS + 1).all())),
        ("no missing or negative outcomes (zero-filled, floored at 0)",
         bool(main.bottles.notna().all() and (main.bottles >= 0).all())),
        ("roles are the expected set", set(m.role.unique()) <= ROLES),
        ("one shock (treated unit) per cohort", bool((s.groupby("cohort_id").size() == 1).all())),
        (f"all shocks within pre-registered size [{crit['min_shock']:.0%}, {crit['max_shock']:.0%}]",
         bool(s["pct_change"].between(crit["min_shock"] - 1e-9, crit["max_shock"] + 1e-9).all())),
        ("treated price stable +/-1% over [-8,-1] (vs old price)",
         bool(pre.groupby("cohort_id").cost.agg(lambda x: x.max() / x.iloc[-1] - 1).abs().max() <= tol
              and pre.groupby("cohort_id").cost.agg(lambda x: x.min() / x.iloc[-1] - 1).abs().max() <= tol)),
        ("treated price stable +/-1% over [0,+12] (vs new price)",
         bool(post.groupby("cohort_id").cost.agg(lambda x: (x / x.iloc[0] - 1).abs().max()).max() <= tol)),
        ("control/rival prices flat +/-1% over whole window",
         bool(((ctrl_dev["max"] / ctrl_dev["base"] - 1).abs().max() <= tol)
              and ((ctrl_dev["min"] / ctrl_dev["base"] - 1).abs().max() <= tol))),
        ("primary controls never share the treated family (SUTVA)",
         bool((main[main.role.isin(["control", "control_noseason"])].family
               != main[main.role.isin(["control", "control_noseason"])].cohort_family).all())),
        ("same-family controls and rivals share the treated family",
         bool((main[main.role.isin(["control_same", "rival"])].family
               == main[main.role.isin(["control_same", "rival"])].cohort_family).all())),
        ("rivals share bottle size and tier with the treated SKU",
         _rivals_match(main)),
        (f"exactly {crit['n_controls']} primary controls per cohort",
         bool((c[c.role == "control"].groupby("cohort_id").size() == crit["n_controls"]).all())),
        (f"pre-period volume >= {crit['min_pre_bottles']} bottles/week for all shocks",
         bool((s.pre_mean_bottles >= crit["min_pre_bottles"]).all())),
    ]
    out = pd.DataFrame(checks, columns=["assertion", "passed"])
    return out


def _rivals_match(main: pd.DataFrame) -> bool:
    tr = main[(main.role == "treated") & (main.k == 0)].set_index("cohort_id")[["volume_ml", "tier"]]
    rv = main[(main.role == "rival") & (main.k == 0)].join(tr, on="cohort_id", rsuffix="_t")
    return bool(((rv.volume_ml == rv.volume_ml_t) & (rv.tier == rv.cohort_tier)).all())


def balance_table(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Pre-period balance (SMD vs treated) recomputed locally from the exported tables."""
    s, c = t["int_price_shocks"], t["int_control_match"]
    tr = s.assign(role="treated", cost=s.cost_before)[["role", "pre_mean_log", "pre_trend", "pre_mean_bottles", "cost"]]
    u = pd.concat([tr, c[["role", "pre_mean_log", "pre_trend", "pre_mean_bottles", "cost"]]])
    u["log_cost"] = np.log(u.cost)
    sd = tr.assign(log_cost=np.log(tr.cost))[["pre_mean_log", "pre_trend", "log_cost"]].std()
    g = u.groupby("role").agg(n=("pre_mean_log", "size"), pre_log_volume=("pre_mean_log", "mean"),
                              pre_trend=("pre_trend", "mean"), median_pre_bottles=("pre_mean_bottles", "median"),
                              log_cost=("log_cost", "mean"))
    for col, sdcol in [("pre_log_volume", "pre_mean_log"), ("pre_trend", "pre_trend"), ("log_cost", "log_cost")]:
        g[f"smd_{col}"] = (g[col] - g.loc["treated", col]) / sd[sdcol]
    order = ["treated", "control", "control_noseason", "control_same", "rival"]
    return g.reindex([r for r in order if r in g.index]).round(3).reset_index()


def main() -> int:
    t = load()
    checks = run_checks(t)
    bal = balance_table(t)
    out = config.REPORTS / "results"
    out.mkdir(parents=True, exist_ok=True)
    checks.to_csv(out / "data_checks.csv", index=False)
    bal.to_csv(out / "balance_table.csv", index=False)
    print(checks.to_string(index=False))
    print("\nBalance (SMD vs treated; |SMD| < 0.1 is the usual threshold)\n" + bal.to_string(index=False))
    return 0 if checks.passed.all() else 1


if __name__ == "__main__":
    sys.exit(main())
