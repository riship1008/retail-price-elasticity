"""Econometric validation & sensitivity suite (P4).

1. Parallel trends: joint Wald test of b_{-8..-4} = 0.
2. Anticipation / stockpiling: lift at k=-2,-1 and drawdown at k=+1,+2.
3. In-time placebo: fake shock 12 weeks early, on cohorts whose prices were flat over [-20,-1].
4. In-space placebo: fake shocks assigned to cross-family control SKUs, 200 permutations.
5. SUTVA bias audit: same-family (substitution-contaminated) controls vs cross-family controls.
6. Sensitivities: no seasonal matching, winsorized outcomes, placebo-eligible subsample.

Usage: python -m elasticity.validation
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .did_estimator import (RESULTS, elasticity_row, fit_event_study, fit_pooled, load_panel, prep)

N_PERM = 200
PLACEBO_SHIFT = 12


def steady_pooled_sample(d: pd.DataFrame) -> pd.DataFrame:
    """Pre weeks [-8,-3] vs steady-state weeks [+5,+12] (drops the anticipation/stockpiling weeks)."""
    return d[d.k.between(-config.PRE_WEEKS, config.REF_K) | d.k.between(*config.STEADY)]


def in_time_placebo(full: pd.DataFrame) -> dict:
    flags = pd.read_parquet(config.DATA_DIR / "mart_unit_ext_flags.parquet")
    ok = flags[flags.ext_flat][["cohort_id", "role", "item_id"]]
    d = full.merge(ok, on=["cohort_id", "role", "item_id"])
    d = d[d.cohort_placebo_eligible & d.k.between(-config.PLACEBO_PRE_WEEKS, config.REF_K)].copy()
    # keep cohorts whose treated unit and >=1 control survived the extended-flatness filter
    keep = d.groupby("cohort_id").role.agg(lambda r: {"treated", "control"} <= set(r))
    d = d[d.cohort_id.isin(keep[keep].index)].copy()
    d["k"] = d.k + PLACEBO_SHIFT                       # fake shock at real k = -12
    d = prep(d, {"treat": ["treated"]}, ["control"])
    es = fit_event_study(d)["treat"]
    hi = config.REF_K + PLACEBO_SHIFT - 1              # fake post window ends before real k = -2
    steady = es.elasticity(config.STEADY[0], hi)
    allpost = es.elasticity(0, hi)
    return {"n_cohorts": int(d.cohort_id.nunique()), "fake_window": f"k'=+{config.STEADY[0]}..+{hi}",
            "steady": steady, "all_post": allpost, "table": es.table()}


def in_space_placebo(panel: pd.DataFrame, n_perm: int = N_PERM, seed: int = 42) -> dict:
    d0 = steady_pooled_sample(panel)
    true_b, true_se = fit_pooled(prep(d0, {"treat": ["treated"]}, ["control"]), post_lo=config.STEADY[0])
    ctrl = d0[d0.role == "control"]
    units = ctrl[["cohort_id", "item_id"]].drop_duplicates()
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_perm):
        fake = units.groupby("cohort_id").sample(1, random_state=int(rng.integers(1 << 31)))
        x = ctrl.merge(fake.assign(treat=1), on=["cohort_id", "item_id"], how="left")
        x["treat"] = x.treat.fillna(0).astype(int)
        x["unit"] = x.cohort_id + "|" + x.item_id
        x["cw"] = x.cohort_id + "|" + x.k.astype(str)
        draws.append(fit_pooled(x, post_lo=config.STEADY[0])[0])
    draws = np.array(draws)
    return {"true_beta": true_b, "true_se": true_se, "placebo_betas": draws,
            "perm_p": float((np.abs(draws) >= abs(true_b)).mean()),
            "placebo_sd": float(draws.std(ddof=1)), "placebo_mean": float(draws.mean())}


def control_variant(full: pd.DataFrame, control_role: str, winsor: float | None = None) -> dict:
    d = prep(full, {"treat": ["treated"]}, [control_role])
    if winsor:
        d["bottles"] = np.minimum(d.bottles, winsor * d.pre_mean_bottles)
    es = fit_event_study(d)["treat"]
    return {"es": es, "steady": es.elasticity(*config.STEADY), "short": es.elasticity(*config.SHORT_RUN),
            "wald": es.wald_pre()}


def main() -> None:
    full = load_panel(["treated", "control", "control_same", "control_noseason"],
                      k_min=-config.PLACEBO_PRE_WEEKS)
    main_win = full[full.k >= -config.PRE_WEEKS]
    panel = main_win[main_win.role.isin(["treated", "control"])]

    print("Primary + control variants ...")
    variants = {
        "Primary: cross-family controls, seasonal match": control_variant(main_win, "control"),
        "SUTVA-contaminated: same-family controls": control_variant(main_win, "control_same"),
        "Cross-family controls, no seasonal match": control_variant(main_win, "control_noseason"),
        "Primary, outcomes winsorized at 10x pre-mean": control_variant(main_win, "control", winsor=10),
    }
    prim = variants["Primary: cross-family controls, seasonal match"]
    sutva = variants["SUTVA-contaminated: same-family controls"]
    es = prim["es"]

    # robustness table
    rob = [{"specification": k, "steady_elasticity": v["steady"]["elasticity"], "steady_ci_lo": v["steady"]["ci_lo"],
            "steady_ci_hi": v["steady"]["ci_hi"], "short_run_elasticity": v["short"]["elasticity"],
            "pretrend_p": v["wald"]["wald_p"]} for k, v in variants.items()]

    print("In-time placebo ...")
    itp = in_time_placebo(full)
    itp["table"].to_csv(RESULTS / "placebo_in_time_coefs.csv", index=False)
    # same cohorts, real shock, for comparability
    print(f"In-space placebo ({N_PERM} permutations) ...")
    isp = in_space_placebo(panel)
    pd.DataFrame({"placebo_beta": isp["placebo_betas"]}).to_csv(RESULTS / "placebo_in_space_draws.csv", index=False)

    ant_b, ant_se = es.window(-2, -1)
    dd_b, dd_se = es.window(1, 2)
    sutva_bias = sutva["steady"]["elasticity"] - prim["steady"]["elasticity"]
    summary = [
        {"check": "Parallel pre-trends (joint Wald, k=-8..-4)",
         "statistic": f"chi2({prim['wald']['wald_df']}) = {prim['wald']['wald_chi2']:.2f}",
         "p_value": prim["wald"]["wald_p"],
         "verdict": "Pass" if prim["wald"]["wald_p"] >= 0.05 else "Fail (diagnosed)"},
        {"check": "Anticipation: volume lift at k=-2,-1",
         "statistic": f"{np.expm1(ant_b):+.1%} (95% CI {np.expm1(ant_b - 1.96 * ant_se):+.1%} to {np.expm1(ant_b + 1.96 * ant_se):+.1%})",
         "p_value": elasticity_row(ant_b, ant_se, 1)["p_value"],
         "verdict": "No detectable stockpiling" if abs(ant_b / ant_se) < 1.96 else "Stockpiling detected"},
        {"check": "Post-hike drawdown at k=+1,+2",
         "statistic": f"{np.expm1(dd_b):+.1%} (95% CI {np.expm1(dd_b - 1.96 * dd_se):+.1%} to {np.expm1(dd_b + 1.96 * dd_se):+.1%})",
         "p_value": elasticity_row(dd_b, dd_se, 1)["p_value"],
         "verdict": "No detectable drawdown" if abs(dd_b / dd_se) < 1.96 else ("Drawdown detected" if dd_b < 0 else "Short-run lift (no drawdown)")},
        {"check": f"In-time placebo (fake shock 12 wks early, {itp['n_cohorts']} cohorts)",
         "statistic": f"placebo elasticity {itp['steady']['elasticity']:+.2f} (95% CI {itp['steady']['ci_lo']:+.2f} to {itp['steady']['ci_hi']:+.2f})",
         "p_value": itp["steady"]["p_value"],
         "verdict": "Pass" if itp["steady"]["p_value"] >= 0.05 else "Fail (diagnosed)"},
        {"check": f"In-space placebo ({N_PERM} fake shocks on control SKUs)",
         "statistic": f"true steady beta {isp['true_beta']:+.3f} vs placebo SD {isp['placebo_sd']:.3f}",
         "p_value": isp["perm_p"],
         "verdict": "Effect outside placebo distribution" if isp["perm_p"] < 0.05 else "Effect within placebo noise"},
        {"check": "SUTVA bias audit (same-family minus cross-family controls)",
         "statistic": f"steady elasticity {sutva['steady']['elasticity']:+.2f} vs {prim['steady']['elasticity']:+.2f} (bias {sutva_bias:+.2f})",
         "p_value": np.nan,
         "verdict": "Same-family controls overstate sensitivity" if sutva_bias < 0 else "Same-family controls understate sensitivity"},
    ]
    pd.DataFrame(summary).to_csv(RESULTS / "validation_summary.csv", index=False)
    pd.DataFrame(rob).to_csv(RESULTS / "robustness.csv", index=False)
    pd.concat([v["es"].table().assign(specification=k) for k, v in variants.items()]).to_csv(
        RESULTS / "event_study_variants.csv", index=False)
    pd.DataFrame([{"true_beta": isp["true_beta"], "true_se": isp["true_se"], "perm_p": isp["perm_p"],
                   "placebo_mean": isp["placebo_mean"], "placebo_sd": isp["placebo_sd"],
                   "in_time_n_cohorts": itp["n_cohorts"],
                   **{f"in_time_{k}": v for k, v in itp["steady"].items()},
                   "sutva_bias": sutva_bias}]).to_csv(RESULTS / "validation_stats.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False))
    print(pd.DataFrame(rob).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
