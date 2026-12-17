"""Brand substitution & category leakage (P5).

Two PPML event studies per segment, each against the SAME cross-family controls of every cohort:
  focal  = the price-hiked SKU (identical to the primary P3 specification)
  rival  = flat-price same-family, same-size, same-tier SKUs during the focal hike (P3 spec, rivals as treated)
They are fitted separately: in one joint model the ~44 rivals per cohort would dominate the shared
cohort x week fixed effects and move the own-price counterfactual. Draws treat the two steady-state
effects as independent (they share controls, so their true correlation is positive; independence
makes the CI on dR - dF wider, i.e. conservative for that contrast).

Cross-price elasticity  eps_cross = mean(b_rival over k=+5..+12) / mean dlnP_focal
Leakage (steady state, bottles/week):
  dF = sum over shocked SKUs of focal_base * (exp(b_focal) - 1)
  dR = sum over UNIQUE rivals of rival_base * (exp(b_rival) - 1)
  90% of shocks share their week and family with other shocks (ABD list-price waves), so one rival sits in
  several cohorts at once. Rivals are de-duplicated per (family, shock week) so their volume is counted once;
  the rival effect is therefore the response to a same-family price wave, not to a single SKU.
  recaptured by rivals = dR / |dF|,  net category exit = 1 - recaptured
CIs come from 10,000 draws of (b_focal, b_rival) from their joint normal sampling distribution.

Usage: python -m elasticity.substitution
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .did_estimator import FAMILIES, RESULTS, elasticity_row, fit_event_study, load_panel, prep

N_DRAWS = 10_000


def steady_draws(es_f, es_r, n: int = N_DRAWS, seed: int = 7):
    """Draws of (mean steady b_focal, mean steady b_rival) from independent normals."""
    (bf, sf), (br, sr) = es_f.window(*config.STEADY), es_r.window(*config.STEADY)
    mu, S = np.array([bf, br]), np.diag([sf ** 2, sr ** 2])
    return np.random.default_rng(seed).multivariate_normal(mu, S, size=n), mu, S


def analyse(d: pd.DataFrame) -> dict:
    es_f = fit_event_study(d[d.rival == 0])["treat"]
    dr = d[d.treat == 0].copy()
    dr["treat"] = dr.rival
    es_r = fit_event_study(dr)["treat"]
    draws, mu, S = steady_draws(es_f, es_r)
    dlnp = es_f.dlnp
    base = d[d.k == 0]
    focal_base = base[base.treat == 1].pre_mean_bottles.sum()
    rival_base = (base[base.rival == 1].drop_duplicates(["cohort_family", "shock_week", "item_id"])
                  .pre_mean_bottles.sum())
    dF = focal_base * np.expm1(draws[:, 0])
    dR = rival_base * np.expm1(draws[:, 1])
    lost = dF < 0
    recap = np.where(lost, dR / np.abs(dF), np.nan)
    dF_hat, dR_hat = focal_base * np.expm1(mu[0]), rival_base * np.expm1(mu[1])
    q = lambda x, p: float(np.nanpercentile(x, p)) if np.isfinite(x).any() else np.nan
    return {
        "es_f": es_f, "es_r": es_r,
        "n_cohorts": int(d.cohort_id.nunique()),
        "n_family_weeks": int(base[base.treat == 1][["cohort_family", "shock_week"]].drop_duplicates().shape[0]),
        "unique_rivals": int(base[base.rival == 1].drop_duplicates(["cohort_family", "shock_week", "item_id"]).shape[0]),
        "rivals_per_cohort": float(base[base.rival == 1].groupby("cohort_id").size().mean()),
        "own": elasticity_row(mu[0], np.sqrt(S[0, 0]), dlnp),
        "cross": elasticity_row(mu[1], np.sqrt(S[1, 1]), dlnp),
        "focal_pct_change": float(np.expm1(mu[0])), "rival_pct_change_per_sku": float(np.expm1(mu[1])),
        "focal_base_bottles_wk": focal_base, "rival_base_bottles_wk": rival_base,
        "focal_change_bottles_wk": dF_hat, "focal_change_lo": q(dF, 2.5), "focal_change_hi": q(dF, 97.5),
        "rival_change_bottles_wk": dR_hat, "rival_change_lo": q(dR, 2.5), "rival_change_hi": q(dR, 97.5),
        "p_focal_lost_volume": float(lost.mean()),
        "recapture_point": dR_hat / abs(dF_hat) if dF_hat < 0 else np.nan,
        "recapture_median": q(recap, 50), "recapture_lo": q(recap, 2.5), "recapture_hi": q(recap, 97.5),
        "net_exit_point": 1 - dR_hat / abs(dF_hat) if dF_hat < 0 else np.nan,
    }


def concurrency(d: pd.DataFrame) -> float:
    """Share of shocks whose (family, week) also contains another shock."""
    t = d[(d.treat == 1) & (d.k == 0)]
    n = t.groupby(["cohort_family", "shock_week"]).cohort_id.transform("nunique")
    return float((n > 1).mean())


def main() -> None:
    panel = prep(load_panel(["treated", "rival", "control"]),
                 {"treat": ["treated"], "rival": ["rival"]}, ["control"])
    has_rival = panel.loc[panel.rival == 1, "cohort_id"].unique()
    panel = panel[panel.cohort_id.isin(has_rival)]
    rows, coefs = [], []
    for seg_type, seg in [("All", "All shocks")] + [("Family", f) for f in FAMILIES]:
        d = panel if seg_type == "All" else panel[panel.cohort_family == seg]
        r = analyse(d)
        coefs += [r["es_f"].table().assign(group="Focal (price-hiked)", segment=seg),
                  r["es_r"].table().assign(group="Same-category rivals", segment=seg)]
        row = {"segment_type": seg_type, "segment": seg, "n_cohorts": r["n_cohorts"],
               "rivals_per_cohort": r["rivals_per_cohort"],
               **{f"own_{k}": v for k, v in r["own"].items()},
               **{f"cross_{k}": v for k, v in r["cross"].items()},
               **{k: v for k, v in r.items() if k not in ("es_f", "es_r", "own", "cross", "n_cohorts", "rivals_per_cohort")}}
        row["share_concurrent_same_family"] = concurrency(d)
        rows.append(row)
        print(f"{seg:12s} n={r['n_cohorts']:4d} own={r['own']['elasticity']:+.2f}  cross={r['cross']['elasticity']:+.3f} "
              f"[{r['cross']['ci_lo']:+.3f},{r['cross']['ci_hi']:+.3f}]  dF={r['focal_change_bottles_wk']:+.0f}/wk "
              f"dR={r['rival_change_bottles_wk']:+.0f}/wk  recapture={r['recapture_point']:.2f} "
              f"[{r['recapture_lo']:.2f},{r['recapture_hi']:.2f}]  P(lost)={r['p_focal_lost_volume']:.2f}")
    pd.DataFrame(rows).to_csv(RESULTS / "substitution.csv", index=False)
    pd.concat(coefs).to_csv(RESULTS / "substitution_event_study.csv", index=False)


if __name__ == "__main__":
    main()
