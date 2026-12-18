"""Risk-adjusted portfolio profit simulator (P6). ALL OUTPUTS ARE SIMULATED.

Scenario: the price of one family x tier segment changes by dP (applied to every SKU in it, as in an ABD
price-list wave); the rest of the same family keeps its price.

  focal units     Q1 = Q0 * (1 + dP) ** eps_own          (steady-state own-price elasticity)
  rest of family  R1 = R0 * (1 + dP) ** eps_cross        (cross elasticity measured on flat-price rivals)
  gross margin    m on the wholesale price P (unit cost c = P * (1 - m)); default m = 1 - 1/1.5, the share
                  of the state's 1.5x statutory markup, measured in 01_explore_schema
  standalone dGP  = Q1 * (P(1+dP) - c) - Q0 * (P - c)
  portfolio  dGP  = standalone + m * P_rest * (R1 - R0)

Segment elasticities: family x tier steady-state estimates shrunk toward their family estimate by
empirical Bayes (between-cell variance tau^2 by DerSimonian-Laird, which weights cells by precision),
because the 21 cells are noisy (12-179 shocks).
Decision gate: a segment can only be "Raise price (high confidence)" if its evidence is decision-grade:
>= 30 shocks AND its own pre-trend Wald test passes (p >= 0.05); otherwise "Hold (insufficient evidence)".
Uncertainty: 10,000 draws of eps_own ~ N(eps_EB, se_EB^2), eps_cross ~ N(eps_x, se_x^2) per scenario.

Usage: python -m elasticity.profit_simulator
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
RESULTS = config.REPORTS / "results"

N_SIMS = 10_000
GRID = np.round(np.arange(-0.15, 0.2001, 0.01), 2)
RAISE_CONF, DISCOUNT_CONF = 0.90, 0.50
HEADLINE_DP = 0.10   # in-support scenario (observed shocks: +5..+25%, mean ~+9%); the +20% grid ceiling binds
                     # whenever demand is inelastic, so the "optimum" there is a corner, not an interior optimum


def statutory_margin() -> float:
    m = pd.read_csv(config.BQ_OUT / "01_explore_schema__statutory_markup_by_year.csv")
    ratio = float(np.average(m.loc[m.year >= 2017, "mean_retail_to_cost"], weights=m.loc[m.year >= 2017, "n_rows"]))
    return 1 - 1 / ratio


def shrink_cells(el: pd.DataFrame) -> pd.DataFrame:
    st = el[el.estimate.str.startswith("Steady")]
    fam = st[st.segment_type == "Family"].set_index("segment")[["elasticity", "se"]]
    cells = st[st.segment_type == "Family x Tier"].copy()
    cells[["family", "tier"]] = cells.segment.str.split(" · ", expand=True)
    cells = cells.merge(fam.add_suffix("_family"), left_on="family", right_index=True, how="left")
    dev = cells.elasticity - cells.elasticity_family
    wi = 1 / cells.se ** 2                                    # DerSimonian-Laird
    q_stat = float(np.sum(wi * dev ** 2))
    tau2 = max(0.0, (q_stat - (len(cells) - len(fam))) / float(wi.sum() - (wi ** 2).sum() / wi.sum()))
    w = tau2 / (tau2 + cells.se ** 2)
    cells["shrink_weight"] = w
    cells["eps_eb"] = cells.elasticity_family + w * dev
    cells["se_eb"] = np.sqrt(w * cells.se ** 2 + (1 - w) ** 2 * cells.se_family ** 2)
    cells["tau2"] = tau2
    return cells[["family", "tier", "n_shocks", "elasticity", "se", "elasticity_family", "se_family",
                  "shrink_weight", "eps_eb", "se_eb", "tau2"]]


def build_inputs() -> pd.DataFrame:
    el = pd.read_csv(RESULTS / "elasticities.csv")
    diag = pd.read_csv(RESULTS / "event_study_diagnostics.csv")
    pre_p = diag[diag.segment_type == "Family x Tier"].set_index("segment").wald_p
    sub = pd.read_csv(RESULTS / "substitution.csv").set_index("segment")
    base = pd.read_csv(config.BQ_OUT / "05_mart_stacked_panel__segment_baselines.csv")
    fam_tot = base.groupby("family").agg(fam_bottles=("total_bottles", "sum"))
    base["fam_dollars"] = base.total_bottles * base.wavg_retail
    fam_d = base.groupby("family").fam_dollars.sum()
    x = shrink_cells(el).merge(base, on=["family", "tier"]).join(fam_tot, on="family")
    x["rest_bottles"] = x.fam_bottles - x.total_bottles
    x["rest_price"] = (x.family.map(fam_d) - x.total_bottles * x.wavg_retail) / x.rest_bottles
    x["eps_cross"] = x.family.map(sub.cross_elasticity)
    x["se_cross"] = x.family.map(sub.cross_se)
    x["margin"] = statutory_margin()
    x["pretrend_p"] = (x.family + " · " + x.tier).map(pre_p)
    x["decision_grade"] = (x.n_shocks >= 30) & (x.pretrend_p >= 0.05)
    return x.rename(columns={"total_bottles": "q0_bottles", "wavg_retail": "price"})


def simulate(row: pd.Series | dict, grid=GRID, n: int = N_SIMS, seed: int = 0, margin: float | None = None,
             rival_response: bool = True) -> dict[str, np.ndarray]:
    """Monte Carlo profit change (annual $) for one segment over the price grid -> arrays [n, len(grid)]."""
    rng = np.random.default_rng(seed)
    m = row["margin"] if margin is None else margin
    e_own = rng.normal(row["eps_eb"], row["se_eb"], n)[:, None]
    e_x = rng.normal(row["eps_cross"], row["se_cross"], n)[:, None]
    g = np.asarray(grid)[None, :]
    P, Q0, c = row["price"], row["q0_bottles"], row["price"] * (1 - m)
    q1 = Q0 * (1 + g) ** e_own
    standalone = q1 * (P * (1 + g) - c) - Q0 * (P - c)
    rest = m * row["rest_price"] * row["rest_bottles"] * ((1 + g) ** e_x - 1) if rival_response else 0 * standalone
    return {"standalone": standalone, "portfolio": standalone + rest, "baseline_gp": m * P * Q0}


def summarise(sims: dict, grid=GRID) -> pd.DataFrame:
    out = []
    for kind in ["standalone", "portfolio"]:
        a = sims[kind]
        out.append(pd.DataFrame({"dp": grid, "kind": kind, "mean": a.mean(0), "lo": np.percentile(a, 2.5, 0),
                                 "hi": np.percentile(a, 97.5, 0), "p_positive": (a > 0).mean(0)}))
    return pd.concat(out)


def recommend(summary: pd.DataFrame, kind: str = "portfolio", decision_grade: bool = True) -> dict:
    s = summary[summary.kind == kind].set_index("dp")
    best = float(s["mean"].idxmax())
    p = float(s.loc[best, "p_positive"])
    if not decision_grade:
        action = "Hold (insufficient evidence)"
    elif best >= 0.01 and p >= RAISE_CONF:
        action = "Raise price (high confidence)"
    elif best <= -0.01 and p >= DISCOUNT_CONF:
        action = "Test discount"
    else:
        action = "Hold price"
    return {"best_dp": best, "p_positive": p, "expected_lift": float(s.loc[best, "mean"]),
            "lift_lo": float(s.loc[best, "lo"]), "lift_hi": float(s.loc[best, "hi"]), "action": action}


def main() -> None:
    inputs = build_inputs()
    inputs.to_csv(RESULTS / "simulator_inputs.csv", index=False)
    grids, plays, chosen, headline = [], [], [], []
    for i, r in inputs.iterrows():
        sims = simulate(r, seed=i)
        sm = summarise(sims).assign(family=r.family, tier=r.tier, baseline_gp=sims["baseline_gp"])
        grids.append(sm)
        rec = recommend(sm, "portfolio", bool(r.decision_grade))
        rec_sa = recommend(sm, "standalone", bool(r.decision_grade))
        plays.append({"family": r.family, "tier": r.tier, "n_shocks": r.n_shocks, "pretrend_p": r.pretrend_p,
                      "decision_grade": bool(r.decision_grade), "eps_own_raw": r.elasticity, "eps_own_eb": r.eps_eb,
                      "eps_own_se": r.se_eb, "eps_cross": r.eps_cross, "baseline_gp": sims["baseline_gp"],
                      **{f"portfolio_{k}": v for k, v in rec.items()},
                      **{f"standalone_{k}": v for k, v in rec_sa.items()}})
        j = int(np.where(np.isclose(GRID, rec["best_dp"]))[0][0])
        h = int(np.where(np.isclose(GRID, HEADLINE_DP))[0][0])
        is_raise = rec["action"].startswith("Raise")
        chosen.append(sims["portfolio"][:, j] if is_raise else np.zeros(N_SIMS))
        headline.append(sims["portfolio"][:, h] if is_raise else np.zeros(N_SIMS))
        plays[-1].update({"lift_at_10pct": float(sims["portfolio"][:, h].mean()),
                          "lift_at_10pct_lo": float(np.percentile(sims["portfolio"][:, h], 2.5)),
                          "lift_at_10pct_hi": float(np.percentile(sims["portfolio"][:, h], 97.5)),
                          "p_positive_at_10pct": float((sims["portfolio"][:, h] > 0).mean())})
    play = pd.DataFrame(plays)
    total, total10 = np.sum(chosen, axis=0), np.sum(headline, axis=0)
    play.to_csv(RESULTS / "playbook.csv", index=False)
    pd.concat(grids).to_csv(RESULTS / "simulator_grid.csv", index=False)
    pd.DataFrame([{"n_raise_segments": int(play.portfolio_action.str.startswith("Raise").sum()),
                   "n_hold_segments": int((play.portfolio_action == "Hold price").sum()),
                   "n_insufficient_segments": int(play.portfolio_action.str.contains("insufficient").sum()),
                   "n_discount_segments": int(play.portfolio_action.str.startswith("Test").sum()),
                   "total_expected_lift": float(total.mean()), "total_lo": float(np.percentile(total, 2.5)),
                   "total_hi": float(np.percentile(total, 97.5)), "p_total_positive": float((total > 0).mean()),
                   "headline_dp": HEADLINE_DP, "total_lift_at_10pct": float(total10.mean()),
                   "total_lift_at_10pct_lo": float(np.percentile(total10, 2.5)),
                   "total_lift_at_10pct_hi": float(np.percentile(total10, 97.5)),
                   "p_total_positive_at_10pct": float((total10 > 0).mean()),
                   "baseline_gp_raise_segments": float(play.loc[play.portfolio_action.str.startswith("Raise"), "baseline_gp"].sum()),
                   "margin": float(inputs.margin.iloc[0]), "tau2": float(inputs.tau2.iloc[0]),
                   "n_sims": N_SIMS}]).to_csv(RESULTS / "simulator_summary.csv", index=False)
    cols = ["family", "tier", "n_shocks", "pretrend_p", "eps_own_raw", "eps_own_eb", "eps_own_se", "eps_cross", "portfolio_best_dp", "portfolio_p_positive",
            "portfolio_expected_lift", "portfolio_action", "standalone_best_dp", "standalone_action"]
    print(play[cols].round(3).to_string(index=False))
    print(pd.read_csv(RESULTS / "simulator_summary.csv").T)


if __name__ == "__main__":
    main()
