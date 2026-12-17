"""Unit tests for the elasticity, inference and profit-simulation math (synthetic data, known answers)."""
import numpy as np
import pandas as pd
import pytest

from elasticity import did_estimator as de
from elasticity import profit_simulator as ps


# ------------------------------------------------------------------ synthetic stacked panel
def synthetic_panel(beta=-0.10, n_cohorts=150, n_ctrl=5, seed=1, anticipation=0.0):
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_cohorts):
        season = rng.normal(0, 0.1, 21)                       # cohort-week shock shared by all units
        for u in range(1 + n_ctrl):
            treated = u == 0
            level = np.exp(rng.normal(4, 0.5))
            for j, k in enumerate(range(-8, 13)):
                eff = (beta if (treated and k >= 0) else 0) + (anticipation if (treated and k in (-2, -1)) else 0)
                mu = level * np.exp(season[j] + eff)
                rows.append({"cohort_id": f"c{c}", "role": "treated" if treated else "control",
                             "item_id": f"i{c}_{u}" if not treated else f"t{c}", "k": k,
                             "bottles": rng.poisson(mu), "pre_mean_bottles": level,
                             "cohort_dlnp": 0.1, "cohort_family": "X", "shock_week": pd.Timestamp("2022-01-03")})
    return de.prep(pd.DataFrame(rows), {"treat": ["treated"]}, ["control"])


@pytest.fixture(scope="module")
def panel():
    return synthetic_panel()


def test_ppml_recovers_planted_effect(panel):
    es = de.fit_event_study(panel)["treat"]
    b, se = es.window(5, 12)
    assert abs(b - (-0.10)) < 2.5 * se
    assert se < 0.05
    e = es.elasticity(5, 12)
    assert e["elasticity"] == pytest.approx(b / 0.1)
    assert e["ci_lo"] < -1.0 < e["ci_hi"]                     # true elasticity = -0.10 / 0.10 = -1


def test_pretrend_wald_does_not_reject_under_parallel_trends(panel):
    es = de.fit_event_study(panel)["treat"]
    assert es.wald_pre()["wald_p"] > 0.01


def test_anticipation_is_detected():
    es = de.fit_event_study(synthetic_panel(beta=0.0, anticipation=0.3, seed=3))["treat"]
    b, se = es.window(-2, -1)
    assert b > 0.2 and b / se > 3


def test_pooled_donut_matches_planted_effect(panel):
    b, se = de.fit_pooled(panel, post_lo=3, exclude=(-2, 2))
    assert abs(b + 0.10) < 2.5 * se


def test_naive_estimator_is_unbiased_without_trends(panel):
    r = de.naive_before_after(panel, n_boot=50)
    assert r["ci_lo"] < -1.0 < r["ci_hi"]


# ------------------------------------------------------------------ elasticity algebra
def test_elasticity_row_algebra():
    r = de.elasticity_row(-0.05, 0.02, 0.1)
    assert r["elasticity"] == pytest.approx(-0.5)
    assert r["se"] == pytest.approx(0.2)
    assert r["pct_dq"] == pytest.approx(np.expm1(-0.05))
    assert r["ci_lo"] == pytest.approx(-0.5 - 1.96 * 0.2)


def test_window_average_and_delta_method():
    ks = np.array([-8, -7, -6, -5, -4, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
    beta = np.where(ks >= 5, -0.1, 0.0)
    V = np.eye(len(ks)) * 0.01
    es = de.EventStudy(ks, beta, V, dlnp=0.1, n_obs=0, n_cohorts=0)
    b, se = es.window(5, 12)
    assert b == pytest.approx(-0.1)
    assert se == pytest.approx(np.sqrt(0.01 / 8))            # mean of 8 independent coefficients
    w = es.wald_pre()
    assert w["wald_chi2"] == pytest.approx(0.0) and w["wald_df"] == 5


# ------------------------------------------------------------------ profit simulator
BASE = {"eps_eb": 0.0, "se_eb": 0.0, "eps_cross": 0.0, "se_cross": 0.0, "price": 10.0, "q0_bottles": 1000.0,
        "rest_price": 10.0, "rest_bottles": 2000.0, "margin": 1 / 3}


def test_zero_elasticity_profit_is_pure_price_effect():
    sims = ps.simulate(BASE, grid=[0.0, 0.1], n=10)
    assert sims["standalone"][0, 0] == pytest.approx(0.0)
    assert sims["standalone"][0, 1] == pytest.approx(1000 * 10 * 0.1)   # Q unchanged, +$1 per bottle
    assert np.allclose(sims["portfolio"], sims["standalone"])


def test_elastic_demand_makes_hikes_unprofitable():
    # with margin m, the current price is profit-maximising at eps = -1/m = -3; beyond that, hikes lose money
    row = {**BASE, "eps_eb": -6.0}
    sims = ps.simulate(row, grid=[0.05, 0.10], n=10)
    assert (sims["standalone"] < 0).all()


def test_negative_cross_elasticity_reduces_portfolio_profit():
    row = {**BASE, "eps_cross": -0.5}
    sims = ps.simulate(row, grid=[0.1], n=10)
    assert (sims["portfolio"] < sims["standalone"]).all()


def test_simulation_is_seed_reproducible_and_monotone_when_inelastic():
    row = {**BASE, "eps_eb": -0.5, "se_eb": 0.3, "eps_cross": -0.2, "se_cross": 0.1}
    a, b = ps.simulate(row, seed=5), ps.simulate(row, seed=5)
    assert np.array_equal(a["portfolio"], b["portfolio"])
    mean = ps.summarise(a).query("kind == 'standalone'")["mean"].to_numpy()
    assert np.all(np.diff(mean) > 0)


def test_recommend_respects_decision_gate():
    sm = ps.summarise(ps.simulate({**BASE, "eps_eb": -0.5, "se_eb": 0.1}))
    assert ps.recommend(sm, decision_grade=True)["action"].startswith("Raise")
    assert ps.recommend(sm, decision_grade=False)["action"] == "Hold (insufficient evidence)"


def test_empirical_bayes_shrinkage_bounds():
    rows = []
    for f, fe in [("A", -1.0), ("B", -0.5)]:
        rows.append({"segment_type": "Family", "segment": f, "estimate": "Steady-state", "elasticity": fe,
                     "se": 0.2, "n_shocks": 100})
        for t, (e, s) in zip(["Value", "Mid", "Premium"], [(fe + 0.1, 0.3), (fe - 3, 2.0), (fe, 0.5)]):
            rows.append({"segment_type": "Family x Tier", "segment": f"{f} · {t}", "estimate": "Steady-state",
                         "elasticity": e, "se": s, "n_shocks": 30})
    out = ps.shrink_cells(pd.DataFrame(rows))
    assert (out.shrink_weight.between(0, 1)).all() and (out.tau2 >= 0).all()
    noisy = out[out.tier == "Mid"]
    # a noisy outlier cell is pulled most of the way back to its family estimate
    assert (abs(noisy.eps_eb - noisy.elasticity_family) < abs(noisy.elasticity - noisy.elasticity_family) / 2).all()
