"""Stacked event-study difference-in-differences with PPML (P3).

Model, per segment (all shocks, a family, a tier, or a family x tier cell):

    E[Y_ist] = exp( a_is + g_st + sum_{k != -3} b_k * Treated_is * 1[t - t_s = k] )

a_is: unit-by-cohort fixed effects; g_st: calendar-week-by-cohort fixed effects (cohort x k);
Poisson pseudo-maximum likelihood keeps zero-order weeks; SEs clustered by item.

Elasticities are log-point (arc) elasticities:  eps = mean(b_k over window) / mean(dlnP),
with dlnP = ln(new cost / old cost), averaged across the segment's shocks weighted by pre-period volume
(PPML weights units by their level). %dQ = exp(mean b) - 1.

Usage: python -m elasticity.did_estimator
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pyfixest as pf
from scipy import stats

from . import config

RESULTS = config.REPORTS / "results"
FAMILIES = ["VODKA", "WHISKEY", "LIQUEUR", "RUM", "TEQUILA", "BRANDY", "GIN"]
TIERS = ["Value", "Mid", "Premium"]
MIN_CELL_SHOCKS = 30  # family x tier cells below this are reported but flagged low-power


# ----------------------------------------------------------------------------- data
def load_panel(roles: list[str] | None = None, k_min: int = -config.PRE_WEEKS,
               k_max: int = config.POST_WEEKS) -> pd.DataFrame:
    filters = [("role", "in", roles)] if roles else None
    df = pd.read_parquet(config.DATA_DIR / "mart_stacked_panel.parquet", filters=filters)
    return df[df.k.between(k_min, k_max)].reset_index(drop=True)


def prep(df: pd.DataFrame, groups: dict[str, list[str]], control_roles: list[str]) -> pd.DataFrame:
    """Keep the given roles; add 0/1 indicator columns per group, unit and cohort-week ids."""
    roles = [r for rs in groups.values() for r in rs] + control_roles
    d = df[df.role.isin(roles)].copy()
    for g, rs in groups.items():
        d[g] = d.role.isin(rs).astype(int)
    d["unit"] = d.cohort_id + "|" + d.role + "|" + d.item_id
    d["cw"] = d.cohort_id + "|" + d.k.astype(str)
    return d


def weighted_dlnp(d: pd.DataFrame, group: str = "treat") -> float:
    u = d[(d[group] == 1) & (d.k == 0)].drop_duplicates("cohort_id")
    return float(np.average(u.cohort_dlnp, weights=u.pre_mean_bottles))


# ----------------------------------------------------------------------------- fits
@dataclass
class EventStudy:
    """Event-study coefficients for one treated group, with the full joint vcov of the fit."""
    ks: np.ndarray
    beta: np.ndarray
    vcov: np.ndarray
    dlnp: float
    n_obs: int
    n_cohorts: int
    ref: int = config.REF_K
    extra: dict = field(default_factory=dict)

    def _w(self, lo: int, hi: int, exclude: tuple[int, int] | None = None) -> np.ndarray:
        m = (self.ks >= lo) & (self.ks <= hi)
        if exclude:
            m &= ~((self.ks >= exclude[0]) & (self.ks <= exclude[1]))
        return m / m.sum()

    def window(self, lo: int, hi: int) -> tuple[float, float]:
        w = self._w(lo, hi)
        return float(w @ self.beta), float(np.sqrt(w @ self.vcov @ w))

    def elasticity(self, lo: int, hi: int) -> dict:
        b, se = self.window(lo, hi)
        return elasticity_row(b, se, self.dlnp)

    def wald_pre(self, lo: int = -config.PRE_WEEKS, hi: int = -4) -> dict:
        m = (self.ks >= lo) & (self.ks <= hi)
        b, V = self.beta[m], self.vcov[np.ix_(m, m)]
        chi2 = float(b @ np.linalg.solve(V, b))
        return {"wald_chi2": chi2, "wald_df": int(m.sum()), "wald_p": float(stats.chi2.sf(chi2, m.sum()))}

    def table(self) -> pd.DataFrame:
        se = np.sqrt(np.diag(self.vcov))
        t = pd.DataFrame({"k": self.ks, "beta": self.beta, "se": se})
        t = pd.concat([t, pd.DataFrame({"k": [self.ref], "beta": [0.0], "se": [0.0]})]).sort_values("k")
        t["ci_lo"], t["ci_hi"] = t.beta - 1.96 * t.se, t.beta + 1.96 * t.se
        for c in ["beta", "ci_lo", "ci_hi"]:
            t[f"pct_{c}"] = np.expm1(t[c])
        return t.reset_index(drop=True)


def elasticity_row(b: float, se: float, dlnp: float) -> dict:
    return {"beta": b, "beta_se": se, "pct_dq": float(np.expm1(b)),
            "elasticity": b / dlnp, "se": se / dlnp,
            "ci_lo": (b - 1.96 * se) / dlnp, "ci_hi": (b + 1.96 * se) / dlnp,
            "p_value": float(2 * stats.norm.sf(abs(b / se))) if se > 0 else np.nan, "dlnp": dlnp}


def fit_event_study(d: pd.DataFrame, groups: tuple[str, ...] = ("treat",), ref: int = config.REF_K,
                    k_name: str = "k") -> dict[str, EventStudy]:
    """PPML event study with one set of event-time dummies per group (joint vcov across groups)."""
    rhs = " + ".join(f"i({k_name}, {g}, ref={ref})" for g in groups)
    fit = pf.fepois(f"bottles ~ {rhs} | unit + cw", data=d, vcov={"CRV1": "item_id"})
    names = list(fit._coefnames)
    coef, V = np.asarray(fit.coef()), np.asarray(fit._vcov)
    out = {}
    for g in groups:
        idx = [i for i, n in enumerate(names) if n.endswith(f":{g}")]
        ks = np.array([int(names[i].split("::")[1].split(":")[0]) for i in idx])
        es = EventStudy(ks, coef[idx], V[np.ix_(idx, idx)], weighted_dlnp(d, g) if g in d else np.nan,
                        int(fit._N), int(d.cohort_id.nunique()), ref)
        es.extra = {"names": names, "coef": coef, "vcov": V, "idx": idx}
        out[g] = es
    return out


def fit_pooled(d: pd.DataFrame, post_lo: int, exclude: tuple[int, int] | None = None,
               k_name: str = "k", group: str = "treat") -> tuple[float, float]:
    """Single-coefficient PPML DiD: treat x 1[k >= post_lo], optionally dropping weeks in `exclude`."""
    x = d if exclude is None else d[~d[k_name].between(*exclude)]
    x = x.assign(tp=x[group] * (x[k_name] >= post_lo).astype(int))
    fit = pf.fepois("bottles ~ tp | unit + cw", data=x, vcov={"CRV1": "item_id"})
    return float(fit.coef()["tp"]), float(fit.se()["tp"])


def naive_before_after(d: pd.DataFrame, n_boot: int = 500, seed: int = 0) -> dict:
    """Treated SKUs only: ln(mean weekly bottles in [+5,+12] / mean in [-8,-1]), no controls."""
    t = d[d.treat == 1]
    g = t.groupby("cohort_id")
    post = g.apply(lambda x: x.loc[x.k.between(*config.STEADY), "bottles"].mean(), include_groups=False)
    pre = g.apply(lambda x: x.loc[x.k.between(-config.PRE_WEEKS, -1), "bottles"].mean(), include_groups=False)
    dl = t[t.k == 0].set_index("cohort_id").cohort_dlnp
    w = t[t.k == 0].set_index("cohort_id").pre_mean_bottles
    ids = pre.index.to_numpy()

    def est(sel):
        b = np.log(post[sel].sum() / pre[sel].sum())
        return b, b / np.average(dl[sel], weights=w[sel])

    b, e = est(ids)
    rng = np.random.default_rng(seed)
    boots = np.array([est(rng.choice(ids, len(ids)))[1] for _ in range(n_boot)])
    se = boots.std(ddof=1)
    dlnp = float(np.average(dl[ids], weights=w[ids]))
    return {"beta": b, "beta_se": se * dlnp, "pct_dq": float(np.expm1(b)), "elasticity": e, "se": se,
            "ci_lo": float(np.percentile(boots, 2.5)), "ci_hi": float(np.percentile(boots, 97.5)),
            "p_value": float(2 * stats.norm.sf(abs(e / se))), "dlnp": dlnp}


# ----------------------------------------------------------------------------- segments
def segments(shocks: pd.DataFrame) -> list[tuple[str, str, set[str]]]:
    segs = [("All", "All shocks", set(shocks.cohort_id))]
    segs += [("Family", f, set(shocks.cohort_id[shocks.family == f])) for f in FAMILIES]
    segs += [("Tier", t, set(shocks.cohort_id[shocks.tier == t])) for t in TIERS]
    segs += [("Family x Tier", f"{f} · {t}", set(shocks.cohort_id[(shocks.family == f) & (shocks.tier == t)]))
             for f in FAMILIES for t in TIERS]
    return segs


def estimate_segment(d: pd.DataFrame) -> tuple[EventStudy, list[dict]]:
    es = fit_event_study(d)["treat"]
    rows = []
    for name, res in [("Naive before/after", naive_before_after(d)),
                      ("Short-run (k=+1..+4)", es.elasticity(*config.SHORT_RUN)),
                      ("Steady-state (k=+5..+12)", es.elasticity(*config.STEADY))]:
        rows.append({"estimate": name, **res})
    b, se = fit_pooled(d, post_lo=config.DONUT[1] + 1, exclude=config.DONUT)
    rows.append({"estimate": "Donut DiD (excl. k=-2..+2)", **elasticity_row(b, se, es.dlnp)})
    return es, rows


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    shocks = pd.read_parquet(config.DATA_DIR / "int_price_shocks.parquet")
    panel = prep(load_panel(["treated", "control"]), {"treat": ["treated"]}, ["control"])
    coef_rows, elas_rows, diag_rows = [], [], []
    for seg_type, seg, ids in segments(shocks):
        d = panel[panel.cohort_id.isin(ids)]
        n = len(ids)
        try:
            es, rows = estimate_segment(d)
        except Exception as exc:  # tiny cells can fail to converge
            print(f"  ! {seg}: {exc}")
            continue
        meta = {"segment_type": seg_type, "segment": seg, "n_shocks": n,
                "low_power": seg_type == "Family x Tier" and n < MIN_CELL_SHOCKS,
                "mean_pct_price_change": float(shocks.loc[shocks.cohort_id.isin(ids), "pct_change"].mean())}
        coef_rows.append(es.table().assign(**meta))
        elas_rows += [{**meta, **r} for r in rows]
        sr, ss = es.window(*config.SHORT_RUN), es.window(*config.STEADY)
        ant, dd = es.window(-2, -1), es.window(1, 2)
        diag_rows.append({**meta, **es.wald_pre(),
                          "anticipation_beta_k-2_-1": ant[0], "anticipation_se": ant[1],
                          "drawdown_beta_k+1_+2": dd[0], "drawdown_se": dd[1],
                          "short_run_beta": sr[0], "steady_beta": ss[0], "n_obs": es.n_obs})
        st = [r for r in rows if r["estimate"].startswith("Steady")][0]
        print(f"{seg_type:14s} {seg:22s} n={n:4d}  steady eps={st['elasticity']:+.2f} "
              f"[{st['ci_lo']:+.2f}, {st['ci_hi']:+.2f}]  pre-trend p={diag_rows[-1]['wald_p']:.2f}")
    pd.concat(coef_rows).to_csv(RESULTS / "event_study_coefs.csv", index=False)
    pd.DataFrame(elas_rows).to_csv(RESULTS / "elasticities.csv", index=False)
    pd.DataFrame(diag_rows).to_csv(RESULTS / "event_study_diagnostics.csv", index=False)


if __name__ == "__main__":
    main()
