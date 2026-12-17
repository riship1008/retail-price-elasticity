"""Publication figures for README (static PNGs in assets/).

Palette: validated categorical slots (blue, orange, aqua) in fixed order; text in text inks, never series
colors; one y-axis per chart; recessive grid.

Usage: python -m elasticity.figures
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, PercentFormatter

from . import config
from .did_estimator import RESULTS

S1, S2, S3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, ZONE = "#191919", "#666666", "#e6e6e6", "#f3f3f3"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
    "figure.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False,
})


def _save(fig, name):
    config.ASSETS.mkdir(exist_ok=True)
    fig.savefig(config.ASSETS / name, facecolor="white")
    plt.close(fig)
    print("assets/" + name)


def _zones(ax, ymin, ymax):
    for lo, hi, lab in [(-2.5, -0.5, "anticipation"), (0.5, 4.5, "short run"), (4.5, 12.5, "steady state")]:
        ax.axvspan(lo, hi, color=ZONE, zorder=0, lw=0)
        x, ha = ((lo + hi) / 2, "center") if lo > -1 else (hi - 0.15, "right")
        ax.text(x, ymax - 0.005, lab, ha=ha, va="top", color=INK2, fontsize=8.5)


def hero_event_study():
    c = pd.read_csv(RESULTS / "event_study_coefs.csv")
    a = c[c.segment == "All shocks"].sort_values("k")
    m = json.loads(config.METRICS.read_text())
    st = m["elasticity"]["all_steady"]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ymin, ymax = -0.22, 0.32
    _zones(ax, ymin, ymax)
    ax.axhline(0, color=INK2, lw=1)
    ax.axvline(-0.5, color=INK2, lw=1, ls=(0, (3, 3)))
    ax.fill_between(a.k, a.pct_ci_lo, a.pct_ci_hi, color=S1, alpha=0.16, lw=0)
    ax.plot(a.k, a.pct_beta, color=S1, lw=2, marker="o", ms=5, mec="white", mew=1.5, zorder=3)
    ax.plot([5, 12], [st["pct_dq"]] * 2, color=INK, lw=1.2, ls=(0, (1, 2)))
    ax.annotate(f"steady-state avg {st['pct_dq']:+.1%}\nelasticity {st['elasticity']:+.2f} "
                f"(95% CI {st['ci_lo']:+.2f} to {st['ci_hi']:+.2f})", xy=(8.5, st["pct_dq"]),
                xytext=(8.5, -0.17), ha="center", fontsize=8.5, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.text(-0.35, ymin + 0.01, "price rises (k = 0)", color=INK2, fontsize=8.5, va="bottom")
    ax.set_ylim(ymin, ymax)
    ax.set_xlim(-8.5, 12.5)
    ax.set_xticks(range(-8, 13, 2))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("weeks relative to wholesale price increase (k = -3 is the reference week)")
    ax.set_ylabel("change in bottles ordered vs. controls")
    ax.set_title(f"No stockpiling before the hike; a small, slow volume decline after it\n"
                 f"{m['shocks']['n_shocks']:,} Iowa price increases (+{m['shocks']['mean_pct_change']:.1%} on average), "
                 f"stacked event-study PPML, 95% CIs", fontsize=11)
    _save(fig, "hero_event_study.png")


def forest():
    el = pd.read_csv(RESULTS / "elasticities.csv")
    rows = [("All shocks", "All shocks")] + [(t, f"{t} tier") for t in ["Value", "Mid", "Premium"]] + \
           [(f, f.title()) for f in ["VODKA", "WHISKEY", "LIQUEUR", "RUM", "TEQUILA", "BRANDY", "GIN"]]
    ests = [("Naive before/after", "Naive (no controls)", S2), ("Short-run", "Short run (k=+1..+4)", S3),
            ("Steady-state", "Steady state (k=+5..+12)", S1)]
    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    for j, (key, lab, col) in enumerate(ests):
        sub = [el[(el.segment == s) & el.estimate.str.startswith(key)].iloc[0] for s, _ in rows]
        y = np.arange(len(rows)) + (j - 1) * 0.24
        ax.errorbar([r.elasticity for r in sub], y, xerr=[[r.elasticity - r.ci_lo for r in sub],
                    [r.ci_hi - r.elasticity for r in sub]], fmt="o", color=col, ms=6, mec="white", mew=1.2,
                    elinewidth=1.6, capsize=0, label=lab)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{lab}  (n={int(el[el.segment == s].n_shocks.iloc[0])})" for s, lab in rows], color=INK)
    ax.invert_yaxis()
    for yy in [0.5, 3.5]:
        ax.axhline(yy, color=GRID, lw=1.2)
    ax.set_xlim(-6, 4.5)
    ax.set_xlabel("price elasticity of wholesale orders (log points; < 0 = volume falls when price rises)")
    ax.set_title("Steady-state elasticity is small and noisy; most categories are inelastic\n"
                 "Point estimates with 95% CIs (clustered by item; naive CI by bootstrap)", fontsize=11)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, fontsize=8.5, handletextpad=0.3)
    ax.set_title("Steady-state elasticity is small and noisy; most categories are inelastic\n"
                 "Point estimates with 95% CIs (clustered by item; naive CI by bootstrap)", fontsize=11, pad=26)
    ax.grid(axis="y", visible=False)
    _save(fig, "elasticity_forest.png")


def substitution():
    c = pd.read_csv(RESULTS / "substitution_event_study.csv")
    a = c[c.segment == "All shocks"]
    m = json.loads(config.METRICS.read_text())["substitution"]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.axhline(0, color=INK2, lw=1)
    ax.axvline(-0.5, color=INK2, lw=1, ls=(0, (3, 3)))
    for g, col in [("Focal (price-hiked)", S1), ("Same-category rivals", S2)]:
        d = a[a.group == g].sort_values("k")
        ax.fill_between(d.k, d.pct_ci_lo, d.pct_ci_hi, color=col, alpha=0.14, lw=0)
        ax.plot(d.k, d.pct_beta, color=col, lw=2, marker="o", ms=5, mec="white", mew=1.5, label=g)
        ax.text(12.3, d.pct_beta.iloc[-1], g.replace(" (price-hiked)", " SKU"), color=INK, fontsize=8.5, va="center")
    ax.set_xlim(-8.5, 15.5)
    ax.set_xticks(range(-8, 13, 2))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("weeks relative to the focal SKU's price increase")
    ax.set_ylabel("change in bottles ordered vs. controls")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.set_title(f"Rivals do not pick up the lost volume; they lose volume too\n"
                 f"Flat-price same-category, same-size, same-tier rivals: cross elasticity {m['cross_elasticity']:+.2f} "
                 f"(95% CI {m['cross_ci_lo']:+.2f} to {m['cross_ci_hi']:+.2f})", fontsize=11)
    _save(fig, "substitution_event_study.png")


def placebo():
    d = pd.read_csv(RESULTS / "placebo_in_space_draws.csv").placebo_beta
    v = json.loads(config.METRICS.read_text())["validation"]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.hist(d, bins=30, color=S1, alpha=0.85, edgecolor="white", linewidth=1)
    ax.axvline(v["in_space_true_beta"], color=INK, lw=2)
    ax.text(v["in_space_true_beta"], ax.get_ylim()[1] * 0.95, f"  true effect {v['in_space_true_beta']:+.3f}\n"
            f"  permutation p = {v['in_space_perm_p']:.3f}", color=INK, fontsize=8.5, va="top")
    ax.set_xlabel("steady-state DiD coefficient (log points)")
    ax.set_ylabel("placebo draws")
    ax.set_title(f"In-space placebo: {len(d)} fake price hikes on control SKUs", fontsize=11)
    ax.grid(axis="x", visible=False)
    _save(fig, "placebo_in_space.png")


def profit_curves():
    g = pd.read_csv(RESULTS / "simulator_grid.csv")
    play = pd.read_csv(RESULTS / "playbook.csv")
    segs = play[play.portfolio_action.str.startswith("Raise")][["family", "tier"]].values.tolist()
    fig, axes = plt.subplots(1, len(segs), figsize=(3.1 * len(segs), 3.6), sharey=True)
    for ax, (f, t) in zip(np.atleast_1d(axes), segs):
        d = g[(g.family == f) & (g.tier == t) & (g.kind == "portfolio")]
        ax.axhline(0, color=INK2, lw=1)
        ax.axvline(0.10, color=INK2, lw=1, ls=(0, (3, 3)))
        ax.fill_between(d.dp, d.lo / 1e6, d.hi / 1e6, color=S1, alpha=0.16, lw=0)
        ax.plot(d.dp, d["mean"] / 1e6, color=S1, lw=2)
        p10 = d[np.isclose(d.dp, 0.10)].iloc[0]
        ax.text(0.02, 0.97, f"at +10%: ${p10['mean'] / 1e6:.1f}M\nP(lift > 0) = {p10.p_positive:.0%}",
                transform=ax.transAxes, fontsize=8.5, color=INK, va="top")
        ax.set_title(f"{f.title()} · {t}", fontsize=10)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlabel("price change")
    np.atleast_1d(axes)[0].set_ylabel("annual gross profit change ($M)")
    fig.suptitle("SIMULATED portfolio gross-profit change, 10,000 Monte Carlo draws (mean, 95% interval)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK, y=1.03)
    _save(fig, "profit_curves_SIMULATED.png")


def main():
    hero_event_study()
    forest()
    substitution()
    placebo()
    profit_curves()


if __name__ == "__main__":
    main()
