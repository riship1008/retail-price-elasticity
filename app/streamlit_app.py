"""Retail Price Elasticity & Brand Substitution: interactive dashboard (4 views).

Run:  streamlit run app/streamlit_app.py
Reads only committed outputs in reports/ (no BigQuery access needed).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from elasticity import profit_simulator as ps  # noqa: E402

RES = ROOT / "reports" / "results"
S1, S2, S3 = "#257de0", "#f47230", "#00b894"
INK2, ZONE = "#666666", "rgba(0,0,0,0.045)"

st.set_page_config(page_title="Price Elasticity & Brand Substitution", page_icon="📉", layout="wide")


@st.cache_data
def load():
    r = {n: pd.read_csv(RES / f"{n}.csv") for n in
         ["event_study_coefs", "elasticities", "event_study_diagnostics", "substitution", "substitution_event_study",
          "simulator_inputs", "playbook", "validation_summary", "robustness"]}
    r["metrics"] = json.loads((ROOT / "reports" / "metrics.json").read_text())
    return r


R = load()
M = R["metrics"]


def usd(x, d=2, plus=True):
    return f"{'-' if x < 0 else ('+' if plus else '')}${abs(x) / 1e6:.{d}f}M"


def pct(x, d=1):
    return f"{x:+.{d}%}"


def base_layout(fig, ytitle, xtitle, height=430):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white",
                      hovermode="x unified", legend=dict(orientation="h", y=1.08, x=0),
                      yaxis=dict(title=ytitle, gridcolor="#e6e6e6", zeroline=True, zerolinecolor=INK2),
                      xaxis=dict(title=xtitle, gridcolor="#f0f0f0"), font=dict(color="#191919"))
    return fig


def event_trace(fig, d, name, color, show_ci=True):
    d = d.sort_values("k")
    if show_ci:
        fig.add_trace(go.Scatter(x=pd.concat([d.k, d.k[::-1]]), y=pd.concat([d.pct_ci_hi, d.pct_ci_lo[::-1]]),
                                 fill="toself", fillcolor=color, opacity=0.15, line=dict(width=0),
                                 hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=d.k, y=d.pct_beta, name=name, mode="lines+markers",
                             line=dict(color=color, width=2), marker=dict(size=8, line=dict(color="white", width=1.5)),
                             customdata=np.c_[d.pct_ci_lo, d.pct_ci_hi],
                             hovertemplate="k=%{x}: %{y:+.1%} (95% CI %{customdata[0]:+.1%} to %{customdata[1]:+.1%})"))


def zones(fig):
    for lo, hi, lab in [(-2.5, -0.5, "anticipation"), (0.5, 4.5, "short run"), (4.5, 12.5, "steady state")]:
        fig.add_vrect(x0=lo, x1=hi, fillcolor=ZONE, line_width=0, layer="below",
                      annotation_text=lab, annotation_position="top", annotation_font_color=INK2)
    fig.add_vline(x=-0.5, line_dash="dot", line_color=INK2)


# ------------------------------------------------------------------ sidebar
st.sidebar.title("Price elasticity & substitution")
page = st.sidebar.radio("View", ["1 · Event study & stockpiling", "2 · Elasticity forest plot",
                                 "3 · Brand substitution", "4 · Profit & risk simulator"])
st.sidebar.caption(
    f"{M['shocks']['n_shocks']:,} statewide wholesale price increases (Iowa ABD, "
    f"{M['shocks']['first_shock'][:4]}–{M['shocks']['last_shock'][:4]}), "
    f"{M['data']['source_rows'] / 1e6:.1f}M transactions. Stacked event-study DiD, PPML, item-clustered SEs.")
st.sidebar.info("These are **B2B wholesale orders** placed by Iowa retail stores with the state distributor, "
                "not consumer checkout scans.")

# ------------------------------------------------------------------ 1. event study
if page.startswith("1"):
    st.header("How do store orders respond to a wholesale price increase?")
    c = R["event_study_coefs"]
    seg_type = st.radio("Group by", ["All", "Family", "Tier", "Family x Tier"], horizontal=True)
    opts = c.loc[c.segment_type == seg_type, "segment"].unique().tolist()
    seg = st.selectbox("Segment", opts) if seg_type != "All" else "All shocks"
    d = c[c.segment == seg]
    diag = R["event_study_diagnostics"].set_index("segment").loc[seg]
    el = R["elasticities"][R["elasticities"].segment == seg].set_index("estimate")
    st_row = el.loc[el.index.str.startswith("Steady")].iloc[0]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Shocks", f"{int(diag.n_shocks)}", help="Pre-registered: +5–25% cost increase, flat price ±1% over [-8,+12]")
    k2.metric("Steady-state elasticity", f"{st_row.elasticity:+.2f}", f"95% CI {st_row.ci_lo:+.2f} to {st_row.ci_hi:+.2f}",
              delta_color="off", delta_arrow="off")
    k3.metric("Anticipation (k=-2,-1)", pct(np.expm1(diag["anticipation_beta_k-2_-1"])),
              f"± {1.96 * diag.anticipation_se:.1%} (95%)", delta_color="off", delta_arrow="off")
    k4.metric("Pre-trend test p-value", f"{diag.wald_p:.2f}", "pass" if diag.wald_p >= 0.05 else "fails at 5%",
              delta_color="normal" if diag.wald_p >= 0.05 else "inverse", delta_arrow="off")
    fig = go.Figure()
    zones(fig)
    event_trace(fig, d, seg, S1)
    st.plotly_chart(base_layout(fig, "change in bottles ordered vs. controls", "weeks relative to price increase")
                    .update_yaxes(tickformat="+.0%"), width="stretch")
    if diag.low_power:
        st.warning("Low-power cell (< 30 shocks): read the interval, not the point estimate.")
    st.caption("Coefficients are e^β − 1 relative to week k = −3 (the reference week, chosen to avoid anticipation "
               "contamination). Controls are flat-price SKUs from a *different* category in the same price tier, "
               "matched on pre-period volume, trend and seasonality.")
    with st.expander("Table view"):
        st.dataframe(d[["k", "pct_beta", "pct_ci_lo", "pct_ci_hi", "beta", "se"]].round(4), hide_index=True)

# ------------------------------------------------------------------ 2. forest
elif page.startswith("2"):
    st.header("Naive vs. short-run vs. steady-state elasticity")
    el = R["elasticities"]
    seg_type = st.radio("Group by", ["Family", "Tier", "Family x Tier"], horizontal=True)
    segs = ["All shocks"] + el.loc[el.segment_type == seg_type, "segment"].unique().tolist()
    fig = go.Figure()
    for i, (key, lab, col) in enumerate([("Naive", "Naive before/after (no controls)", S2),
                                         ("Short-run", "Short run (k=+1..+4)", S3),
                                         ("Steady-state", "Steady state (k=+5..+12)", S1)]):
        d = el[el.estimate.str.startswith(key)].set_index("segment").loc[segs].reset_index()
        y = [f"{s} (n={int(n)})" for s, n in zip(d.segment, d.n_shocks)]
        fig.add_trace(go.Scatter(
            x=d.elasticity, y=y, mode="markers", name=lab, marker=dict(color=col, size=10, line=dict(color="white", width=1.5)),
            error_x=dict(type="data", symmetric=False, array=d.ci_hi - d.elasticity, arrayminus=d.elasticity - d.ci_lo,
                         color=col, thickness=1.6, width=0),
            offsetgroup=str(i), customdata=np.c_[d.ci_lo, d.ci_hi],
            hovertemplate="%{y}<br>" + lab + ": %{x:+.2f} (95% CI %{customdata[0]:+.2f} to %{customdata[1]:+.2f})<extra></extra>"))
    fig.add_vline(x=0, line_color=INK2)
    fig = base_layout(fig, "", "elasticity (log points); < 0 means volume falls when price rises",
                      height=max(420, 34 * len(segs) + 120))
    fig.update_layout(hovermode="closest", scattermode="group", yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, width="stretch")
    a = M["elasticity"]
    st.markdown(f"**Read-out.** Across all shocks the steady-state elasticity is **{a['all_steady']['elasticity']:+.2f}** "
                f"(95% CI {a['all_steady']['ci_lo']:+.2f} to {a['all_steady']['ci_hi']:+.2f}): wholesale orders are "
                f"price-*inelastic*. The short-run estimate is **{a['all_short_run']['elasticity']:+.2f}**: volume "
                f"*rises* in the first weeks after a hike rather than dropping, so short-run numbers should not drive "
                f"pricing decisions.")
    with st.expander("Table view"):
        st.dataframe(el[el.segment.isin(segs)][["segment", "estimate", "n_shocks", "elasticity", "ci_lo", "ci_hi",
                                                "p_value", "low_power"]].round(3), hide_index=True)

# ------------------------------------------------------------------ 3. substitution
elif page.startswith("3"):
    st.header("Where does the lost volume go?")
    sub = R["substitution"].set_index("segment")
    seg = st.selectbox("Category", sub.index.tolist())
    r = sub.loc[seg]
    c1, c2, c3 = st.columns(3)
    c1.metric("Focal SKU volume change (steady state)", pct(r.focal_pct_change))
    c2.metric("Per-rival volume change", pct(r.rival_pct_change_per_sku))
    c3.metric("Cross-price elasticity", f"{r.cross_elasticity:+.2f}", f"95% CI {r.cross_ci_lo:+.2f} to {r.cross_ci_hi:+.2f}",
              delta_color="off", delta_arrow="off")
    d = R["substitution_event_study"]
    fig = go.Figure()
    fig.add_vline(x=-0.5, line_dash="dot", line_color=INK2)
    event_trace(fig, d[(d.segment == seg) & (d.group.str.startswith("Focal"))], "Focal SKU (price-hiked)", S1)
    event_trace(fig, d[(d.segment == seg) & (d.group.str.startswith("Same"))], "Same-category rivals (flat price)", S2)
    st.plotly_chart(base_layout(fig, "change in bottles ordered vs. controls", "weeks relative to focal price increase")
                    .update_yaxes(tickformat="+.0%"), width="stretch")
    st.subheader("Steady-state volume split (bottles per week, all cohorts)")
    lost = r.focal_change_bottles_wk
    bars = pd.DataFrame({"part": ["Focal SKUs", "Unique rival SKUs"],
                         "bottles": [lost, r.rival_change_bottles_wk],
                         "lo": [r.focal_change_lo, r.rival_change_lo], "hi": [r.focal_change_hi, r.rival_change_hi]})
    fig2 = go.Figure(go.Bar(x=bars.bottles, y=bars.part, orientation="h", marker_color=[S1, S2],
                            error_x=dict(type="data", symmetric=False, array=bars.hi - bars.bottles,
                                         arrayminus=bars.bottles - bars.lo, color=INK2),
                            hovertemplate="%{y}: %{x:+,.0f} bottles/week<extra></extra>"))
    st.plotly_chart(base_layout(fig2, "", "change in bottles per week (95% interval)", height=220)
                    .update_layout(hovermode="closest"), width="stretch")
    if r.rival_change_lo > 0 and lost < 0:
        st.success(f"Rivals recapture {r.recapture_point:.0%} of the lost volume "
                   f"(95% CI {r.recapture_lo:.0%} to {r.recapture_hi:.0%}); {1 - r.recapture_point:.0%} exits the category.")
    else:
        st.warning("**Recapture is not identified here.** Rival volume did not rise significantly, so the "
                   "'recaptured vs. exited' split would be a ratio of noise. "
                   f"{M['substitution']['share_concurrent_same_family']:.0%} of shocks arrive in same-family "
                   "price-list waves, so the rival response measures how a category reacts to a *wave* of hikes. "
                   "Across all shocks it shrinks: wholesale buyers cut the whole category, they don't switch brands.")
    with st.expander("Table view"):
        st.dataframe(R["substitution"][["segment", "n_cohorts", "own_elasticity", "cross_elasticity", "cross_ci_lo",
                                        "cross_ci_hi", "focal_change_bottles_wk", "rival_change_bottles_wk"]].round(3),
                     hide_index=True)

# ------------------------------------------------------------------ 4. simulator
else:
    st.header("Portfolio profit & risk simulator")
    st.error("**SIMULATED.** Dollar figures project the estimated elasticities onto 2025 wholesale volumes, "
             "assuming constant elasticity and the margin below. They are scenario estimates, not forecasts.")
    inp = R["simulator_inputs"]
    play = R["playbook"]
    c1, c2 = st.columns([1, 2])
    with c1:
        fam = st.selectbox("Category", sorted(inp.family.unique()), index=sorted(inp.family.unique()).index("VODKA"))
        tier = st.selectbox("Price tier", ["Value", "Mid", "Premium"])
        dp = st.slider("Price change", -15, 20, 10, 1, format="%d%%") / 100
        margin = st.slider("Gross margin on wholesale price", 10, 60, int(round(inp.margin.iloc[0] * 100)), 1,
                           format="%d%%", help="Default = Iowa's statutory 1.5x markup (33%)") / 100
        rival = st.toggle("Include rest-of-category response", value=True,
                          help="Adds the estimated cross-price response of the category's other SKUs")
    row = inp[(inp.family == fam) & (inp.tier == tier)].iloc[0]
    grid = ps.GRID
    sims = ps.simulate(row, grid=grid, margin=margin, rival_response=rival, seed=0)
    kind = "portfolio" if rival else "standalone"
    j = int(np.argmin(np.abs(grid - dp)))
    draws = sims[kind][:, j]
    base_gp = margin * row.price * row.q0_bottles
    with c2:
        m1, m2, m3 = st.columns(3)
        m1.metric("Expected GP change / yr", usd(draws.mean()),
                  f"{draws.mean() / base_gp:+.1%} of segment gross profit", delta_color="off", delta_arrow="off")
        m2.metric("95% interval", f"{usd(np.percentile(draws, 2.5), 1, False)}–{usd(np.percentile(draws, 97.5), 1, False)}")
        m3.metric("P(lift > 0)", f"{(draws > 0).mean():.0%}")
        sm = ps.summarise(sims, grid).query("kind == @kind")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=np.r_[sm.dp, sm.dp[::-1]], y=np.r_[sm.hi, sm.lo[::-1]] / 1e6, fill="toself",
                                 fillcolor=S1, opacity=0.15, line=dict(width=0), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=sm.dp, y=sm["mean"] / 1e6, name="expected", line=dict(color=S1, width=2),
                                 customdata=np.c_[sm.lo / 1e6, sm.hi / 1e6, sm.p_positive],
                                 hovertemplate="%{x:+.0%}: $%{y:+.2f}M (95%: %{customdata[0]:+.2f} to "
                                               "%{customdata[1]:+.2f}); P(>0) %{customdata[2]:.0%}<extra></extra>"))
        fig.add_vline(x=dp, line_dash="dot", line_color=INK2)
        st.plotly_chart(base_layout(fig, "annual gross-profit change ($M)", "price change", height=340)
                        .update_xaxes(tickformat="+.0%").update_layout(showlegend=False), width="stretch")
    pr = play[(play.family == fam) & (play.tier == tier)].iloc[0]
    st.markdown(f"**Inputs.** Own-price elasticity **{row.eps_eb:+.2f}** ± {row.se_eb:.2f} (raw cell estimate "
                f"{row.elasticity:+.2f}, shrunk toward the {fam.title()} estimate {row.elasticity_family:+.2f}; "
                f"{int(row.n_shocks)} shocks, pre-trend p = {row.pretrend_p:.2f}). Cross elasticity for the rest of "
                f"{fam.title()} **{row.eps_cross:+.2f}** ± {row.se_cross:.2f}. 2025 volume {row.q0_bottles:,.0f} bottles "
                f"at ${row.price:.2f}. **Playbook (default margin): {pr.portfolio_action}.**")
    st.subheader("Pricing playbook (all segments, default assumptions)")
    show = play[["family", "tier", "n_shocks", "pretrend_p", "eps_own_eb", "eps_cross", "portfolio_action",
                 "lift_at_10pct", "p_positive_at_10pct"]].copy()
    show["lift_at_10pct"] = (show.lift_at_10pct / 1e6).round(2)
    st.dataframe(show.rename(columns={"lift_at_10pct": "E[lift] at +10% ($M, SIMULATED)",
                                      "p_positive_at_10pct": "P(lift>0) at +10%"}).round(3), hide_index=True,
                 width="stretch")
    st.caption("Raise requires decision-grade evidence (≥ 30 shocks and a passing pre-trend test) and ≥ 90% "
               "probability of positive lift. Discounts are labelled 'Test' because elasticities were estimated "
               "from price *increases* only.")
