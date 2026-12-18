"""El Niño & Malaysian Palm Oil — Streamlit dashboard.

Reads only the small exported tables in dashboard/data (built by src/export_dashboard_data.py).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).parent / "data"

# ----------------------------------------------------------------------------- palette
PAPER, CARD, INK, MUTED, RULE = "#FAF6EE", "#FFFDF8", "#1E2A24", "#6B675F", "#E4DDCF"
GREEN, VIOLET, OCHRE = "#0E7A55", "#7048A8", "#B06F00"
NINO, NINA, NEUTRAL, GREY, DARKGREY = "#C2452D", "#1C6FB5", "#B8B2A7", "#A39E93", "#5E5A52"
REGION = {"PM": GREEN, "SBH": OCHRE, "SWK": VIOLET}

st.set_page_config(page_title="El Niño & Malaysian Palm Oil", page_icon="🌴", layout="wide")

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,500;6..72,600&family=Instrument+Sans:wght@400;500;600&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, p, li, label, .stRadio, .stSelectbox {{
  font-family: 'Instrument Sans', system-ui, sans-serif; color: {INK}; }}
.stApp {{ background: {PAPER}; }}
.block-container {{ padding-top: 3.2rem; max-width: 1220px; }}
h1, h2, h3, .serif {{ font-family: 'Newsreader', Georgia, serif !important; color: {INK}; letter-spacing: -0.01em; }}
.kicker {{ text-transform: uppercase; letter-spacing: .14em; font-size: .74rem; color: {MUTED}; font-weight: 600; }}
.hero-title {{ font-family: 'Newsreader', Georgia, serif; font-size: 2.6rem; line-height: 1.08; font-weight: 600; margin: .2rem 0 .4rem; }}
.hero-lede {{ font-size: 1.05rem; color: #3B4640; max-width: 760px; }}
.stripes {{ display: flex; height: 34px; border-radius: 6px; overflow: hidden; margin: 1rem 0 .25rem; }}
.stripes div {{ flex: 1; }}
.stripe-axis {{ display: flex; justify-content: space-between; font-size: .72rem; color: {MUTED}; }}
.tiles {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 1.2rem 0 .6rem; }}
.tile {{ background: {CARD}; border: 1px solid {RULE}; border-radius: 10px; padding: 14px 16px 12px; }}
.tile .lab {{ font-size: .76rem; color: {MUTED}; text-transform: uppercase; letter-spacing: .08em; font-weight: 600; }}
.tile .val {{ font-family: 'Newsreader', Georgia, serif; font-size: 2.05rem; font-weight: 600; line-height: 1.1; margin-top: 4px; }}
.tile .note {{ font-size: .82rem; color: #4A5550; margin-top: 2px; }}
.tile.hot {{ border-top: 4px solid {NINO}; }} .tile.green {{ border-top: 4px solid {GREEN}; }}
.tile.ink {{ border-top: 4px solid {INK}; }} .tile.ochre {{ border-top: 4px solid {OCHRE}; }}
.note-card {{ background: {CARD}; border-left: 3px solid {GREEN}; padding: 10px 14px; border-radius: 4px;
  font-size: .92rem; color: #33403A; margin: .4rem 0 1rem; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid {RULE}; }}
.stTabs [data-baseweb="tab"] {{ font-family: 'Newsreader', Georgia, serif; font-size: 1.08rem; padding: 8px 14px; }}
.stTabs [aria-selected="true"] {{ color: {GREEN} !important; }}
footer, #MainMenu {{ visibility: hidden; }}
@media (max-width: 900px) {{ .tiles {{ grid-template-columns: repeat(2, 1fr); }} .hero-title {{ font-size: 2rem; }} }}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- data
@st.cache_data
def load():
    rd = lambda n, **k: pd.read_csv(DATA / f"{n}.csv", **k)
    d = {
        "panel": rd("panel_month", parse_dates=["date"]),
        "oni": rd("oni_month", parse_dates=["date"]),
        "price": rd("price_month", parse_dates=["date"]),
        "lag_oni": rd("oni_lag_profile"), "lag_tmax": rd("tmax_lag_profile"),
        "lag_rain": rd("rain_lag_profile"), "lag_oer": rd("oer_lag_profile"),
        "rob": rd("robustness"), "units": rd("by_unit"),
        "path": rd("event_path", parse_dates=["peak"]), "events": rd("event_summary", parse_dates=["peak"]),
        "met": rd("forecast_metrics"), "dm": rd("forecast_dm_tests"),
        "bt": rd("forecast_backtest", parse_dates=["T", "tau"]),
        "f12": rd("projection_forecast_12m", parse_dates=["tau"]),
        "sc": rd("projection_scenario", parse_dates=["tau"]),
        "paths": rd("oni_paths", parse_dates=["date"]),
        "pxc": rd("price_context"),
    }
    d["summary"] = json.loads((DATA / "summary.json").read_text())
    return d


D = load()
S = D["summary"]
EFF, FC, PJ = S["effect"], S["forecast"], S["projection"]


def layout(fig, h=380, **kw):
    fig.update_layout(
        height=h, margin=dict(l=10, r=20, t=30, b=10), paper_bgcolor=PAPER, plot_bgcolor=PAPER,
        font=dict(family="Instrument Sans, system-ui, sans-serif", color=INK, size=13),
        hoverlabel=dict(bgcolor=CARD, bordercolor=RULE, font=dict(color=INK, size=12)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, bgcolor="rgba(0,0,0,0)"), **kw)
    fig.update_xaxes(gridcolor=RULE, zeroline=False, linecolor=RULE)
    fig.update_yaxes(gridcolor=RULE, zeroline=False, linecolor=RULE)
    return fig


def hline0(fig):
    fig.add_hline(y=0, line_color=MUTED, line_width=1)


def oni_color(v):
    """Diverging: La Niña blue ← neutral sand → El Niño red (clipped at ±2.5)."""
    t = max(-1.0, min(1.0, v / 2.5))
    c0 = np.array([0xE8, 0xE1, 0xD3])
    c1 = np.array([0xC2, 0x45, 0x2D]) if t > 0 else np.array([0x1C, 0x6F, 0xB5])
    c = (c0 + (c1 - c0) * abs(t)).astype(int)
    return "#%02x%02x%02x" % tuple(c)


# ----------------------------------------------------------------------------- hero
oni = D["oni"].query("date >= '1996-01-01'")
stripes = "".join(f'<div title="{d:%b %Y}: ONI {v:+.2f}" style="background:{oni_color(v)}"></div>'
                  for d, v in zip(oni.date, oni.oni))
last = oni.iloc[-1]
m = EFF["main_effect_pct_per_oni"]
s27 = PJ["scenario_annual"]["2027"]
dm9 = next(x for x in FC["dm_tests"] if x["h"] == 9 and x["subset"] == "el_nino_aftermath")
met = D["met"]
mape9 = met[(met.subset == "el_nino_aftermath") & (met.horizon == "h9")].set_index("model").mape

st.markdown(f"""
<div class="kicker">Malaysia · crude palm oil · 2000–2026</div>
<div class="hero-title">El Niño takes about a year to reach the palm oil mills.<br>The 2026 one is the strongest on record.</div>
<div class="hero-lede">Monthly MPOB output for 11 states, ERA5 weather at 17 plantation locations and NOAA's
El Niño index show a clear, delayed hit to Malaysian palm oil, and what it means for 2027.</div>
<div class="stripes">{stripes}</div>
<div class="stripe-axis"><span>1996</span><span>Oceanic Niño Index, one stripe per month — red El Niño, blue La Niña</span><span>{last.date:%b %Y}</span></div>
<div class="tiles">
  <div class="tile hot"><div class="lab">El Niño index now</div><div class="val">+{last.oni:.2f} °C</div>
    <div class="note">{last.date:%b %Y}; previous record +{PJ['max_oni_in_sample']:.2f} (2015/16)</div></div>
  <div class="tile ink"><div class="lab">Effect on output</div><div class="val">{m['est']:.1f}%</div>
    <div class="note">per +1 °C ONI, 6–14 months later (95% CI {m['lo']:.1f} to {m['hi']:.1f})</div></div>
  <div class="tile ochre"><div class="lab">2027 scenario</div><div class="val">{s27['central_mt']:.1f} Mt</div>
    <div class="note">{s27['central_vs_neutral_pct']:.0f}% vs a no-El Niño year (range {s27['low_mt']:.1f}–{s27['high_mt']:.1f})</div></div>
  <div class="tile green"><div class="lab">Forecast error, 9 m ahead</div><div class="val">{mape9['ridge_enso']:.1f}%</div>
    <div class="note">vs {mape9['ridge_base']:.1f}% without El Niño info, after strong events (p = {dm9['p_value']:.2f})</div></div>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Outlook 2027", "The El Niño effect", "By state", "Forecast lab",
                                        "Data & method"])

# ============================================================================= Outlook
with tab1:
    sc, f12 = D["sc"], D["f12"]
    nat = D["panel"].query("unit == 'MY'").set_index("date").cpo_t
    c1, c2 = st.columns([1, 1.35])
    with c1:
        st.markdown("### Annual output")
        years = list(range(2016, 2026))
        vals = [nat[str(y)].sum() / 1e6 for y in years]
        est26 = PJ["estimate_2026_mt"]
        fig = go.Figure()
        fig.add_bar(x=[str(y) for y in years], y=vals, marker_color=GREY, name="actual",
                    hovertemplate="%{x}: %{y:.2f} Mt<extra></extra>")
        fig.add_bar(x=["2026*"], y=[est26], marker_color=DARKGREY, name="2026 estimate",
                    hovertemplate="2026 (Jan–Nov actual + Dec forecast): %{y:.2f} Mt<extra></extra>")
        for y in ("2027", "2028"):
            a = PJ["scenario_annual"][y]
            fig.add_bar(x=[y], y=[a["central_mt"]], marker_color=NINO, name="El Niño scenario",
                        showlegend=y == "2027",
                        error_y=dict(type="data", symmetric=False, array=[a["high_mt"] - a["central_mt"]],
                                     arrayminus=[a["central_mt"] - a["low_mt"]], color=INK, thickness=1.4),
                        hovertemplate=(f"{y}: %{{y:.2f}} Mt (range {a['low_mt']:.1f}–{a['high_mt']:.1f}); "
                                       f"no El Niño: {a['neutral_mt']:.2f} Mt<extra></extra>"))
            fig.add_scatter(x=[y], y=[a["neutral_mt"]], mode="markers", name="no El Niño",
                            marker=dict(symbol="line-ew-open", size=34, color=INK, line=dict(width=2)),
                            showlegend=y == "2027", hoverinfo="skip")
        fig.update_yaxes(range=[15, 21.5], title="Mt CPO per year")
        fig.update_xaxes(type="category")
        st.plotly_chart(layout(fig, 400, bargap=0.28, barmode="overlay"), width="stretch")
    with c2:
        st.markdown("### Monthly impact vs a no-El Niño year")
        g = sc.assign(c=sc.central_t / sc.neutral_t - 1, lo=sc.beta_lo_t / sc.neutral_t - 1,
                      hi=sc.beta_hi_t / sc.neutral_t - 1)
        gc = g.groupby("tau").c.mean() * 100
        glo, ghi = g.groupby("tau").lo.min() * 100, g.groupby("tau").hi.max() * 100
        fgap = (f12.set_index("tau").ridge_enso / f12.set_index("tau").ridge_base - 1) * 100
        fig = go.Figure()
        fig.add_scatter(x=list(ghi.index) + list(glo.index[::-1]), y=list(ghi) + list(glo[::-1]), fill="toself",
                        fillcolor="rgba(194,69,45,0.13)", line=dict(width=0), hoverinfo="skip", name="scenario range")
        fig.add_scatter(x=gc.index, y=gc, line=dict(color=NINO, width=3), name="scenario (central)",
                        hovertemplate="%{x|%b %Y}: %{y:.1f}%<extra>scenario</extra>")
        fig.add_scatter(x=fgap.index, y=fgap, line=dict(color=GREEN, width=2.4), mode="lines+markers",
                        marker=dict(size=7), name="12-month model: with vs without El Niño info",
                        hovertemplate="%{x|%b %Y}: %{y:.1f}%<extra>forecast model</extra>")
        hline0(fig)
        fig.update_yaxes(title="% vs no El Niño", ticksuffix="%")
        st.plotly_chart(layout(fig, 400, hovermode="x unified"), width="stretch")
    dpm = PJ["deepest_month"]
    st.markdown(f"""<div class="note-card">The dip deepens through 2027 and bottoms around
    <b>{pd.Timestamp(dpm['tau']):%B %Y} ({dpm['pct_vs_neutral']:.0f}%)</b>. Over Dec 2026 – Nov 2027 the forecast model
    expects <b>{PJ['forecast_12m']['enso_total_mt']:.1f} Mt</b> ({PJ['forecast_12m']['enso_vs_base_pct']:.1f}% vs the same model
    without El Niño information). The 2026 event is stronger than any in the data, so the scenario extrapolates; the
    range combines two ONI paths with the effect's 95% interval.</div>""", unsafe_allow_html=True)

    c3, c4 = st.columns(2)
    with c3:
        st.markdown("### Where the El Niño index could go")
        p = D["paths"].set_index("date")
        fig = go.Figure()
        fig.add_scatter(x=p.index, y=p.observed, line=dict(color=INK, width=2), name="observed",
                        hovertemplate="%{x|%b %Y}: %{y:+.2f}<extra>observed</extra>")
        for col, c, nm in [("analog_1997", DARKGREY, "if it fades like 1997/98"),
                           ("analog_2015", NINO, "if it fades like 2015/16")]:
            q = p.loc["2026-10-01":, col]
            fig.add_scatter(x=q.index, y=q, line=dict(color=c, width=2, dash="dot"), name=nm,
                            hovertemplate="%{x|%b %Y}: %{y:+.2f}<extra>" + nm + "</extra>")
        hline0(fig)
        fig.update_xaxes(range=["2014-01-01", "2029-01-01"])
        fig.update_yaxes(title="ONI (°C)")
        st.plotly_chart(layout(fig, 330), width="stretch")
    with c4:
        st.markdown("### Prices after past strong El Niños")
        price = D["price"].set_index("date").price_usd_t
        fig = go.Figure()
        for peak, c in {"1997-12-01": GREY, "2009-12-01": DARKGREY, "2015-12-01": NINO, "2023-12-01": OCHRE}.items():
            p0 = pd.Timestamp(peak)
            ks = list(range(-12, 25))
            v = [price.get(p0 + pd.DateOffset(months=k), np.nan) / price[p0] * 100 for k in ks]
            nm = f"{p0:%Y}/{(p0 + pd.DateOffset(years=1)):%y}"
            fig.add_scatter(x=ks, y=v, name=nm, line=dict(color=c, width=2),
                            hovertemplate="month %{x}: %{y:.0f}<extra>" + nm + "</extra>")
        fig.add_hline(y=100, line_color=MUTED, line_width=1)
        fig.update_xaxes(title="months after the El Niño peak")
        fig.update_yaxes(title="price index (peak = 100)")
        st.plotly_chart(layout(fig, 330), width="stretch")
        st.caption("Global palm oil price (IMF via FRED). Descriptive only: crude oil and biodiesel policy also moved prices.")

# ============================================================================= Effect
with tab2:
    st.markdown("### When does El Niño reach the mills?")
    choice = st.radio("Show the lag profile for", ["CPO output vs ONI", "Oil extraction rate vs ONI",
                                                     "Output vs max temperature", "Output vs rain"],
                      horizontal=True, label_visibility="collapsed")
    key, unit, col = {"CPO output vs ONI": ("lag_oni", "% output per +1 °C ONI", GREEN),
                      "Oil extraction rate vs ONI": ("lag_oer", "OER, pp per +1 °C ONI", VIOLET),
                      "Output vs max temperature": ("lag_tmax", "% output per +1 °C Tmax anomaly", NINO),
                      "Output vs rain": ("lag_rain", "% output per +10% rain", NINA)}[choice]
    lp = D[key]
    rgb = tuple(int(col[i:i + 2], 16) for i in (1, 3, 5))
    fig = go.Figure()
    fig.add_vrect(x0=6, x1=14, fillcolor=NINO, opacity=0.07, line_width=0)
    fig.add_scatter(x=list(lp.lag) + list(lp.lag[::-1]), y=list(lp.hi) + list(lp.lo[::-1]), fill="toself",
                    fillcolor=f"rgba({rgb[0]},{rgb[1]},{rgb[2]},0.15)", line=dict(width=0), hoverinfo="skip",
                    name="95% CI")
    fig.add_scatter(x=lp.lag, y=lp.est, mode="lines+markers", line=dict(color=col, width=2.6),
                    marker=dict(size=7), name="estimate",
                    customdata=np.c_[lp.lo, lp.hi, lp.t],
                    hovertemplate="lag %{x} months: %{y:.2f} (95% CI %{customdata[0]:.2f} to %{customdata[1]:.2f}, "
                                  "t = %{customdata[2]:.1f})<extra></extra>")
    hline0(fig)
    fig.update_xaxes(title="months between the driver and the output month", dtick=3)
    fig.update_yaxes(title=unit)
    st.plotly_chart(layout(fig, 380, showlegend=False), width="stretch")
    st.markdown(f"""<div class="note-card">Nothing happens in the same month; the hit arrives <b>9–12 months later</b>
    (largest at {EFF['peak_single_lag']['lag']} months), when bunches that aborted during the hot, dry spell would have
    been harvested. Shaded: the 6–14-month window used in the model. OER rises briefly in dry months (drier fruit)
    and dips about a year later.</div>""", unsafe_allow_html=True)

    c1, c2 = st.columns([1.35, 1])
    with c1:
        st.markdown("### Event explorer")
        path, ev = D["path"], D["events"]
        names = [e for e in path.event.unique() if e != "2026/27"]
        pick = st.multiselect("El Niño events", names, default=["2009/10", "2015/16", "2023/24"])
        fig = go.Figure()
        fig.add_vrect(x0=6, x1=14, fillcolor=NINO, opacity=0.07, line_width=0)
        ev_col = {"2015/16": NINO, "2009/10": DARKGREY, "2023/24": OCHRE, "2018/19": VIOLET, "2002/03": GREEN,
                  "2004/05": "#8A6D3B", "2006/07": GREY, "2019/20": "#3E4A43"}
        for e in pick:
            g = path[path.event == e]
            fig.add_scatter(x=g.k, y=g.dev_3m_pct, name=e, line=dict(color=ev_col.get(e, GREY), width=2.4),
                            hovertemplate="month %{x}: %{y:.1f}%<extra>" + e + "</extra>")
        hline0(fig)
        fig.add_vline(x=0, line_dash="dot", line_color=MUTED)
        fig.update_xaxes(title="months after the El Niño peak", range=[-12, 34])
        fig.update_yaxes(title="output vs trend + season (%)", ticksuffix="%")
        st.plotly_chart(layout(fig, 380), width="stretch")
    with c2:
        st.markdown("### Strength vs damage")
        e = ev[ev.complete]
        fig = go.Figure()
        pos = ["bottom center" if ev_ == "2004/05" else "middle right" for ev_ in e.event]
        fig.add_scatter(x=e.peak_oni, y=e.mean_dev_pct, mode="markers+text", text=e.event, textposition=pos,
                        marker=dict(size=13, color=GREEN, line=dict(color=PAPER, width=2)),
                        customdata=e.gap_kt / 1e3,
                        hovertemplate="%{text}: peak ONI %{x:.2f}, output %{y:.1f}% (%{customdata:.2f} Mt)<extra></extra>")
        fig.add_vline(x=float(D["oni"].oni.iloc[-1]), line_dash="dot", line_color=NINO,
                      annotation_text="2026 so far", annotation_position="bottom left", annotation_font_color=NINO)
        hline0(fig)
        fig.update_xaxes(title="peak ONI (°C)", range=[0.4, 3.0])
        fig.update_yaxes(title="output vs normal, months 6–14 (%)", ticksuffix="%")
        st.plotly_chart(layout(fig, 380, showlegend=False), width="stretch")
        st.caption(f"r = {EFF['event_dose_response_corr']:.2f} across 8 complete events. 2023/24 was mild in Malaysia: "
                   "local rain was above normal.")

    st.markdown("### How robust is the −4% estimate?")
    rob = D["rob"].copy()
    rob["estimate"] = rob.apply(lambda r: f"{r.est:+.2f}%  [{r.lo:+.2f}, {r.hi:+.2f}]", axis=1)
    rob["p"] = rob.p.map(lambda x: f"{x:.3f}")
    st.dataframe(rob[["spec", "estimate", "p", "n"]].rename(columns={"spec": "specification"}),
                 hide_index=True, width="stretch")

# ============================================================================= States
with tab3:
    u = D["units"]
    c1, c2 = st.columns([1, 1.25])
    with c1:
        st.markdown("### Effect by state")
        order = ["MY", "PM", "SBH", "SWK"]
        st_ = u[~u.unit.isin(order)].sort_values("est", ascending=False)
        uu = pd.concat([st_, u.set_index("unit").loc[order[::-1]].reset_index()])
        colors = [REGION.get(x, INK if x == "MY" else (DARKGREY if p < 0.05 else GREY)) for x, p in zip(uu.unit, uu.p)]
        fig = go.Figure()
        for (_, r), c in zip(uu.iterrows(), colors):
            fig.add_scatter(x=[r.lo, r.hi], y=[r["name"]] * 2, mode="lines", line=dict(color=c, width=3),
                            hoverinfo="skip", showlegend=False)
        fig.add_scatter(x=uu.est, y=uu.name, mode="markers", marker=dict(size=11, color=colors, line=dict(color=PAPER, width=2)),
                        customdata=np.c_[uu.lo, uu.hi, uu.p, uu.cpo_2021_25_mt / 5],
                        hovertemplate="%{y}: %{x:.1f}% (CI %{customdata[0]:.1f} to %{customdata[1]:.1f}, p = %{customdata[2]:.3f}); "
                                      "%{customdata[3]:.1f} Mt/yr<extra></extra>", showlegend=False)
        fig.add_vline(x=0, line_color=MUTED)
        fig.update_xaxes(title="% output per +1 °C ONI (6–14 months earlier)", ticksuffix="%")
        st.plotly_chart(layout(fig, 520), width="stretch")
    with c2:
        st.markdown("### One state, up close")
        lab = dict(zip(u.name, u.unit))
        name = st.selectbox("State or region", list(lab), index=list(lab).index("Sabah"))
        code = lab[name]
        pn = D["panel"].query("unit == @code").set_index("date")
        roll = pn.cpo_t.rolling(12).sum()
        yoy = (roll / roll.shift(12) - 1) * 100
        onil = D["oni"].set_index("date").oni.shift(11).rolling(9).mean()
        fig = go.Figure()
        fig.add_scatter(x=yoy.index, y=yoy, line=dict(color=REGION.get(code, GREEN), width=2.4), name="output, 12-m vs year before",
                        hovertemplate="%{x|%b %Y}: %{y:.1f}%<extra></extra>")
        hline0(fig)
        fig.update_yaxes(title="12-month output vs a year earlier (%)", ticksuffix="%")
        st.plotly_chart(layout(fig, 250, showlegend=False), width="stretch")
        fig = go.Figure()
        o = onil.loc["2001-01-01":]
        fig.add_bar(x=o.index, y=o, marker_color=[oni_color(v) for v in o.fillna(0)],
                    hovertemplate="%{x|%b %Y}: %{y:+.2f}<extra>ONI, 11–19 months earlier</extra>")
        fig.update_yaxes(title="ONI ~a year earlier")
        st.plotly_chart(layout(fig, 200, showlegend=False, bargap=0), width="stretch")
        r = u.set_index("unit").loc[code]
        st.markdown(f"""<div class="note-card"><b>{name}</b>: {r.est:+.1f}% per +1 °C ONI
        (95% CI {r.lo:+.1f} to {r.hi:+.1f}). {r.dry_month_share:.0f}% of months since 1998 had under 100 mm of rain;
        average output 2021–25: {r.cpo_2021_25_mt / 5:.1f} Mt a year. Two panels, one time axis: red bars a year before
        tend to line up with dips in the line.</div>""", unsafe_allow_html=True)

# ============================================================================= Forecast lab
with tab4:
    st.markdown("### Does El Niño information improve forecasts?")
    h = st.slider("Forecast horizon (months ahead)", 1, 12, 9)
    labels = {"ridge_enso": "Ridge + El Niño & weather", "ridge_base": "Ridge, no weather",
              "seasonal_naive": "Same month last year", "naive_drift": "Last year + trend",
              "ets": "Holt-Winters (ETS)", "gbm_enso": "Gradient boosting + El Niño"}
    bt = D["bt"]
    bt = bt.assign(ape=(bt.pred_t - bt.actual_t).abs() / bt.actual_t * 100)
    c1, c2 = st.columns([1, 1.4])
    with c1:
        g = bt[bt.h == h]
        tab = pd.DataFrame({"all months": g.groupby("model").ape.mean(),
                            "after strong El Niños": g[g.el_nino_aftermath].groupby("model").ape.mean()})
        tab.index = [labels[i] for i in tab.index]
        fig = go.Figure()
        for colname, c in [("all months", GREY), ("after strong El Niños", NINO)]:
            fig.add_bar(y=tab.index, x=tab[colname], orientation="h", name=colname, marker_color=c,
                        hovertemplate="%{y}: %{x:.2f}%<extra>" + colname + "</extra>")
        fig.update_xaxes(title=f"mean absolute % error, {h} months ahead", ticksuffix="%")
        st.plotly_chart(layout(fig, 330, barmode="group", bargap=0.3), width="stretch")
        st.caption("Three models shown here; the full six-model comparison is in the notebook and the table below.")
    with c2:
        g = bt[bt.h == h].assign(err=lambda x: (x.pred_t / x.actual_t - 1) * 100)
        e = g.pivot_table(index="tau", columns="model", values="err").rolling(3, center=True).mean()
        fig = go.Figure()
        for pk in ["2009-12-01", "2015-12-01", "2023-12-01"]:
            t = pd.Timestamp(pk)
            fig.add_vrect(x0=t + pd.DateOffset(months=6), x1=t + pd.DateOffset(months=18), fillcolor=NINO,
                          opacity=0.07, line_width=0)
        fig.add_scatter(x=e.index, y=e.ridge_base, name="no weather", line=dict(color=GREY, width=2),
                        hovertemplate="%{x|%b %Y}: %{y:+.1f}%<extra>no weather</extra>")
        fig.add_scatter(x=e.index, y=e.ridge_enso, name="+ El Niño & weather", line=dict(color=GREEN, width=2.6),
                        hovertemplate="%{x|%b %Y}: %{y:+.1f}%<extra>+ El Niño</extra>")
        hline0(fig)
        fig.update_yaxes(title="forecast error (%), 3-month mean", ticksuffix="%")
        st.plotly_chart(layout(fig, 330, hovermode="x unified"), width="stretch")
    full = met[met.horizon == "h1-12"].pivot_table(index="model", columns="subset", values="mape").round(2)
    full.index = [labels[i] for i in full.index]
    full.columns = ["All months", "After strong El Niños"]
    c3, c4 = st.columns(2)
    with c3:
        st.markdown("**Mean absolute % error, all horizons (1–12 months)**")
        st.dataframe(full.sort_values(full.columns[0]), width="stretch")
    with c4:
        st.markdown("**Diebold–Mariano tests** (negative = first model more accurate)")
        dm = D["dm"].copy()
        short = {"ridge_enso": "+El Niño", "ridge_base": "no weather", "seasonal_naive": "last year"}
        dm["test"] = dm.a.map(short) + " vs " + dm.b.map(short)
        dm["months"] = dm.subset.map({"all": "all", "el_nino_aftermath": "after El Niño"})
        dm = dm.rename(columns={"h": "horizon", "dm_stat": "DM stat", "p_value": "p"})
        st.dataframe(dm[["test", "horizon", "months", "DM stat", "p"]].round(3), hide_index=True,
                     width="stretch")
    st.markdown("""<div class="note-card">Every forecast was made with only the data available at the time
    (re-trained each month from 2010). The El Niño signal adds nothing at 3 months — the bunches are already on the
    palms — and the most at 9–12 months, the horizon of labour, fertiliser and forward-sales planning.</div>""",
                unsafe_allow_html=True)

# ============================================================================= Method
with tab5:
    st.markdown("### Data")
    st.markdown("""
| Data | Source | Coverage |
|---|---|---|
| CPO production & oil extraction rate, 11 states | Malaysian Palm Oil Board (MPOB) | Jan 2000 – Nov 2026 |
| Stocks, exports, FFB price | MPOB monthly summary | Jan 2008 – Nov 2026 |
| Oceanic Niño Index | NOAA Climate Prediction Center | 1995 – Sep–Nov 2026 |
| Rain & max temperature, 17 locations | ERA5 via Open-Meteo (model pinned to ERA5) | Jan 1998 – Nov 2026 |
| Global palm oil price | IMF via FRED (PPOILUSDM) | Jan 1992 – Oct 2026 |

Rejected after checks: NASA POWER rainfall (drifts upward from 2021, impossible values in 2026) and Open-Meteo's
default blend (model switch in 2017 lifts rainfall by ~60%).
""")
    st.markdown("### Method")
    st.markdown("""
* **Pipeline:** raw → bronze (as-is, SHA-256) → silver (typed, revised figures, ONI centre-month, soil-water bucket)
  → gold (state/region/national panel, production-weighted weather, Ramadan/Eid shares). 21 data tests.
* **Effect model:** `log(CPO per day) ~ month + Ramadan/Eid + spline trend (7 df) + mean ONI 6–14 months earlier`,
  Newey–West errors; lag profiles, placebo with future ONI, trend sensitivity, event study, per-state models.
* **Forecasts:** direct ridge per horizon, rolling origin 2010–2026, compared with seasonal naive, ETS and gradient
  boosting; Diebold–Mariano tests.
* **Scenario:** no-El Niño baseline × estimated effect along two ONI analog paths; range includes the 95% CI.
""")
    st.markdown("### Caveats")
    st.markdown("""
* Observational evidence: supported by timing, a placebo, consistency across states and out-of-sample skill,
  not an experiment.
* The 2026 event exceeds every past event; the scenario extrapolates a linear effect.
* Monthly state statistics, not estate data; planted area, tree age, fertiliser and labour are absorbed by the trend.
""")
    st.caption("Code, notebooks and data: github.com/febrifaresi/elnino-palm-oil")
