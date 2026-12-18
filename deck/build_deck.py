"""Generate the Slides-artifact files (project/deck.json, deck.css, slides/*.html) from results."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "data" / "gold" / "results"
REP = ROOT / "reports"
OUT = Path(__file__).resolve().parent / "artifact" / "project"
SL = OUT / "slides"
SL.mkdir(parents=True, exist_ok=True)

E = json.loads((REP / "effect_results.json").read_text())
F = json.loads((REP / "forecast_results.json").read_text())
P = json.loads((REP / "projection_results.json").read_text())

PAPER, INK, SOFT, MUTED, RULE = "#FAF6EE", "#1E2A24", "#46524C", "#6B675F", "#E1D9C8"
GREEN, NINO, NINA, OCHRE, VIOLET, GREY, DARKGREY = "#0E7A55", "#C2452D", "#1C6FB5", "#B06F00", "#7048A8", "#A39E93", "#5E5A52"
DARK, ONDARK = "#13261E", "#EFE8D8"

slides = {}


def f1(x, d=1):
    return f"{x:.{d}f}".replace("-", "−")


def lbl(x, y, text, cls="lbl", style=""):
    return f'<p class="{cls}" style="left:{x:.0f}px;top:{y:.0f}px;{style}">{text}</p>'


# ----------------------------------------------------------------------------- 1 cover
slides["cover"] = f"""<section id="cover" class="cover">
<p class="eyebrow light">Data science portfolio · December 2026</p>
<h1>El Niño and<br>Malaysian palm oil</h1>
<p class="cover-sub">A year-long delay, a record event, and what it means for 2027</p>
<p class="cover-meta">27 years of monthly MPOB output for 11 states · ERA5 weather at 17 plantation locations · NOAA El Niño index</p>
<aside>The question: does El Niño cut Malaysian palm oil output, by how much and when, and what does the 2026 event imply for 2027 and 2028.</aside>
</section>"""

# ----------------------------------------------------------------------------- 2 answer
m = E["main_effect_pct_per_oni"]
mape9 = pd.read_csv(RES / "forecast_metrics.csv").query("subset=='el_nino_aftermath' and horizon=='h9'").set_index("model").mape
s27 = P["scenario_annual"]["2027"]
slides["answer"] = f"""<section id="answer" class="light">
<p class="eyebrow">The answer up front</p>
<h2>El Niño cuts output about a year later, and 2027 will feel it</h2>
<div class="trio">
<div class="stat"><p class="num">{f1(m['est'])}%</p><h3>output per +1 °C of El Niño</h3><p class="small">felt 9–12 months later; 95% CI {f1(m['lo'])}% to {f1(m['hi'])}%</p></div>
<div class="stat"><p class="num">{f1(mape9['ridge_enso'])}%</p><h3>forecast error, 9 months ahead</h3><p class="small">after strong El Niños, vs {f1(mape9['ridge_base'])}% without El Niño information</p></div>
<div class="stat"><p class="num accent">{f1(s27['central_mt'])} Mt</p><h3>2027 scenario</h3><p class="small">{f1(abs(s27['central_vs_neutral_pct']),0)}% below a no-El Niño year (range {f1(s27['low_mt'])}–{f1(s27['high_mt'])} Mt), deepest around September</p></div>
</div>
<aside>Three numbers. The effect is clear and delayed; knowing it makes forecasts sharper exactly when they matter; and the record 2026 event points to roughly 1.4 Mt less crude palm oil in 2027.</aside>
</section>"""

# ----------------------------------------------------------------------------- 3 context: stripes
oni = pd.read_parquet(ROOT / "data/silver/oni_month.parquet").query("date >= '1996-01-01'")
q = oni.set_index("date").oni.resample("QS").mean()


def oni_hex(v):
    t = max(-1, min(1, v / 2.5))
    c0 = np.array([0xE8, 0xE1, 0xD3])
    c1 = np.array([0xC2, 0x45, 0x2D]) if t > 0 else np.array([0x1C, 0x6F, 0xB5])
    c = (c0 + (c1 - c0) * abs(t)).astype(int)
    return "#%02x%02x%02x" % tuple(c)


W, H = 1664, 150
bw = W / len(q)
rects = "".join(f'<rect x="{i*bw:.2f}" y="0" width="{bw+0.6:.2f}" height="{H}" fill="{oni_hex(v)}"/>' for i, v in enumerate(q.values))
last = oni.iloc[-1]
yr_lbls = "".join(lbl(i * bw, H + 14, f"{d.year}", "axis") for i, d in enumerate(q.index) if d.month == 1 and d.year % 5 == 0)
slides["context"] = f"""<section id="context" class="dark">
<p class="eyebrow light">Why now</p>
<h2 class="ondark">The strongest El Niño on record is under way</h2>
<div class="stripes" style="position:absolute;left:128px;top:420px;width:{W}px;height:{H+60}px">
<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" aria-label="El Niño index by quarter, 1996 to 2026: red El Niño spells around 1997, 2009, 2015, 2023 and the deepest red at the end, in 2026">{rects}</svg>
{yr_lbls}
</div>
<div class="row3" style="position:absolute;left:128px;top:700px;width:1664px">
<div><p class="num ondark">+{last.oni:.2f} °C</p><p class="small ondark2">Oceanic Niño Index, Sep–Nov 2026. Previous record +2.59 (2015/16)</p></div>
<div><p class="num ondark">≈20 Mt</p><p class="small ondark2">crude palm oil Malaysia produces a year, about a quarter of world supply</p></div>
<div><p class="num ondark">9–12 mo</p><p class="small ondark2">the horizon of labour, fertiliser and forward-sales decisions</p></div>
</div>
<aside>Each stripe is a quarter: red is El Niño, blue La Niña. The 2026 stripe is the deepest red since the index began. Plantation groups and traders plan nine to twelve months out, which is exactly where El Niño bites.</aside>
</section>"""

# ----------------------------------------------------------------------------- 4 data
slides["data"] = """<section id="data" class="light">
<p class="eyebrow">Data and pipeline</p>
<h2>Five public sources, checked before they were trusted</h2>
<div class="two">
<table class="tbl">
<tr><th>Data</th><th>Source</th><th>Months</th></tr>
<tr><td>CPO output &amp; extraction rate, 11 states</td><td>MPOB (free account)</td><td>2000–2026</td></tr>
<tr><td>Stocks, exports, fruit price</td><td>MPOB summary</td><td>2008–2026</td></tr>
<tr><td>El Niño index (ONI)</td><td>NOAA</td><td>1995–2026</td></tr>
<tr><td>Rain &amp; max temperature, 17 locations</td><td>ERA5 via Open-Meteo</td><td>1998–2026</td></tr>
<tr><td>Global palm oil price</td><td>IMF via FRED</td><td>1992–2026</td></tr>
</table>
<div class="side">
<h3>Raw → bronze → silver → gold</h3>
<p class="body">Files kept as-is with a fingerprint; revised MPOB figures; ONI dated to its centre month; weather weighted by each state’s output; Ramadan and Eid shares. 21 data tests: states sum exactly to the national total in all 323 months.</p>
<h3>Rejected</h3>
<p class="body">NASA POWER rainfall drifts upward from 2021. Open-Meteo’s default blend switches model in 2017 and lifts rain by ~60%. Pinned to ERA5 instead.</p>
</div>
</div>
<aside>Two weather sources failed simple consistency checks before any modelling. Catching that is part of the work: either would have produced a fake trend in rainfall.</aside>
</section>"""

# ----------------------------------------------------------------------------- 5 timing: lag profile
lp = pd.read_csv(RES / "oni_lag_profile.csv")
CW, CH, X0, X1, YT, YB = 1040, 560, 90, 1020, 20, 500
ymin, ymax = -6.0, 5.0
xs = lambda k: X0 + (X1 - X0) * k / 36
ys = lambda v: YT + (YB - YT) * (ymax - v) / (ymax - ymin)
band = " ".join(f"{xs(r.lag):.1f},{ys(r.hi):.1f}" for r in lp.itertuples()) + " " + \
       " ".join(f"{xs(r.lag):.1f},{ys(r.lo):.1f}" for r in lp[::-1].itertuples())
line = " ".join(f"{xs(r.lag):.1f},{ys(r.est):.1f}" for r in lp.itertuples())
grid = "".join(f'<line x1="{X0}" x2="{X1}" y1="{ys(v):.1f}" y2="{ys(v):.1f}" stroke="{RULE}" stroke-width="1.5"/>' for v in (-6, -4, -2, 2, 4))
ylab = "".join(lbl(X0 - 14, ys(v) - 15, f"{f1(v,0)}%", "axis", "width:70px;text-align:right;transform:translateX(-70px)") for v in (-6, -4, -2, 0, 2, 4))
xlab = "".join(lbl(xs(k) - 20, YB + 12, str(k), "axis", "width:40px;text-align:center") for k in range(0, 37, 6))
pk = lp.loc[lp.est.idxmin()]
slides["timing"] = f"""<section id="timing" class="light">
<p class="eyebrow">Finding 1 · timing</p>
<h2>Nothing in the same month; the hit lands 9–12 months later</h2>
<div style="position:absolute;left:128px;top:330px;width:{CW}px;height:{CH+60}px">
<svg width="{CW}" height="{CH}" viewBox="0 0 {CW} {CH}" aria-label="Effect of a +1 °C El Niño index on output by lag: near zero for 0 to 5 months, falling to about −3.9% at 11 months, back to zero by 16 months">
<rect x="{xs(6):.1f}" y="{YT}" width="{xs(14)-xs(6):.1f}" height="{YB-YT}" fill="{NINO}" fill-opacity="0.09"/>
{grid}<line x1="{X0}" x2="{X1}" y1="{ys(0):.1f}" y2="{ys(0):.1f}" stroke="{MUTED}" stroke-width="2"/>
<polygon points="{band}" fill="{GREEN}" fill-opacity="0.16"/>
<polyline points="{line}" fill="none" stroke="{GREEN}" stroke-width="5" stroke-linejoin="round"/>
<circle cx="{xs(pk.lag):.1f}" cy="{ys(pk.est):.1f}" r="9" fill="{GREEN}" stroke="{PAPER}" stroke-width="3"/>
</svg>
{ylab}{xlab}
{lbl(X0 + 300, YB + 52, "months between the El Niño reading and the output month", "axis")}
{lbl(xs(6) + 8, YT + 6, "window used in the model", "axis", f"color:{NINO}")}
{lbl(xs(pk.lag) + 22, ys(pk.est) + 8, f"lag {int(pk.lag)}: {f1(pk.est)}%", "callout")}
</div>
<div class="note" style="position:absolute;left:1260px;top:340px;width:532px">
<h3>Why a year?</h3>
<p class="body">Heat and drought make young flower clusters abort. Those bunches would have been harvested about a year later, so the gap shows up then.</p>
<p class="body">Band: 95% interval. One regression per lag, controlling for trend, season, Ramadan and Eid.</p>
</div>
<aside>Each point is a separate regression of output on the El Niño index lagged by that many months. Zero effect for the first five months, then a clear trough at nine to twelve.</aside>
</section>"""

# ----------------------------------------------------------------------------- 6 size & robustness
rob = pd.read_csv(RES / "robustness.csv").set_index("spec")
rows = [("Main model (trend 7 df)", "main (spline 7 df)"), ("More flexible trend (12 df)", "flexible trend (12 df)"),
        ("Smoother trend (4 df)", "smoother trend (4 df)"), ("+ COVID labour-shortage control", "+ COVID labour shortage dummy"),
        ("Without 2015–2017", "drop 2015-2017"), ("Since 2008 only", "since 2008 only"),
        ("Placebo: El Niño 6–14 months in the future", "placebo: future ONI (6-14 ahead)")]
sg = lambda x: ("+" if x > 0 else "") + f1(x)
trs = "".join(f"<tr><td>{a}</td><td class='r'>{sg(rob.loc[b,'est'])}%</td><td class='r'>{f1(rob.loc[b,'lo'],2)} to {f1(rob.loc[b,'hi'],2)}</td><td class='r'>{rob.loc[b,'p']:.3f}</td></tr>" for a, b in rows)
slides["size"] = f"""<section id="size" class="light">
<p class="eyebrow">Finding 2 · size</p>
<h2>About −4% per degree, and it survives the obvious checks</h2>
<div class="two">
<div>
<p class="num">{f1(m['est'])}%</p>
<p class="body">Malaysian crude palm oil output for each +1 °C in the El Niño index, averaged over the 6–14 months before.</p>
<p class="body">Honest range across trend choices: <b>−2% to −5%</b>. The sign never flips.</p>
</div>
<table class="tbl">
<tr><th>Specification</th><th class="r">Effect</th><th class="r">95% CI</th><th class="r">p</th></tr>
{trs}
</table>
</div>
<aside>The placebo matters most: if a shared trend were driving the result, future El Niño would also “predict” today’s output. It does not (p = 0.25).</aside>
</section>"""

# ----------------------------------------------------------------------------- 7 events
path = pd.read_csv(RES / "event_path.csv")
strong = path[path.event.isin(["2009/10", "2015/16", "2023/24"])].groupby("k").dev_3m_pct
mean, lo_, hi_ = strong.mean(), strong.min(), strong.max()
ks = [k for k in mean.index if -12 <= k <= 34 and not np.isnan(mean[k])]
CW, CH, X0, X1, YT, YB = 980, 500, 90, 960, 20, 440
ymin, ymax = -22.0, 14.0
xs = lambda k: X0 + (X1 - X0) * (k + 12) / 46
ys = lambda v: YT + (YB - YT) * (ymax - v) / (ymax - ymin)
band = " ".join(f"{xs(k):.1f},{ys(hi_[k]):.1f}" for k in ks) + " " + " ".join(f"{xs(k):.1f},{ys(lo_[k]):.1f}" for k in ks[::-1])
line = " ".join(f"{xs(k):.1f},{ys(mean[k]):.1f}" for k in ks)
grid = "".join(f'<line x1="{X0}" x2="{X1}" y1="{ys(v):.1f}" y2="{ys(v):.1f}" stroke="{RULE}" stroke-width="1.5"/>' for v in (-20, -10, 10))
ylab = "".join(lbl(X0 - 84, ys(v) - 15, f"{f1(v,0)}%", "axis", "width:70px;text-align:right") for v in (-20, -10, 0, 10))
xlab = "".join(lbl(xs(k) - 30, YB + 12, ("peak" if k == 0 else (f"+{k}" if k > 0 else f1(k, 0))), "axis", "width:60px;text-align:center") for k in (-12, 0, 12, 24))
ev = pd.read_csv(RES / "event_summary.csv").query("complete").set_index("event")
evrows = "".join(f"<tr><td>{e}</td><td class='r'>+{ev.loc[e,'peak_oni']:.2f}</td><td class='r'>{f1(ev.loc[e,'mean_dev_pct'])}%</td><td class='r'>{f1(ev.loc[e,'gap_kt']/1000,2)} Mt</td></tr>" for e in ["2009/10", "2015/16", "2023/24", "2018/19"])
w614 = mean.loc[6:14].mean()
slides["events"] = f"""<section id="events" class="light">
<p class="eyebrow">Finding 3 · event by event</p>
<h2>Strong events cost about a million tonnes each</h2>
<div style="position:absolute;left:128px;top:330px;width:{CW}px;height:{CH+50}px">
<svg width="{CW}" height="{CH}" viewBox="0 0 {CW} {CH}" aria-label="Output versus normal after the three strong El Niño peaks: average dips to about −11% around 12 months after the peak, then recovers">
<rect x="{xs(6):.1f}" y="{YT}" width="{xs(14)-xs(6):.1f}" height="{YB-YT}" fill="{NINO}" fill-opacity="0.09"/>
{grid}<line x1="{X0}" x2="{X1}" y1="{ys(0):.1f}" y2="{ys(0):.1f}" stroke="{MUTED}" stroke-width="2"/>
<line x1="{xs(0):.1f}" x2="{xs(0):.1f}" y1="{YT}" y2="{YB}" stroke="{MUTED}" stroke-width="2" stroke-dasharray="4 6"/>
<polygon points="{band}" fill="{NINO}" fill-opacity="0.14"/>
<polyline points="{line}" fill="none" stroke="{NINO}" stroke-width="5" stroke-linejoin="round"/>
</svg>
{ylab}{xlab}
{lbl(X0 + 300, YB + 50, "months after the El Niño peak", "axis")}
{lbl(xs(15) + 6, ys(-15), f"months 6–14: {f1(w614)}% on average", "callout")}
</div>
<div style="position:absolute;left:1200px;top:340px;width:592px">
<table class="tbl compact">
<tr><th>Event</th><th class="r">Peak</th><th class="r">Output</th><th class="r">Lost</th></tr>
{evrows}
</table>
<p class="small" style="margin-top:24px">Red line: mean of 2009/10, 2015/16 and 2023/24 (band: their range), 3-month average of output vs trend and season. 2023/24 was mild in Malaysia: local rain was 14% above normal.</p>
</div>
<aside>The deviation is measured against a trend fitted on all months, so it is conservative: the trend absorbs part of each dip.</aside>
</section>"""

# ----------------------------------------------------------------------------- 8 channel
slides["channel"] = f"""<section id="channel" class="light">
<p class="eyebrow">Finding 4 · channel</p>
<h2>Heat and dry months, 8–10 months before harvest</h2>
<div class="quad">
<div class="card"><p class="num-m" style="color:{NINO}">{f1(E['tmax_peak']['est'])}%</p><h3>per +1 °C of maximum temperature</h3><p class="small">{int(E['tmax_peak']['lag'])} months earlier (t = {f1(E['tmax_peak']['t'])})</p></div>
<div class="card"><p class="num-m" style="color:{NINA}">+{f1(E['rain_peak']['est'])}%</p><h3>per +10% more rain</h3><p class="small">{int(E['rain_peak']['lag'])} months earlier (t = {f1(E['rain_peak']['t'])})</p></div>
<div class="card"><p class="num-m" style="color:{VIOLET}">+{f1(E['oer_peak_positive']['est'],2)} pp</p><h3>oil extraction rate, same month</h3><p class="small">drier fruit carries more oil</p></div>
<div class="card"><p class="num-m" style="color:{VIOLET}">{f1(E['oer_peak_negative']['est'],2)} pp</p><h3>oil extraction rate, {int(E['oer_peak_negative']['lag'])} months later</h3><p class="small">stressed palms, poorer bunches</p></div>
</div>
<p class="body" style="margin-top:40px">Heat and dryness arrive together in an El Niño, so the data can’t split them; the El Niño index itself is the earliest and cleanest warning. 2026 so far is the hottest El Niño on record in Malaysia (+0.9 °C) but only mildly dry (−6% rain).</p>
<aside>The extraction-rate effect is small next to the bunch effect: a tenth of a point on a 20% base is about half a percent of output.</aside>
</section>"""

# ----------------------------------------------------------------------------- 9 by state
u = pd.read_csv(RES / "by_unit.csv")
order = ["MY", "PM", "SBH", "SWK"]
st_ = u[~u.unit.isin(order)].sort_values("est")
uu = pd.concat([u.set_index("unit").loc[order].reset_index(), st_])
CW, ROWH, X0, X1 = 1180, 44, 360, 1140
vmin, vmax = -16.0, 3.0
xs = lambda v: X0 + (X1 - X0) * (v - vmin) / (vmax - vmin)
reg = {"PM": GREEN, "SBH": OCHRE, "SWK": VIOLET, "MY": INK}
svg_rows, labs = [], []
for i, r in enumerate(uu.itertuples()):
    y = 22 + i * ROWH + (16 if i >= 4 else 0)
    c = reg.get(r.unit, DARKGREY if r.p < 0.05 else GREY)
    svg_rows.append(f'<line x1="{xs(r.lo):.1f}" x2="{xs(r.hi):.1f}" y1="{y}" y2="{y}" stroke="{c}" stroke-width="5" stroke-linecap="round"/>'
                    f'<circle cx="{xs(r.est):.1f}" cy="{y}" r="10" fill="{c}" stroke="{PAPER}" stroke-width="3"/>')
    name = r.name + ("" if r.p < 0.05 else " (n.s.)")
    labs.append(lbl(0, y - 17, name, "axis-l", f"width:330px;text-align:right{';font-weight:600' if r.unit in order else ''}"))
CH = 22 + len(uu) * ROWH + 16
grid = "".join(f'<line x1="{xs(v):.1f}" x2="{xs(v):.1f}" y1="0" y2="{CH-10}" stroke="{RULE}" stroke-width="1.5"/>' for v in (-15, -10, -5))
xl = "".join(lbl(xs(v) - 30, CH, f"{f1(v,0)}%", "axis", "width:60px;text-align:center") for v in (-15, -10, -5, 0))
slides["states"] = f"""<section id="states" class="light">
<p class="eyebrow">Finding 5 · where</p>
<h2>Every state is hit; Sabah hardest, Sarawak least</h2>
<div style="position:absolute;left:128px;top:300px;width:{CW}px;height:{CH+50}px">
<svg width="{CW}" height="{CH}" viewBox="0 0 {CW} {CH}" aria-label="Effect per +1 °C El Niño index by state with 95% intervals; all negative, from about −2% in Terengganu to −9% in Kedah">
{grid}<line x1="{xs(0):.1f}" x2="{xs(0):.1f}" y1="0" y2="{CH-10}" stroke="{MUTED}" stroke-width="2"/>
{''.join(svg_rows)}
</svg>
{''.join(labs)}{xl}
</div>
<div style="position:absolute;left:1380px;top:320px;width:412px">
<p class="num-m">{E['units_negative']}/{E['units_total']}</p><p class="small">estimates negative; {E['units_significant_5pct']} significant at 5%</p>
<p class="body" style="margin-top:28px">Sarawak is the wettest region (about 1% of months under 100 mm of rain), so El Niño rarely pushes it into real water stress.</p>
</div>
<aside>Dots are the estimates, lines the 95% intervals; grey lines with “n.s.” are not significant at 5%.</aside>
</section>"""

# ----------------------------------------------------------------------------- 10 forecasting
met = pd.read_csv(RES / "forecast_metrics.csv")
mm = met[met.horizon == "h1-12"].pivot_table(index="model", columns="subset", values="mape")
models = [("seasonal_naive", "Same month last year"), ("ets", "Holt-Winters (ETS)"), ("gbm_enso", "Gradient boosting + El Niño"),
          ("ridge_base", "Ridge, no weather"), ("ridge_enso", "Ridge + El Niño & weather")]
bars = ""
scale = 640 / 13
for mod, name in models:
    hl = mod == "ridge_enso"
    a, b = mm.loc[mod, "all"], mm.loc[mod, "el_nino_aftermath"]
    bars += f"""<div class="brow{' hl' if hl else ''}"><p class="bname">{name}</p>
<div class="bars"><div class="bar" style="width:{a*scale:.0f}px;background:{GREEN if hl else GREY}"></div><p class="bval">{a:.1f}%</p>
<div class="bar" style="width:{b*scale:.0f}px;background:{NINO if hl else '#D9B8AE'}"></div><p class="bval">{b:.1f}%</p></div></div>"""
dm = pd.DataFrame(F["dm_tests"])
p9 = dm[(dm.h == 9) & (dm.subset == "el_nino_aftermath")].p_value.iloc[0]
p12 = dm[(dm.h == 12) & (dm.subset == "el_nino_aftermath")].p_value.iloc[0]
m12 = met.query("subset=='el_nino_aftermath' and horizon=='h12'").set_index("model").mape
slides["forecast"] = f"""<section id="forecast" class="light">
<p class="eyebrow">Does it help forecasting?</p>
<h2>El Niño information sharpens forecasts exactly when the dip arrives</h2>
<div style="position:absolute;left:128px;top:330px;width:1080px">
<p class="legend"><span class="sw" style="background:{GREY}"></span>all months, 2010–2026 <span class="sw" style="background:#D9B8AE;margin-left:28px"></span>6–18 months after strong El Niños</p>
{bars}
<p class="small" style="margin-top:12px">Mean absolute % error over horizons 1–12 months; every forecast re-trained on data available at the time.</p>
</div>
<div style="position:absolute;left:1300px;top:340px;width:492px">
<h3>After strong El Niños</h3>
<p class="body">9 months ahead: <b>{mape9['ridge_base']:.1f}% → {mape9['ridge_enso']:.1f}%</b> (p = {p9:.2f})</p>
<p class="body">12 months ahead: <b>{m12['ridge_base']:.1f}% → {m12['ridge_enso']:.1f}%</b> (p = {p12:.2f})</p>
<p class="body">3 months ahead: no gain. The bunches are already on the palm.</p>
<p class="body">Gradient boosting overfits ~200 training months; the simple model wins.</p>
</div>
<aside>Rolling origin, not a random split: neighbouring months share weather and trees, so a random split would leak the future and overstate skill.</aside>
</section>"""

# ----------------------------------------------------------------------------- 11 outlook
nat = pd.read_parquet(ROOT / "data/silver/national_month.parquet").set_index("date").cpo_prod_t
years = list(range(2019, 2026))
vals = [nat[str(y)].sum() / 1e6 for y in years] + [P["estimate_2026_mt"]] + [P["scenario_annual"][str(y)]["central_mt"] for y in (2027, 2028)]
labs_y = [str(y) for y in years] + ["2026*", "2027", "2028"]
base, top, BH = 0.0, 21.0, 430
bar_html = ""
for lab_, v in zip(labs_y, vals):
    h = (v - base) / (top - base) * BH
    col = NINO if lab_ in ("2027", "2028") else (DARKGREY if lab_ == "2026*" else GREY)
    bar_html += f'<div class="vcol"><p class="vval">{v:.1f}</p><div class="vbar" style="height:{h:.0f}px;background:{col}"></div><p class="vlab">{lab_}</p></div>'
sc = pd.read_csv(RES / "projection_scenario.csv", parse_dates=["tau"])
g = sc.assign(c=sc.central_t / sc.neutral_t - 1, lo=sc.beta_lo_t / sc.neutral_t - 1, hi=sc.beta_hi_t / sc.neutral_t - 1)
gc, glo, ghi = g.groupby("tau").c.mean() * 100, g.groupby("tau").lo.min() * 100, g.groupby("tau").hi.max() * 100
CW, CH, X0, X1, YT, YB = 760, 420, 70, 740, 20, 380
ymin, ymax = -16.0, 4.0
n = len(gc)
xs = lambda i: X0 + (X1 - X0) * i / (n - 1)
ys = lambda v: YT + (YB - YT) * (ymax - v) / (ymax - ymin)
band = " ".join(f"{xs(i):.1f},{ys(v):.1f}" for i, v in enumerate(ghi)) + " " + " ".join(f"{xs(i):.1f},{ys(v):.1f}" for i, v in list(enumerate(glo))[::-1])
line = " ".join(f"{xs(i):.1f},{ys(v):.1f}" for i, v in enumerate(gc))
imin = int(np.argmin(gc.values))
ylab = "".join(lbl(X0 - 76, ys(v) - 15, f"{f1(v,0)}%", "axis", "width:66px;text-align:right") for v in (-15, -10, -5, 0))
xl = "".join(lbl(xs(i) - 50, YB + 10, f"{t:%b %Y}", "axis", "width:100px;text-align:center") for i, t in enumerate(gc.index) if t.month in (1, 7))
grid = "".join(f'<line x1="{X0}" x2="{X1}" y1="{ys(v):.1f}" y2="{ys(v):.1f}" stroke="{RULE}" stroke-width="1.5"/>' for v in (-15, -10, -5))
slides["outlook"] = f"""<section id="outlook" class="light">
<p class="eyebrow">Outlook</p>
<h2>2027: about 7% less palm oil, deepest around September</h2>
<div style="position:absolute;left:128px;top:330px;width:820px">
<h3>Annual output, Mt CPO</h3>
<div class="vbars">{bar_html}</div>
<p class="small">Bars start at zero. *2026 = Jan–Nov actual + Dec forecast. 2027–28: El Niño scenario; no-El Niño level ≈ 20.2 Mt. 2027 range {f1(s27['low_mt'])}–{f1(s27['high_mt'])} Mt.</p>
</div>
<div style="position:absolute;left:1020px;top:330px;width:{CW+20}px;height:{CH+120}px">
<h3>Monthly output vs a no-El Niño year</h3>
<div style="position:absolute;left:0;top:60px;width:{CW}px;height:{CH+40}px">
<svg width="{CW}" height="{CH}" viewBox="0 0 {CW} {CH}" aria-label="Scenario: output falls steadily from December 2026 to about −10% in September 2027, then recovers to normal by mid-2028">
{grid}<line x1="{X0}" x2="{X1}" y1="{ys(0):.1f}" y2="{ys(0):.1f}" stroke="{MUTED}" stroke-width="2"/>
<polygon points="{band}" fill="{NINO}" fill-opacity="0.14"/>
<polyline points="{line}" fill="none" stroke="{NINO}" stroke-width="5" stroke-linejoin="round"/>
<circle cx="{xs(imin):.1f}" cy="{ys(gc.iloc[imin]):.1f}" r="9" fill="{NINO}" stroke="{PAPER}" stroke-width="3"/>
</svg>
{ylab}{xl}
{lbl(xs(imin) + 18, ys(gc.iloc[imin]) + 6, f"{gc.index[imin]:%b %Y}: {f1(gc.iloc[imin],0)}%", "callout")}
</div>
</div>
<aside>The scenario multiplies a no-El Niño baseline by the estimated effect along two possible paths for the El Niño index (fading like 1997/98 or like 2015/16); the band adds the effect’s 95% interval. The 12-month forecast model agrees on the direction: 19.6 Mt for Dec 2026–Nov 2027, 3.9% below the same model without El Niño information.</aside>
</section>"""

# ----------------------------------------------------------------------------- 12 implications (statement)
slides["implications"] = """<section id="implications" class="dark">
<p class="eyebrow light">What a plantation group or trader can do with this</p>
<h2 class="ondark">Plan for a thin 2027 now; the signal is already in</h2>
<div class="quad dark-cards" style="margin-top:72px">
<div class="card-d"><h3 class="ondark">Labour</h3><p class="body ondark2">Size 2027 harvesting crews and contracts to a lower crop, especially in Sabah and the northern Peninsular states.</p></div>
<div class="card-d"><h3 class="ondark">Mills and logistics</h3><p class="body ondark2">Expect under-used mill capacity in Q2–Q3 2027; plan maintenance into the trough.</p></div>
<div class="card-d"><h3 class="ondark">Sales and hedging</h3><p class="body ondark2">Forward-sell less of the 2027 crop; past strong El Niños preceded tighter stocks and higher prices.</p></div>
<div class="card-d"><h3 class="ondark">Monitoring</h3><p class="body ondark2">Re-run the forecast monthly as NOAA updates the index and MPOB publishes output; watch heat, not only rain.</p></div>
</div>
<div class="row3" style="position:absolute;left:128px;top:760px;width:1664px">
<div><p class="num ondark" style="font-size:72px">+16% to +61%</p><p class="small ondark2">global palm oil price, 12 months after each strong El Niño peak</p></div>
<div><p class="num ondark" style="font-size:72px">−25% to −37%</p><p class="small ondark2">Malaysian palm oil stocks over the same 12 months</p></div>
<div><p class="small ondark2" style="margin-top:12px">Descriptive only: crude oil, biodiesel mandates and the 2010–11 commodity boom moved prices too.</p></div>
</div>
<aside>These follow from the timing: by the time the dip shows in output, the decisions that could soften it have passed. Prices: 12 months after strong peaks the global price was 16–61% higher and Malaysian stocks 25–37% lower, but other drivers moved too.</aside>
</section>"""

# ----------------------------------------------------------------------------- 13 caveats
slides["caveats"] = """<section id="caveats" class="light">
<p class="eyebrow">Limits</p>
<h2>What this analysis can and can’t say</h2>
<div class="two">
<ul class="list">
<li>Observational: backed by timing, a placebo test, every state agreeing and out-of-sample forecast gains, not an experiment.</li>
<li>2026 is stronger than any event in the data; 2027 is a linear extrapolation and could be worse.</li>
<li>Only 8 complete El Niño events; the dose–response is real but noisy (r ≈ −0.5).</li>
</ul>
<ul class="list">
<li>State statistics by mill location, not estate data; planted area, tree age, fertiliser and labour sit in the trend.</li>
<li>How flexible the trend is changes the size (−2% to −5%), not the sign.</li>
<li>Weather from 17 reanalysis grid points, not rain gauges.</li>
</ul>
</div>
</section>"""

# ----------------------------------------------------------------------------- 14 links
slides["links"] = """<section id="links" class="light">
<p class="eyebrow">Explore</p>
<h2>Code, notebooks and an interactive dashboard</h2>
<div class="trio">
<div class="stat"><h3>Repository</h3><p class="body"><a href="https://github.com/febrifaresi/elnino-palm-oil">github.com/febrifaresi/elnino-palm-oil</a></p><p class="small">One command rebuilds everything from the raw files: pipeline, 21 data tests, models, figures.</p></div>
<div class="stat"><h3>Notebooks</h3><p class="body">Pipeline · El Niño effect · Forecasting · 2027 projection</p><p class="small">Executed, with the reasoning behind each choice.</p></div>
<div class="stat"><h3>Dashboard</h3><p class="body">Outlook, event explorer, state view, forecast lab</p><p class="small">Streamlit app in the repository’s <code>dashboard/</code> folder.</p></div>
</div>
</section>"""

# ----------------------------------------------------------------------------- 15 appendix
fm = met[met.horizon == "h1-12"].pivot_table(index="model", columns="subset", values=["mape", "rmse_kt"])
names = dict(models + [("naive_drift", "Last year + trend")])
ap_rows = "".join(f"<tr><td>{names[k]}</td><td class='r'>{fm.loc[k,('mape','all')]:.2f}%</td><td class='r'>{fm.loc[k,('mape','el_nino_aftermath')]:.2f}%</td><td class='r'>{fm.loc[k,('rmse_kt','all')]:.0f}</td></tr>"
                  for k in ["ridge_enso", "ridge_base", "gbm_enso", "seasonal_naive", "ets", "naive_drift"])
slides["appendix"] = f"""<section id="appendix" class="light">
<p class="eyebrow">Appendix · method</p>
<h2>Models and how they were tested</h2>
<div class="two">
<div>
<h3>Effect model</h3>
<p class="small">log(CPO per day) ~ month + Ramadan/Eid shares + natural spline trend (7 df) + mean ONI 6–14 months earlier. Newey–West errors (12 lags). 323 months, 13 units.</p>
<h3 style="margin-top:28px">Forecast model</h3>
<p class="small">Direct ridge per horizon 1–12: calendar, recent output, growth, plus ONI over the observed part of the window, latest ONI, temperature and rain anomalies. ONI used with its one-month publication lag. Rolling origin Jan 2010 – Oct 2026, re-trained monthly, 2,358 forecasts per model; Diebold–Mariano tests.</p>
</div>
<table class="tbl compact">
<tr><th>Model</th><th class="r">MAPE all</th><th class="r">After El Niño</th><th class="r">RMSE kt</th></tr>
{ap_rows}
</table>
</div>
</section>"""

# ----------------------------------------------------------------------------- index + css
order = ["cover", "answer", "context", "data", "timing", "size", "events", "channel", "states", "forecast",
         "outlook", "implications", "caveats", "links", "appendix"]
for k, html in slides.items():
    (SL / f"{k}.html").write_text(html)

deck = {
    "v": 5, "createdOnFiles": {"v": 1, "at": "2026-12-17T23:09:42Z"}, "lists": "css",
    "format": {"v": 1, "shared": ["project/deck.css"]},
    "title": "El Niño and Malaysian Palm Oil", "cover": "cover", "order": order,
    "sections": {
        "s1": {"description": "The question, the answer and why it matters now", "start": "cover"},
        "s2": {"description": "Data and pipeline", "start": "data"},
        "s3": {"description": "Findings: timing, size, events, channel, states", "start": "timing"},
        "s4": {"description": "Forecasting and the 2027 outlook", "start": "forecast"},
        "s5": {"description": "Implications, limits and links", "start": "implications"},
    },
    "faces": {
        "newsreader": {"family": "Newsreader", "href": "https://fonts.googleapis.com/css2?family=Newsreader:wght@400..700&display=swap"},
        "instrument-sans": {"family": "Instrument Sans", "href": "https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400..700&display=swap"},
    },
    "designSystems": [],
}
(OUT / "deck.json").write_text(json.dumps(deck, indent=1, ensure_ascii=False))

css = f"""
section {{ padding:128px; background:{PAPER}; color:{INK}; font-family:'Instrument Sans', Arial, sans-serif; font-size:28px; box-sizing:border-box; }}
section.dark, section.cover {{ background:{DARK}; color:{ONDARK}; }}
h1 {{ font-family:'Newsreader', Georgia, serif; font-size:112px; line-height:1.02; font-weight:600; margin:0; color:{ONDARK}; letter-spacing:-0.01em; }}
h2 {{ font-family:'Newsreader', Georgia, serif; font-size:64px; line-height:1.08; font-weight:600; margin:0 0 40px 0; color:{INK}; max-width:1500px; }}
h2.ondark, h3.ondark {{ color:{ONDARK}; }}
h3 {{ font-family:'Instrument Sans', Arial, sans-serif; font-size:28px; font-weight:600; margin:0 0 10px 0; color:{INK}; }}
.eyebrow {{ font-size:24px; letter-spacing:0.12em; text-transform:uppercase; font-weight:600; color:{GREEN}; margin:0 0 20px 0; }}
.eyebrow.light {{ color:#8FC9AE; }}
.cover h1 {{ margin-top:150px; max-width:1500px; }}
.cover-sub {{ font-family:'Newsreader', Georgia, serif; font-size:44px; color:#D9D1BF; margin:28px 0 0 0; max-width:1400px; }}
.cover-meta {{ font-size:24px; color:#A9B8AF; margin:96px 0 0 0; max-width:1500px; }}
.body {{ font-size:28px; line-height:1.4; color:{SOFT}; margin:0 0 20px 0; }}
.small {{ font-size:24px; line-height:1.4; color:{SOFT}; margin:0; }}
.ondark2 {{ color:#C9D6CE; }}
.num {{ font-family:'Newsreader', Georgia, serif; font-size:120px; line-height:1; font-weight:600; margin:0 0 16px 0; color:{INK}; }}
.num.ondark {{ color:{ONDARK}; font-size:88px; }}
.num.accent {{ color:{NINO}; }}
.num-m {{ font-family:'Newsreader', Georgia, serif; font-size:72px; line-height:1; font-weight:600; margin:0 0 14px 0; color:{INK}; }}
.trio {{ display:grid; grid-template-columns:1fr 1fr 1fr; gap:56px; margin-top:40px; }}
.stat {{ border-top:3px solid {INK}; padding-top:28px; }}
.row3 {{ display:grid; grid-template-columns:1fr 1fr 1fr; gap:56px; }}
.two {{ display:grid; grid-template-columns:1fr 1fr; gap:72px; align-items:start; }}
.quad {{ display:grid; grid-template-columns:1fr 1fr 1fr 1fr; gap:32px; margin-top:24px; }}
.card {{ background:#FFFDF8; border:2px solid {RULE}; border-radius:12px; padding:32px 28px; box-sizing:border-box; }}
.card-d {{ background:#1C3429; border-radius:12px; padding:32px 28px; box-sizing:border-box; }}
.dark-cards {{ margin-top:56px; }}
.tbl {{ border-collapse:collapse; width:100%; font-size:24px; }}
.tbl th {{ text-align:left; font-weight:600; color:{MUTED}; border-bottom:2px solid {INK}; padding:10px 12px; }}
.tbl td {{ border-bottom:1px solid {RULE}; padding:12px 12px; color:{INK}; }}
.tbl .r {{ text-align:right; }}
.tbl.compact td {{ padding:10px 12px; }}
.side h3 {{ margin-top:0; }}
.list {{ margin:0; padding-left:32px; }}
.list li {{ font-size:28px; line-height:1.4; color:{SOFT}; margin-bottom:22px; }}
.lbl, .axis, .axis-l, .callout, .tiny {{ position:absolute; margin:0; white-space:nowrap; }}
.axis {{ font-size:24px; color:{MUTED}; }}
.axis-l {{ font-size:24px; color:{INK}; }}
.tiny {{ font-size:24px; color:{INK}; font-weight:600; }}
.callout {{ font-size:26px; color:{INK}; font-weight:600; }}
.note h3 {{ margin-top:0; }}
.legend {{ font-size:24px; color:{SOFT}; margin:0 0 20px 0; }}
.sw {{ display:inline-block; width:22px; height:22px; border-radius:4px; vertical-align:-3px; margin-right:8px; }}
.brow {{ display:grid; grid-template-columns:330px 1fr; align-items:center; margin-bottom:18px; }}
.bname {{ font-size:24px; color:{SOFT}; margin:0; }}
.brow.hl .bname {{ color:{INK}; font-weight:600; }}
.bars {{ display:grid; grid-template-columns:auto 1fr; row-gap:6px; column-gap:12px; align-items:center; }}
.bar {{ height:26px; border-radius:0 5px 5px 0; }}
.bval {{ font-size:24px; color:{INK}; margin:0; }}
.vbars {{ display:flex; align-items:flex-end; gap:14px; height:520px; margin:12px 0 20px 0; }}
.vcol {{ display:flex; flex-direction:column; align-items:center; justify-content:flex-end; width:64px; }}
.vbar {{ width:64px; border-radius:5px 5px 0 0; }}
.vval {{ font-size:24px; color:{INK}; margin:0 0 8px 0; }}
.vlab {{ font-size:24px; color:{MUTED}; margin:10px 0 0 0; }}
a {{ color:{GREEN}; }}
code {{ font-family:'Courier New', monospace; font-size:24px; }}
"""
(OUT / "deck.css").write_text(css.strip() + "\n")
print("deck files:", sorted(p.name for p in SL.iterdir()))
