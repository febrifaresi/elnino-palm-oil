"""All static figures (PNG) for the notebooks, README and deck. Run after the models."""
import json

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import GOLD, REPORTS, SILVER

matplotlib.use("Agg")
RES = GOLD / "results"
FIG = REPORTS / "figures"

# Palette (validated with the dataviz validator on the #FAF6EE surface)
SURFACE, INK, MUTED, GRID = "#FAF6EE", "#1E2A24", "#6B675F", "#E4DDCF"
GREEN, VIOLET, OCHRE = "#0E7A55", "#7048A8", "#B06F00"      # PM, Sarawak, Sabah
NINO, NINA, NEUTRAL = "#C2452D", "#1C6FB5", "#B8B2A7"
GREY, DARKGREY = "#A39E93", "#5E5A52"
REGION = {"PM": GREEN, "SBH": OCHRE, "SWK": VIOLET}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "font.size": 10.5, "axes.titlesize": 12.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 24,
    "legend.frameon": False, "lines.linewidth": 2, "figure.dpi": 150,
})


def _save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print("figure ", name)


def _spread(values, min_gap):
    """Nudge label y-positions apart (keeps order) so direct labels never collide."""
    order = np.argsort(values)
    out = np.array(values, dtype=float)
    for a, b in zip(order[:-1], order[1:]):
        if out[b] - out[a] < min_gap:
            out[b] = out[a] + min_gap
    return out


def _sub(ax, text):
    ax.text(0, 1.015, text, transform=ax.transAxes, color=MUTED, fontsize=9.5, va="bottom")


def fig_oni_and_output():
    oni = pd.read_parquet(SILVER / "oni_month.parquet").set_index("date").oni["1999":]
    p = pd.read_parquet(GOLD / "panel_month.parquet")
    my = p[p.unit == "MY"].set_index("date").cpo_t.dropna()
    roll = my.rolling(12).sum()
    yoy = (roll / roll.shift(12) - 1) * 100
    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True,
                               gridspec_kw={"height_ratios": [1, 1.3], "hspace": 0.35})
    colors = np.where(oni >= 0.5, NINO, np.where(oni <= -0.5, NINA, NEUTRAL))
    a.bar(oni.index, oni.values, width=28, color=colors)
    a.axhline(0, color=MUTED, lw=0.8)
    a.set_title("El Niño (red) and La Niña (blue), Oceanic Niño Index")
    a.set_ylabel("ONI (°C)")
    a.annotate(f"Oct 2026: +{oni.iloc[-1]:.2f}", (oni.index[-1], oni.iloc[-1]), xytext=(-110, -2),
               textcoords="offset points", color=INK, fontsize=9.5, va="center")
    b.plot(yoy.index, yoy.values, color=GREEN)
    b.axhline(0, color=MUTED, lw=0.8)
    b.set_title("Malaysian crude palm oil output, 12-month total vs a year earlier")
    b.set_ylabel("% change")
    for peak in ["2009-12-01", "2015-12-01", "2023-12-01"]:
        t = pd.Timestamp(peak)
        for ax in (a, b):
            ax.axvspan(t + pd.DateOffset(months=6), t + pd.DateOffset(months=14), color=NINO, alpha=0.07, lw=0)
    b.text(pd.Timestamp("2016-10-01"), yoy.max() * 0.98, "shaded: 6–14 months\nafter strong peaks",
           color=NINO, fontsize=9, ha="center", va="top")
    _save(fig, "fig01_oni_and_output.png")


def fig_lag_profile():
    d = pd.read_csv(RES / "oni_lag_profile.csv")
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.axvspan(6, 14, color=NINO, alpha=0.08, lw=0)
    ax.fill_between(d.lag, d.lo, d.hi, color=GREEN, alpha=0.15, lw=0)
    ax.plot(d.lag, d.est, color=GREEN, marker="o", ms=4)
    ax.axhline(0, color=MUTED, lw=0.8)
    pk = d.loc[d.est.idxmin()]
    ax.annotate(f"lag {int(pk.lag)}: {pk.est:+.1f}%", (pk.lag, pk.est), xytext=(0, -26),
                textcoords="offset points", fontsize=9.5, ha="center")
    ax.text(10, ax.get_ylim()[1] * 0.85, "window used\nin the model", color=NINO, ha="center", fontsize=9)
    ax.set_xlabel("Months between the ONI reading and the output month")
    ax.set_ylabel("% output per +1 °C ONI")
    ax.set_title("El Niño shows up in output 9–12 months later")
    _sub(ax, "Malaysia, 2000–2026. One regression per lag; trend, season and Ramadan/Eid controlled; band = 95% CI (HAC)")
    ax.set_xticks(range(0, 37, 3))
    _save(fig, "fig02_lag_profile.png")


def fig_event_study():
    p = pd.read_csv(RES / "event_path.csv")
    strong = ["2009/10", "2015/16", "2023/24"]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.axvspan(6, 14, color=NINO, alpha=0.08, lw=0)
    for ev, g in p[~p.event.isin(strong) & (p.event != "2026/27")].groupby("event"):
        ax.plot(g.k, g.dev_3m_pct, color=GREY, lw=0.9, alpha=0.55)
    s = p[p.event.isin(strong)].groupby("k").dev_3m_pct
    mean, lo, hi = s.mean(), s.min(), s.max()
    ax.fill_between(mean.index, lo, hi, color=NINO, alpha=0.12, lw=0)
    ax.plot(mean.index, mean, color=NINO, lw=2.6)
    w = mean.loc[6:14].mean()
    ax.annotate(f"strong events, average\n{w:+.1f}% over months 6–14", (10, mean.loc[10]),
                xytext=(40, -38), textcoords="offset points", fontsize=9.5,
                arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8})
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.axvline(0, color=MUTED, lw=0.8, ls=":")
    ax.set_xlabel("Months after the El Niño peak")
    ax.set_ylabel("Output vs normal (%)")
    ax.set_xlim(-12, 34)
    ax.set_title("After strong El Niño peaks, output drops below normal")
    _sub(ax, "Red = mean of 2009/10, 2015/16, 2023/24 (band = their range); grey = weak/moderate events. "
             "3-month centred mean")
    _save(fig, "fig03_event_study.png")


def fig_dose_response():
    s = pd.read_csv(RES / "event_summary.csv")
    s = s[s.complete]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.scatter(s.peak_oni, s.mean_dev_pct, s=70, color=GREEN, edgecolor=SURFACE, lw=2, zorder=3)
    for _, r in s.iterrows():
        ax.annotate(r.event, (r.peak_oni, r.mean_dev_pct), xytext=(7, -3), textcoords="offset points",
                    fontsize=9)
    b = np.polyfit(s.peak_oni, s.mean_dev_pct, 1)
    xs = np.linspace(0.6, 2.75, 20)
    ax.plot(xs, np.polyval(b, xs), color=GREY, lw=1.2, ls="--")
    ax.axvline(2.73, color=NINO, lw=1, ls=":")
    ax.text(2.70, ax.get_ylim()[0] * 0.55, "2026\nso far", color=NINO, ha="right", fontsize=9)
    r = np.corrcoef(s.peak_oni, s.mean_dev_pct)[0, 1]
    ax.set_xlabel("Peak ONI of the event (°C)")
    ax.set_ylabel("Output vs normal, 6–14 months later (%)")
    ax.set_title("Stronger events tend to bring bigger dips")
    _sub(ax, f"8 El Niño events 2002–2024, r = {r:.2f}")
    _save(fig, "fig04_dose_response.png")


def fig_by_state():
    u = pd.read_csv(RES / "by_unit.csv")
    order = ["MY", "PM", "SBH", "SWK"]
    states = u[~u.unit.isin(order)].sort_values("est", ascending=False)
    u = pd.concat([states, u.set_index("unit").loc[order[::-1]].reset_index()])
    fig, ax = plt.subplots(figsize=(8, 5.4))
    y = np.arange(len(u))
    for i, r in enumerate(u.itertuples()):
        c = REGION.get(r.unit, DARKGREY if r.unit == "MY" else GREY)
        if r.unit not in order:
            c = DARKGREY if r.p < 0.05 else GREY
        ax.plot([r.lo, r.hi], [i, i], color=c, lw=2, solid_capstyle="round")
        ax.scatter(r.est, i, color=c, s=46, zorder=3, edgecolor=SURFACE, lw=1.5)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{n}  ({m:.1f} Mt)" for n, m in zip(u.name, u.cpo_2021_25_mt / 5)])
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.axhline(len(states) - 0.5, color=GRID, lw=1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("% output per +1 °C ONI (mean ONI 6–14 months earlier), 95% CI")
    ax.set_title("Every state is hit; Sabah hardest, Sarawak least")
    _sub(ax, "In brackets: average annual CPO output 2021–2025. Light grey = not significant at 5%")
    _save(fig, "fig05_by_state.png")


def fig_channels():
    t = pd.read_csv(RES / "tmax_lag_profile.csv")
    r = pd.read_csv(RES / "rain_lag_profile.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    for ax, d, c, title, yl in [
        (a, t, NINO, "Hotter months → less output ~9 months later", "% output per +1 °C Tmax anomaly"),
        (b, r, NINA, "Wetter months → more output ~9 months later", "% output per +10% rain"),
    ]:
        ax.axvspan(6, 14, color=NINO, alpha=0.06, lw=0)
        ax.fill_between(d.lag, d.lo, d.hi, color=c, alpha=0.15, lw=0)
        ax.plot(d.lag, d.est, color=c, marker="o", ms=3.5)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_title(title, fontsize=11.5)
        ax.set_ylabel(yl)
        ax.set_xlabel("Lag (months, 3-month mean ending at the lag)")
        ax.set_xticks(range(0, 37, 6))
    _save(fig, "fig06_weather_channels.png")


def fig_oer():
    d = pd.read_csv(RES / "oer_lag_profile.csv")
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.fill_between(d.lag, d.lo, d.hi, color=VIOLET, alpha=0.15, lw=0)
    ax.plot(d.lag, d.est, color=VIOLET, marker="o", ms=3.5)
    ax.axhline(0, color=MUTED, lw=0.8)
    hi, lo = d.loc[d.est.idxmax()], d.loc[d.est.idxmin()]
    ax.annotate(f"dry months: richer fruit\n(+{hi.est:.2f} pp at lag {int(hi.lag)})", (hi.lag, hi.est),
                xytext=(14, -6), textcoords="offset points", fontsize=9)
    ax.annotate(f"a year on: lower extraction\n({lo.est:.2f} pp at lag {int(lo.lag)})", (lo.lag, lo.est),
                xytext=(14, -14), textcoords="offset points", fontsize=9)
    ax.set_xlabel("Months between the ONI reading and the output month")
    ax.set_ylabel("OER, pp per +1 °C ONI")
    ax.set_title("Oil extraction rate rises during El Niño, then falls a year later")
    ax.set_xticks(range(0, 37, 3))
    _save(fig, "fig07_oer.png")


LABEL = {"ridge_enso": "Ridge + El Niño & weather", "ridge_base": "Ridge, no weather",
         "seasonal_naive": "Same month last year", "naive_drift": "Last year + trend",
         "ets": "Holt-Winters (ETS)", "gbm_enso": "Gradient boosting + El Niño"}


def fig_forecast_skill():
    bt = pd.read_parquet(RES / "forecast_backtest.parquet")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (sub, title) in zip(axes, [(None, "All months, 2010–2026"),
                                       ("el_nino_aftermath", "6–18 months after strong El Niños")]):
        g = bt if sub is None else bt[bt[sub]]
        m = g.groupby(["model", "h"]).ape.mean().unstack(0)
        models = ["seasonal_naive", "ets", "gbm_enso", "ridge_base", "ridge_enso"]
        ys = _spread([m[k].iloc[-1] for k in models], 0.42)
        for model, ylab in zip(models, ys):
            c = GREEN if model == "ridge_enso" else (DARKGREY if model == "ridge_base" else GREY)
            lw = 2.4 if model in ("ridge_enso", "ridge_base") else 1.3
            ax.plot(m.index, m[model], color=c, lw=lw)
            ax.text(12.3, ylab, LABEL[model], fontsize=8.5, va="center", color=INK)
        ax.set_title(title, fontsize=11.5)
        ax.set_xlabel("Forecast horizon (months)")
        ax.set_xticks(range(1, 13))
        ax.set_xlim(1, 12)
    axes[0].set_ylabel("Mean absolute % error")
    fig.suptitle("Adding El Niño helps most 9–12 months ahead, exactly when the dip arrives",
                 x=0.06, y=1.08, ha="left", fontweight="bold", fontsize=12.5)
    fig.subplots_adjust(wspace=0.55)
    _save(fig, "fig08_forecast_skill.png")


def fig_backtest_path(h=9):
    bt = pd.read_parquet(RES / "forecast_backtest.parquet")
    g = bt[bt.h == h].copy()
    g["err_pct"] = (g.pred_t / g.actual_t - 1) * 100
    e = g.pivot_table(index="tau", columns="model", values="err_pct").rolling(3, center=True).mean()
    fig, ax = plt.subplots(figsize=(10, 4))
    for peak in ["2009-12-01", "2015-12-01", "2023-12-01"]:
        t = pd.Timestamp(peak)
        ax.axvspan(t + pd.DateOffset(months=6), t + pd.DateOffset(months=18), color=NINO, alpha=0.08, lw=0)
    ax.plot(e.index, e.ridge_base, color=GREY, lw=1.6)
    ax.plot(e.index, e.ridge_enso, color=GREEN, lw=2)
    ax.axhline(0, color=MUTED, lw=0.8)
    ys = _spread([e.ridge_base.dropna().iloc[-1], e.ridge_enso.dropna().iloc[-1]], 2.2)
    for lab, y in zip(["no weather", "+ El Niño"], ys):
        ax.text(e.index[-1] + pd.DateOffset(months=3), y, lab, fontsize=9, va="center")
    t = pd.Timestamp("2016-09-01")
    ax.annotate("without El Niño info the\nmodel expected a normal year", (t, e.ridge_base.loc[t]),
                xytext=(30, 10), textcoords="offset points", fontsize=9,
                arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8})
    ax.set_ylabel("Forecast error (%)")
    ax.set_title(f"Forecasts made {h} months ahead: error over time")
    _sub(ax, "Back-test, re-trained monthly on data available at the time; 3-month centred mean; "
             "shaded = 6–18 months after strong peaks. Above 0 = forecast too high")
    _save(fig, "fig09_backtest_h9.png")


def fig_projection():
    nat = pd.read_parquet(SILVER / "national_month.parquet").set_index("date").cpo_prod_t
    f = pd.read_csv(RES / "projection_forecast_12m.csv", parse_dates=["tau"]).set_index("tau")
    s = pd.read_csv(RES / "projection_scenario.csv", parse_dates=["tau"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1, 1.35],
                                                                       "wspace": 0.28})
    # Left: annual totals
    years = list(range(2020, 2026))
    vals = [nat[str(y)].sum() / 1e6 for y in years]
    est26 = (nat["2026"].sum() + f.loc["2026-12-01", "ridge_enso"]) / 1e6
    a.bar(years, vals, color=GREY, width=0.68)
    a.bar([2026], [est26], color=DARKGREY, width=0.68)
    for y in (2027, 2028):
        g = s[s.tau.dt.year == y]
        cen = g.groupby("path").central_t.sum().mean() / 1e6
        lo = g.groupby("path").beta_lo_t.sum().min() / 1e6
        hi = g.groupby("path").beta_hi_t.sum().max() / 1e6
        neu = g[g.path == "analog_2015"].neutral_t.sum() / 1e6
        a.bar([y], [cen], color=NINO, width=0.68)
        a.plot([y, y], [lo, hi], color=INK, lw=1.4)
        a.plot([y - 0.34, y + 0.34], [neu, neu], color=INK, lw=1.2, ls="--")
        a.text(y, lo - 0.45 if y == 2027 else hi + 0.15, f"{cen:.1f}", ha="center",
               fontsize=9.5, fontweight="bold", color=SURFACE if y == 2027 else INK)
    for y, v in zip(years + [2026], vals + [est26]):
        a.text(y, v + 0.15, f"{v:.1f}", ha="center", fontsize=9, color=MUTED)
    a.set_ylim(15, 21.8)
    a.set_xticks(years + [2026, 2027, 2028])
    a.set_xticklabels([str(y)[2:] for y in years] + ["26*", "27", "28"])
    a.set_ylabel("Mt CPO per year")
    a.set_title("Annual output", fontsize=11.5)
    a.grid(axis="x", visible=False)
    a.text(2019.6, 21.45, "red = scenario (line = range); dashed = no El Niño", ha="left", fontsize=8.5,
           color=MUTED)
    # Right: monthly gap vs a no-El Niño year
    gap = s.assign(c=s.central_t / s.neutral_t - 1, lo=s.beta_lo_t / s.neutral_t - 1,
                   hi=s.beta_hi_t / s.neutral_t - 1)
    gc = gap.groupby("tau").c.mean() * 100
    glo = gap.groupby("tau").lo.min() * 100
    ghi = gap.groupby("tau").hi.max() * 100
    fgap = (f.ridge_enso / f.ridge_base - 1) * 100
    b.fill_between(glo.index, glo, ghi, color=NINO, alpha=0.13, lw=0)
    b.plot(gc.index, gc, color=NINO, lw=2.2)
    b.plot(fgap.index, fgap, color=GREEN, lw=2, marker="o", ms=3.5)
    b.axhline(0, color=MUTED, lw=0.8)
    t = gc.idxmin()
    b.annotate(f"{t:%b %Y}: {gc[t]:.0f}%", (t, gc[t]), xytext=(18, -6), textcoords="offset points",
               fontsize=9.5)
    b.text(fgap.index[0], fgap.max() + 1.2, "12-month model: with vs without El Niño info", color=GREEN,
           fontsize=9)
    b.text(gc.index[-1], gc.iloc[-1] - 2.2, "scenario", color=NINO, fontsize=9, ha="right")
    import matplotlib.dates as mdates
    b.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    b.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    b.set_ylabel("% vs a no-El Niño year")
    b.set_title("Monthly impact", fontsize=11.5)
    fig.suptitle("The 2026 El Niño points to roughly 7% less palm oil in 2027", x=0.06, y=1.12,
                 ha="left", fontweight="bold", fontsize=12.5)
    fig.text(0.06, 1.045, "*2026 = Jan–Nov actual + Dec forecast. Scenario range = ONI analogs (1997/98, 2015/16) "
             "× 95% CI of the effect; linear extrapolation beyond the strongest past event", color=MUTED,
             fontsize=9)
    _save(fig, "fig10_projection.png")


def fig_price_context():
    price = pd.read_parquet(SILVER / "price_month.parquet").set_index("date").price_usd_t
    fig, ax = plt.subplots(figsize=(8.5, 4))
    cols = {"1997-12-01": GREY, "2009-12-01": DARKGREY, "2015-12-01": NINO, "2023-12-01": OCHRE}
    for peak, c in cols.items():
        p0 = pd.Timestamp(peak)
        ks = range(-12, 25)
        vals = [price.get(p0 + pd.DateOffset(months=k)) for k in ks]
        idx = np.array([v for v in vals], dtype=float) / price[p0] * 100
        ax.plot(list(ks), idx, color=c, lw=1.8 if c != GREY else 1.3)
        last = [(k, v) for k, v in zip(ks, idx) if not np.isnan(v)][-1]
        ax.text(last[0] + 0.5, last[1], f"{p0:%Y}/{(p0 + pd.DateOffset(years=1)):%y}", fontsize=9, va="center")
    ax.axhline(100, color=MUTED, lw=0.8)
    ax.axvline(0, color=MUTED, lw=0.8, ls=":")
    ax.set_xlabel("Months after the El Niño peak")
    ax.set_ylabel("Price index (peak month = 100)")
    ax.set_title("Palm oil prices rose after every strong El Niño")
    _sub(ax, "Global palm oil price (IMF via FRED). Descriptive: other drivers (crude oil, biodiesel policy) also moved")
    _save(fig, "fig11_price_context.png")


def build():
    for f in [fig_oni_and_output, fig_lag_profile, fig_event_study, fig_dose_response, fig_by_state,
              fig_channels, fig_oer, fig_forecast_skill, fig_backtest_path, fig_projection,
              fig_price_context]:
        f()


if __name__ == "__main__":
    build()
