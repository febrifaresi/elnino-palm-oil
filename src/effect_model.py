"""Questions 1-3: does El Niño cut Malaysian palm oil output, when, how, and where?

Model (one per unit, monthly):
    log(CPO per day)_t = month effects + Ramadan/Eid shares + smooth trend s(t)
                         + beta * X_t + e_t
s(t) is a natural cubic spline (7 df over 2000-2026, about one knot every four years)
that absorbs slow changes in planted area, tree age and labour; beta is identified
from deviations around that trend. Standard errors are Newey-West (HAC, 12 lags).

Outputs go to data/gold/results/ (CSV) and reports/effect_results.json.
"""
import json
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from config import GOLD, REPORTS, SILVER

warnings.filterwarnings("ignore")
RES = GOLD / "results"
BASE = "np.log(cpo_t_per_day) ~ C(month) + ramadan_share + eid_share + cr(t, df={df})"
UNITS = ["MY", "PM", "SBH", "SWK", "JHR", "PHG", "PRK", "KDH", "KTN", "NSN", "SGR", "TRG", "OTH"]
WINDOW = (6, 14)  # main exposure window: mean ONI 6-14 months before the output month


def unit_frame(panel: pd.DataFrame, unit: str) -> pd.DataFrame:
    d = panel[panel.unit == unit].set_index("date").sort_index().copy()
    lo, hi = WINDOW
    d["oni_w"] = d.oni.shift(lo).rolling(hi - lo + 1).mean()
    d["oni_lead_w"] = d.oni.shift(-hi).rolling(hi - lo + 1).mean()  # placebo: future ONI
    d["oni_w15_26"] = d.oni.shift(15).rolling(12).mean()
    d["oni_w27_38"] = d.oni.shift(27).rolling(12).mean()
    d["tmax_anom_w"] = d.tmax_anom_c.shift(lo).rolling(hi - lo + 1).mean()
    d["precip_anom_w"] = d.precip_anom_pct.shift(lo).rolling(hi - lo + 1).mean()
    d["covid_labour"] = ((d.index >= "2020-04-01") & (d.index <= "2022-12-01")).astype(int)
    d = d[d.cpo_t.notna()].copy()
    d["t"] = np.arange(len(d))
    return d


def hac(formula: str, d: pd.DataFrame):
    return smf.ols(formula, d).fit(cov_type="HAC", cov_kwds={"maxlags": 12})


def coef(m, term: str, scale: float = 100.0) -> dict:
    lo, hi = m.conf_int().loc[term]
    return {"est": m.params[term] * scale, "lo": lo * scale, "hi": hi * scale,
            "t": m.tvalues[term], "p": m.pvalues[term], "n": int(m.nobs)}


# --------------------------------------------------------------------------- pieces
def lag_profile(d: pd.DataFrame, var: str, lags, df=7, outcome=None, scale=100.0, roll=1):
    """Re-estimate with one lag at a time; returns effect per unit of `var`."""
    rows = []
    f0 = BASE.format(df=df) if outcome is None else BASE.format(df=df).replace(
        "np.log(cpo_t_per_day)", outcome)
    for k in lags:
        x = d[var].shift(k).rolling(roll).mean() if roll > 1 else d[var].shift(k)
        dd = d.assign(x=x).dropna(subset=["x"])
        rows.append({"lag": k, **coef(hac(f0 + " + x", dd), "x", scale)})
    return pd.DataFrame(rows)


def main_and_robustness(d: pd.DataFrame) -> pd.DataFrame:
    specs = {
        "main (spline 7 df)": (BASE.format(df=7) + " + oni_w", "oni_w", None),
        "smoother trend (5 df)": (BASE.format(df=5) + " + oni_w", "oni_w", None),
        "smoother trend (4 df)": (BASE.format(df=4) + " + oni_w", "oni_w", None),
        "flexible trend (9 df)": (BASE.format(df=9) + " + oni_w", "oni_w", None),
        "flexible trend (12 df)": (BASE.format(df=12) + " + oni_w", "oni_w", None),
        "+ COVID labour shortage dummy": (BASE.format(df=7) + " + oni_w + covid_labour", "oni_w", None),
        "+ later ONI windows (15-26, 27-38)": (BASE.format(df=7) + " + oni_w + oni_w15_26 + oni_w27_38",
                                               "oni_w", None),
        "drop 2015-2017": (BASE.format(df=7) + " + oni_w", "oni_w",
                           lambda x: x[(x.index < "2015-01-01") | (x.index > "2017-12-01")]),
        "since 2008 only": (BASE.format(df=7) + " + oni_w", "oni_w", lambda x: x[x.index >= "2008-01-01"]),
        "placebo: future ONI (6-14 ahead)": (BASE.format(df=7) + " + oni_lead_w", "oni_lead_w", None),
        "placebo with real ONI in model": (BASE.format(df=7) + " + oni_w + oni_lead_w", "oni_lead_w", None),
    }
    rows = []
    for name, (f, term, sub) in specs.items():
        dd = d.dropna(subset=[c for c in ["oni_w", "oni_lead_w", "oni_w27_38"] if c in f])
        if sub is not None:
            dd = sub(dd)
            dd = dd.assign(t=np.arange(len(dd)))
        rows.append({"spec": name, "term": term, **coef(hac(f, dd), term)})
    return pd.DataFrame(rows)


def by_unit(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for u in UNITS:
        d = unit_frame(panel, u).dropna(subset=["oni_w"])
        m = hac(BASE.format(df=7) + " + oni_w", d)
        share = panel[(panel.unit == u) & (panel.year.between(2021, 2025))].cpo_t.sum()
        dry = panel[(panel.unit == u) & panel.year.between(1998, 2025)].precip_mm.lt(100).mean()
        rows.append({"unit": u, "name": d.state_name.iloc[0], **coef(m, "oni_w"),
                     "cpo_2021_25_mt": share / 1e6, "dry_month_share": dry * 100})
    return pd.DataFrame(rows)


def channels(d: pd.DataFrame) -> pd.DataFrame:
    """Which local weather, 6-14 months earlier, carries the El Niño signal?"""
    dd = d.dropna(subset=["oni_w", "tmax_anom_w", "precip_anom_w"])
    specs = {"ONI only": ["oni_w"], "Tmax anomaly only": ["tmax_anom_w"],
             "Rain anomaly only": ["precip_anom_w"],
             "Tmax + rain": ["tmax_anom_w", "precip_anom_w"],
             "ONI + Tmax + rain": ["oni_w", "tmax_anom_w", "precip_anom_w"]}
    rows = []
    for name, terms in specs.items():
        m = hac(BASE.format(df=7) + " + " + " + ".join(terms), dd)
        for t in terms:
            sc = 1000.0 if t == "precip_anom_w" else 100.0  # rain: % output per +10 pp rain
            rows.append({"spec": name, "term": t, "adj_r2": m.rsquared_adj, **coef(m, t, sc)})
    return pd.DataFrame(rows)


def event_study(panel: pd.DataFrame, unit="MY") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deviation of output from its seasonal + trend norm (no ENSO term) around each
    El Niño peak. The trend is fitted on all months, so it absorbs a little of each
    dip: the deviations are conservative."""
    d = unit_frame(panel, unit)
    m = smf.ols(BASE.format(df=7), d).fit()
    d["dev"] = m.resid
    d["norm_t"] = np.exp(m.fittedvalues) * d.days_in_month
    d["dev_3m"] = d.dev.rolling(3, center=True).mean()
    oni = pd.read_parquet(SILVER / "oni_month.parquet").dropna(subset=["el_nino_event"])
    ev = (oni.groupby("el_nino_event")
          .apply(lambda g: pd.Series({"onset": g.date.min(), "peak": g.loc[g.oni.idxmax(), "date"],
                                      "peak_oni": g.oni.max(), "strength": g.el_nino_strength.iloc[0]}))
          .reset_index(drop=True))
    rows = []
    for _, e in ev.iterrows():
        for k in range(-12, 37):
            dt = e.peak + pd.DateOffset(months=k)
            if dt in d.index:
                rows.append({"event": f"{e.peak:%Y}/{(e.peak + pd.DateOffset(years=1)):%y}",
                             "peak": e.peak, "peak_oni": e.peak_oni, "strength": e.strength, "k": k,
                             "dev_pct": d.loc[dt, "dev"] * 100, "dev_3m_pct": d.loc[dt, "dev_3m"] * 100,
                             "gap_t": d.loc[dt, "cpo_t"] - d.loc[dt, "norm_t"]})
    path = pd.DataFrame(rows)
    win = path[path.k.between(*WINDOW)]
    summ = (win.groupby(["event", "peak", "peak_oni", "strength"])
            .agg(months=("k", "size"), mean_dev_pct=("dev_pct", "mean"), gap_kt=("gap_t", "sum"))
            .reset_index())
    summ["gap_kt"] /= 1e3
    summ["complete"] = summ.months == (WINDOW[1] - WINDOW[0] + 1)
    return path, summ


def run() -> dict:
    panel = pd.read_parquet(GOLD / "panel_month.parquet")
    RES.mkdir(parents=True, exist_ok=True)
    d = unit_frame(panel, "MY")

    oni_lags = lag_profile(d, "oni", range(0, 37))
    tmax_lags = lag_profile(d, "tmax_anom_c", range(0, 37), roll=3)
    rain_lags = lag_profile(d, "precip_anom_pct", range(0, 37), roll=3, scale=1000.0)
    oer_lags = lag_profile(d, "oni", range(0, 37), outcome="oer_pct", scale=1.0)
    rob = main_and_robustness(d)
    units = by_unit(panel)
    ch = channels(d)
    path, summ = event_study(panel)

    for name, df in {"oni_lag_profile": oni_lags, "tmax_lag_profile": tmax_lags,
                     "rain_lag_profile": rain_lags, "oer_lag_profile": oer_lags,
                     "robustness": rob, "by_unit": units, "channels": ch,
                     "event_path": path, "event_summary": summ}.items():
        df.to_csv(RES / f"{name}.csv", index=False)

    main = rob.set_index("spec").loc["main (spline 7 df)"]
    pk = oni_lags.loc[oni_lags.est.idxmin()]
    comp = summ[summ.complete]
    out = {
        "window_months": list(WINDOW),
        "main_effect_pct_per_oni": {k: float(main[k]) for k in ["est", "lo", "hi", "t", "p", "n"]},
        "peak_single_lag": {"lag": int(pk.lag), "est": float(pk.est), "t": float(pk.t)},
        "oer_peak_negative": oer_lags.loc[oer_lags.est.idxmin(), ["lag", "est", "t"]].astype(float).to_dict(),
        "oer_peak_positive": oer_lags.loc[oer_lags.est.idxmax(), ["lag", "est", "t"]].astype(float).to_dict(),
        "tmax_peak": tmax_lags.loc[tmax_lags.est.idxmin(), ["lag", "est", "t"]].astype(float).to_dict(),
        "rain_peak": rain_lags.loc[rain_lags.est.idxmax(), ["lag", "est", "t"]].astype(float).to_dict(),
        "units_negative": int((units.est < 0).sum()), "units_total": int(len(units)),
        "units_significant_5pct": int(((units.est < 0) & (units.p < 0.05)).sum()),
        "event_dose_response_corr": float(np.corrcoef(comp.peak_oni, comp.mean_dev_pct)[0, 1]),
        "event_summary": comp.assign(peak=comp.peak.dt.strftime("%Y-%m")).to_dict(orient="records"),
    }
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "effect_results.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"effect  main {main.est:+.2f}% per +1 ONI (95% CI {main.lo:+.2f} to {main.hi:+.2f}), "
          f"peak lag {int(pk.lag)}; {out['units_negative']}/{out['units_total']} units negative")
    return out


if __name__ == "__main__":
    run()
