"""Question 5: what does the 2026 El Niño imply for 2027-2028 output?

Two complementary views:

A. Forecast (Dec 2026 - Nov 2027): the ridge_enso model from forecast.py, trained on
   all data up to Nov 2026, with 80% intervals from its own back-test errors at each
   horizon. ridge_base (no ENSO information) is shown for contrast.

B. Scenario (to Dec 2028): a neutral-ENSO baseline times the El Niño effect from
   effect_model.py (beta per +1 ONI, mean ONI 6-14 months earlier). ONI after Oct 2026
   is unknown, so two analog paths are used: the declines after the 1997/98 and 2015/16
   peaks, scaled so that their Sep-Nov value equals 2026's (+2.73). Uncertainty band =
   both analogs x the 95% CI of beta.
   Baseline = mean output per day by calendar month over Dec 2023 - Nov 2026, with the
   El Niño effect of that period removed and Ramadan/Eid shares re-applied for each
   target month. It assumes no change in planted area or yield trend.

The 2026 event is stronger than any in the estimation sample, so B is an extrapolation
of a linear relationship.
"""
import json
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import effect_model as em
import forecast as fc
from config import GOLD, REPORTS, SILVER

warnings.filterwarnings("ignore")
RES = GOLD / "results"
LAST_ONI = pd.Timestamp("2026-10-01")
HORIZON_END = pd.Timestamp("2028-12-01")


# --------------------------------------------------------------------------- A. forecast
def forecast_next_12() -> pd.DataFrame:
    d = fc.national()
    X = fc.design(d)
    T = d.cpo_t.last_valid_index()
    bt = pd.read_parquet(RES / "forecast_backtest.parquet")
    rows = []
    for h in fc.H:
        train = X[(X.h == h) & X.y.notna()]
        row = X[(X["T"] == T) & (X.h == h)]
        e = bt[(bt.model == "ridge_enso") & (bt.h == h)]
        log_err = np.log(e.actual_t / e.pred_t)          # actual relative to forecast
        q10, q90 = np.quantile(log_err, [0.10, 0.90])
        out = {"tau": row.tau.iloc[0], "h": h}
        for name, feats in [("ridge_enso", fc.ENSO_F), ("ridge_base", fc.BASE_F)]:
            m = fc.ridge().fit(train[feats], train.y)
            out[name] = float(np.exp(m.predict(row[feats])[0]) * row.days.iloc[0])
        out["enso_lo80"] = out["ridge_enso"] * np.exp(q10)
        out["enso_hi80"] = out["ridge_enso"] * np.exp(q90)
        rows.append(out)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- B. scenario
def oni_paths() -> pd.DataFrame:
    oni = pd.read_parquet(SILVER / "oni_month.parquet").set_index("date").oni
    obs = oni[:LAST_ONI]
    future = pd.date_range(LAST_ONI + pd.DateOffset(months=1), HORIZON_END, freq="MS")
    paths = {"observed": obs}
    for name, anchor in [("analog_1997", "1997-10-01"), ("analog_2015", "2015-10-01")]:
        a = pd.Timestamp(anchor)
        scale = obs.iloc[-1] / oni[a]
        vals = [oni[a + pd.DateOffset(months=k)] * scale for k in range(1, len(future) + 1)]
        # Scaling is meant for the warm peak only; once the analog turns negative
        # (La Niña) keep its observed value instead of amplifying it.
        raw = [oni[a + pd.DateOffset(months=k)] for k in range(1, len(future) + 1)]
        vals = [v if r > 0 else r for v, r in zip(vals, raw)]
        paths[name] = pd.concat([obs, pd.Series(vals, index=future)])
    return pd.DataFrame(paths)


def scenario(beta: dict) -> pd.DataFrame:
    panel = pd.read_parquet(GOLD / "panel_month.parquet")
    d = em.unit_frame(panel, "MY")
    m = smf.ols(em.BASE.format(df=7) + " + oni_w", d.dropna(subset=["oni_w"])).fit()
    b, b_lo, b_hi = beta["est"] / 100, beta["lo"] / 100, beta["hi"] / 100

    # Neutral baseline per calendar month (log output per day)
    recent = d[(d.index >= "2023-12-01") & (d.index <= "2026-11-01")].copy()
    recent["neutral"] = (np.log(recent.cpo_t_per_day) - m.params["oni_w"] * recent.oni_w
                         - m.params["ramadan_share"] * recent.ramadan_share
                         - m.params["eid_share"] * recent.eid_share)
    base_m = recent.groupby("month").neutral.mean()

    from gold import holiday_calendar
    cal = holiday_calendar().set_index("date")
    paths = oni_paths()
    months = pd.date_range("2026-12-01", HORIZON_END, freq="MS")
    rows = []
    for name in ["analog_1997", "analog_2015"]:
        o = paths[name]
        w = o.shift(em.WINDOW[0]).rolling(em.WINDOW[1] - em.WINDOW[0] + 1).mean()
        for tau in months:
            neutral = (base_m[tau.month] + m.params["ramadan_share"] * cal.loc[tau, "ramadan_share"]
                       + m.params["eid_share"] * cal.loc[tau, "eid_share"])
            days = tau.days_in_month
            rows.append({"tau": tau, "path": name, "oni_window": w[tau],
                         "neutral_t": np.exp(neutral) * days,
                         "central_t": np.exp(neutral + b * w[tau]) * days,
                         "beta_lo_t": np.exp(neutral + b_lo * w[tau]) * days,   # larger cut
                         "beta_hi_t": np.exp(neutral + b_hi * w[tau]) * days})
    return pd.DataFrame(rows)


def price_context() -> pd.DataFrame:
    """Descriptive only: price and stocks around past strong El Niño peaks."""
    price = pd.read_parquet(SILVER / "price_month.parquet").set_index("date").price_usd_t
    nat = pd.read_parquet(SILVER / "national_month.parquet").set_index("date")
    rows = []
    for peak in ["1997-12-01", "2009-12-01", "2015-12-01", "2023-12-01"]:
        p0 = pd.Timestamp(peak)
        r = {"peak": peak, "price_at_peak": price.get(p0)}
        for k in (6, 12):
            t = p0 + pd.DateOffset(months=k)
            r[f"price_chg_{k}m_pct"] = (price.get(t) / price.get(p0) - 1) * 100 if t in price.index else np.nan
        s0, s12 = nat.po_stock_t.get(p0), nat.po_stock_t.get(p0 + pd.DateOffset(months=12))
        r["stock_chg_12m_pct"] = (s12 / s0 - 1) * 100 if s0 and s12 else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def run() -> dict:
    eff = json.loads((REPORTS / "effect_results.json").read_text())
    beta = eff["main_effect_pct_per_oni"]
    f12 = forecast_next_12()
    sc = scenario(beta)
    paths = oni_paths()
    px = price_context()
    for name, df in {"projection_forecast_12m": f12, "projection_scenario": sc,
                     "oni_paths": paths.reset_index().rename(columns={"index": "date"}),
                     "price_context": px}.items():
        df.to_csv(RES / f"{name}.csv", index=False)

    nat = pd.read_parquet(SILVER / "national_month.parquet").set_index("date").cpo_prod_t
    actual_2025 = nat["2025"].sum()
    actual_2026_11m = nat["2026-01":"2026-11"].sum()
    dec26 = f12.loc[f12.tau == "2026-12-01", "ridge_enso"].iloc[0]

    def year_total(year, col, path=None):
        s = sc[sc.tau.dt.year == year]
        if path:
            s = s[s.path == path]
        return s.groupby("path")[col].sum() if path is None else s[col].sum()

    ann = {}
    for y in (2027, 2028):
        cen = sc[sc.tau.dt.year == y].groupby("path").central_t.sum()
        lo = sc[sc.tau.dt.year == y].groupby("path").beta_lo_t.sum()
        hi = sc[sc.tau.dt.year == y].groupby("path").beta_hi_t.sum()
        neu = sc[(sc.tau.dt.year == y) & (sc.path == "analog_2015")].neutral_t.sum()
        ann[y] = {"neutral_mt": neu / 1e6, "central_mt": cen.mean() / 1e6,
                  "low_mt": lo.min() / 1e6, "high_mt": hi.max() / 1e6,
                  "central_vs_neutral_pct": (cen.mean() / neu - 1) * 100,
                  "central_vs_2025_pct": (cen.mean() / actual_2025 - 1) * 100}
    worst = sc.groupby("tau").central_t.mean() / sc.groupby("tau").neutral_t.mean() - 1
    f12_2027 = f12[f12.tau.dt.year == 2027]
    sc_2027_jan_nov = sc[(sc.tau >= "2027-01-01") & (sc.tau <= "2027-11-01")].groupby("path").central_t.sum().mean()
    out = {
        "actual_2025_mt": actual_2025 / 1e6,
        "estimate_2026_mt": (actual_2026_11m + dec26) / 1e6,
        "forecast_12m": {"from": str(f12.tau.min().date()), "to": str(f12.tau.max().date()),
                         "enso_total_mt": f12.ridge_enso.sum() / 1e6,
                         "base_total_mt": f12.ridge_base.sum() / 1e6,
                         "enso_vs_base_pct": (f12.ridge_enso.sum() / f12.ridge_base.sum() - 1) * 100,
                         "lo80_total_mt": f12.enso_lo80.sum() / 1e6, "hi80_total_mt": f12.enso_hi80.sum() / 1e6,
                         "jan_nov_2027_enso_mt": f12_2027.ridge_enso.sum() / 1e6,
                         "jan_nov_2027_scenario_mt": sc_2027_jan_nov / 1e6},
        "scenario_annual": ann,
        "deepest_month": {"tau": str(worst.idxmin().date()), "pct_vs_neutral": float(worst.min() * 100)},
        "peak_oni_window": float(sc.oni_window.max()),
        "max_oni_in_sample": float(pd.read_parquet(SILVER / "oni_month.parquet")
                                   .query("date < '2026-01-01'").oni.max()),
        "price_context": px.round(1).to_dict(orient="records"),
    }
    (REPORTS / "projection_results.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps({k: out[k] for k in ["actual_2025_mt", "estimate_2026_mt", "forecast_12m",
                                          "scenario_annual", "deepest_month"]}, indent=1, default=float))
    return out


if __name__ == "__main__":
    run()
