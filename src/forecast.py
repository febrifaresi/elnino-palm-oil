"""Question 4: does El Niño / weather information improve production forecasts?

Target: Malaysia's monthly CPO output, h = 1..12 months ahead of the forecast origin T.
Information set at T (what an analyst has around the 10th of month T+1):
  production up to T; ERA5 weather up to T; ONI centred up to T-1 (published with a lag);
  the calendar (month, Ramadan/Eid) of the target month.

Models
  seasonal_naive     output in the same month last year
  naive_drift        same month last year x trailing 12-month growth
  ets                Holt-Winters on log output per day (additive season, damped trend)
  ridge_base         direct ridge per horizon: calendar + recent production
  ridge_enso         ridge_base + ONI and national weather anomalies
  gbm_enso           gradient boosting on the ridge_enso features

Evaluation: expanding-window rolling origin, origins Jan 2010 - Oct 2026; models are
re-trained at every origin (GBM every 3 months) using only targets observed by T.
Random train/test splits would leak the future (neighbouring months share weather,
trees and labour) and are not used.
"""
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from config import GOLD, REPORTS

warnings.filterwarnings("ignore")
RES = GOLD / "results"
H = range(1, 13)
EVAL_START = pd.Timestamp("2010-01-01")
STRONG_EVENTS = ["2009-12-01", "2015-12-01", "2023-12-01"]  # peak ONI >= 1.5 with full aftermath


def national() -> pd.DataFrame:
    p = pd.read_parquet(GOLD / "panel_month.parquet")
    d = p[p.unit == "MY"].set_index("date").sort_index()
    d["y"] = np.log(d.cpo_t_per_day)
    return d


def design(d: pd.DataFrame) -> pd.DataFrame:
    """One row per (origin T, horizon h) with features known at T and the target."""
    from gold import holiday_calendar
    cal = holiday_calendar().set_index("date")  # known in advance, also for future months
    y, oni = d.y, d.oni
    tmax, rain = d.tmax_anom_c, d.precip_anom_pct
    idx = d.index
    rows = []
    valid_T = [T for T in idx if T >= pd.Timestamp("2002-01-01") and not np.isnan(y.get(T, np.nan))]
    for T in valid_T:
        i = idx.get_loc(T)
        lvl12 = y.iloc[i - 11:i + 1].mean()
        lvl3 = y.iloc[i - 2:i + 1].mean()
        growth = lvl12 - y.iloc[i - 23:i - 11].mean()
        oni_last = oni.iloc[i - 1]
        oni_12 = oni.iloc[i - 12:i].mean()
        for h in H:
            if i + h >= len(idx):
                tau, target = T + pd.DateOffset(months=h), np.nan
            else:
                tau, target = idx[i + h], y.iloc[i + h]
            lo_k, hi_k = h - 14, h - 6          # window months relative to T: T+lo..T+hi
            o_obs = [oni.iloc[i + k] for k in range(lo_k, hi_k + 1) if k <= -1]
            w_obs = [k for k in range(lo_k, hi_k + 1) if k <= 0]
            rows.append({
                "T": T, "h": h, "tau": tau, "y": target, "month": tau.month,
                "ramadan_share": cal.loc[tau, "ramadan_share"],
                "eid_share": cal.loc[tau, "eid_share"],
                "y_same_month_ly": y.iloc[i + h - 12], "lvl12": lvl12, "lvl3": lvl3, "growth": growth,
                "oni_window_obs": np.mean(o_obs), "oni_window_frac_obs": len(o_obs) / 9,
                "oni_last": oni_last, "oni_12m": oni_12,
                "tmax_window_obs": np.mean([tmax.iloc[i + k] for k in w_obs]),
                "rain_window_obs": np.mean([rain.iloc[i + k] for k in w_obs]),
                "tmax_3m": tmax.iloc[i - 2:i + 1].mean(), "rain_3m": rain.iloc[i - 2:i + 1].mean(),
                "days": tau.days_in_month,
            })
    X = pd.DataFrame(rows)
    X = pd.concat([X, pd.get_dummies(X.month, prefix="m", dtype=float)], axis=1)
    return X


BASE_F = ["ramadan_share", "eid_share", "y_same_month_ly", "lvl12", "lvl3", "growth"] + \
         [f"m_{k}" for k in range(1, 13)]
ENSO_F = BASE_F + ["oni_window_obs", "oni_last", "oni_12m", "tmax_window_obs",
                   "rain_window_obs", "tmax_3m", "rain_3m"]


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25)))


def gbm():
    return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=300,
                                         min_samples_leaf=15, l2_regularization=1.0, random_state=0)


def rolling_origin(d: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    origins = [T for T in X["T"].unique() if T >= EVAL_START]
    out, gbm_models = [], {}
    for T in origins:
        i = d.index.get_loc(T)
        # ETS on log output per day, trained on data up to T
        hist = d.y.iloc[:i + 1].dropna()  # production starts Jan 2000
        ets = ExponentialSmoothing(hist.values, trend="add", damped_trend=True, seasonal="add",
                                   seasonal_periods=12).fit()
        ets_fc = ets.forecast(12)
        test = X[(X["T"] == T) & X.y.notna()]
        for _, r in test.iterrows():
            h = int(r.h)
            train = X[(X.h == h) & (X.tau <= T) & X.y.notna()]
            preds = {
                "seasonal_naive": r.y_same_month_ly,
                "naive_drift": r.y_same_month_ly + r.growth,
                "ets": ets_fc[h - 1],
            }
            mb = ridge().fit(train[BASE_F], train.y)
            me = ridge().fit(train[ENSO_F], train.y)
            preds["ridge_base"] = mb.predict(test.loc[[r.name], BASE_F])[0]
            preds["ridge_enso"] = me.predict(test.loc[[r.name], ENSO_F])[0]
            if T.month in (1, 4, 7, 10) or h not in gbm_models:
                gbm_models[h] = gbm().fit(train[ENSO_F], train.y)
            preds["gbm_enso"] = gbm_models[h].predict(test.loc[[r.name], ENSO_F])[0]
            for model, yhat in preds.items():
                out.append({"T": T, "h": h, "tau": r.tau, "model": model,
                            "actual_t": np.exp(r.y) * r.days, "pred_t": np.exp(yhat) * r.days})
    res = pd.DataFrame(out)
    res["err_t"] = res.pred_t - res.actual_t
    res["ape"] = res.err_t.abs() / res.actual_t * 100
    peaks = pd.to_datetime(STRONG_EVENTS)
    res["el_nino_aftermath"] = res.tau.apply(
        lambda t: any(p + pd.DateOffset(months=6) <= t <= p + pd.DateOffset(months=18) for p in peaks))
    return res


def metrics(res: pd.DataFrame) -> pd.DataFrame:
    def agg(g):
        return pd.Series({"mape": g.ape.mean(), "rmse_kt": np.sqrt((g.err_t ** 2).mean()) / 1e3,
                          "bias_kt": g.err_t.mean() / 1e3, "n": len(g)})
    rows = []
    for subset, g0 in [("all", res), ("el_nino_aftermath", res[res.el_nino_aftermath])]:
        for hset, g1 in [("h1-12", g0), ("h3", g0[g0.h == 3]), ("h6", g0[g0.h == 6]),
                         ("h9", g0[g0.h == 9]), ("h12", g0[g0.h == 12])]:
            for model, g in g1.groupby("model"):
                rows.append({"subset": subset, "horizon": hset, "model": model, **agg(g)})
    return pd.DataFrame(rows)


def diebold_mariano(res: pd.DataFrame, a="ridge_enso", b="ridge_base", h=None, subset=None):
    """DM test on squared errors with Newey-West variance (lag h-1)."""
    r = res if subset is None else res[res[subset]]
    if h is not None:
        r = r[r.h == h]
    e = r.pivot_table(index=["T", "h"], columns="model", values="err_t")
    dlt = (e[a] ** 2 - e[b] ** 2).dropna().values / 1e12
    n, lag = len(dlt), max((h or 1) - 1, 1)
    u = dlt - dlt.mean()
    var = u @ u / n + 2 * sum((1 - k / (lag + 1)) * (u[k:] @ u[:-k]) / n for k in range(1, lag + 1))
    stat = dlt.mean() / np.sqrt(var / n)
    from scipy.stats import norm
    return {"a": a, "b": b, "h": h, "subset": subset or "all", "n": n,
            "dm_stat": float(stat), "p_value": float(2 * norm.sf(abs(stat))),
            "a_better": bool(dlt.mean() < 0)}


def run() -> dict:
    d = national()
    X = design(d)
    res = rolling_origin(d, X)
    met = metrics(res)
    RES.mkdir(parents=True, exist_ok=True)
    res.to_parquet(RES / "forecast_backtest.parquet", index=False)
    met.to_csv(RES / "forecast_metrics.csv", index=False)
    dm = [diebold_mariano(res, h=h) for h in (3, 6, 9, 12)]
    dm += [diebold_mariano(res, h=h, subset="el_nino_aftermath") for h in (6, 9, 12)]
    dm += [diebold_mariano(res, a="ridge_enso", b="seasonal_naive", h=h) for h in (3, 6, 12)]
    pd.DataFrame(dm).to_csv(RES / "forecast_dm_tests.csv", index=False)
    X.to_parquet(RES / "forecast_design.parquet", index=False)
    tab = met[met.horizon == "h1-12"].pivot(index="model", columns="subset", values="mape").round(2)
    out = {"mape_h1_12": tab.to_dict(), "dm_tests": dm,
           "origins": [str(res["T"].min().date()), str(res["T"].max().date())],
           "n_forecasts_per_model": int(res.groupby("model").size().iloc[0])}
    (REPORTS / "forecast_results.json").write_text(json.dumps(out, indent=2))
    print("forecast MAPE (h1-12):\n", tab)
    return out


if __name__ == "__main__":
    run()
