"""Gold layer: one analysis-ready panel.

panel_month: one row per (unit, date). Units are the 11 MPOB states, the 3 regions
(PM = Peninsular, SBH = Sabah, SWK = Sarawak) and Malaysia (MY).

Weather for a region/national unit is the production-weighted mean of its states,
with fixed weights = each state's share of CPO output over 2000-2025 (fixed so that
weights do not move with the outcome we are trying to explain).

Anomalies are against the 1998-2025 monthly climatology of each unit.
"""
import numpy as np
import pandas as pd

from config import (EID_AL_FITR, EID_BREAK_DAYS, GOLD, RAMADAN_DAYS, SILVER,
                    STATES)


def holiday_calendar(start="1998-01-01", end="2028-12-31") -> pd.DataFrame:
    """Share of each month's days in Ramadan and in the Eid break (Eid day -1 .. +5)."""
    days = pd.DataFrame({"day": pd.date_range(start, end, freq="D")})
    days["ramadan"] = False
    days["eid_break"] = False
    for e in pd.to_datetime(EID_AL_FITR):
        days.loc[days.day.between(e - pd.Timedelta(days=RAMADAN_DAYS), e - pd.Timedelta(days=1)),
                 "ramadan"] = True
        days.loc[days.day.between(e - pd.Timedelta(days=1),
                                  e + pd.Timedelta(days=EID_BREAK_DAYS - 2)), "eid_break"] = True
    days["date"] = days.day.dt.to_period("M").dt.to_timestamp()
    cal = days.groupby("date").agg(ramadan_share=("ramadan", "mean"),
                                   eid_share=("eid_break", "mean")).reset_index()
    return cal

WEATHER_VARS = ["precip_mm", "rain_days", "hot_days", "tmax_c", "water_deficit_mm"]
CLIM_YEARS = (1998, 2025)


def _load(name):
    return pd.read_parquet(SILVER / f"{name}.parquet")


def build() -> pd.DataFrame:
    prod = _load("production_state_month")
    wx = _load("weather_state_month")
    oni = _load("oni_month")[["date", "oni", "enso_phase", "el_nino_event", "el_nino_strength"]]

    region_of = {v[0]: v[2] for v in STATES.values()}
    states = prod[~prod.is_aggregate]
    w = (states[states.date < "2026-01-01"].groupby("state_code").cpo_t.sum())
    weights = pd.DataFrame({"state_code": w.index, "w_total": w.values})
    weights["region"] = weights.state_code.map(region_of)
    weights["w_region"] = weights.w_total / weights.groupby("region").w_total.transform("sum")
    weights["w_national"] = weights.w_total / weights.w_total.sum()

    # Weather per unit ----------------------------------------------------------
    st_wx = wx[["state_code", "date"] + WEATHER_VARS].rename(columns={"state_code": "unit"})
    m = wx.merge(weights, on="state_code")
    reg_wx = (m.assign(**{v: m[v] * m.w_region for v in WEATHER_VARS})
              .groupby(["region", "date"])[WEATHER_VARS].sum().reset_index()
              .rename(columns={"region": "unit"}))
    reg_wx = reg_wx[reg_wx.unit == "PM"]  # Sabah and Sarawak are single states already
    nat_wx = (m.assign(**{v: m[v] * m.w_national for v in WEATHER_VARS})
              .groupby("date")[WEATHER_VARS].sum().reset_index().assign(unit="MY"))
    unit_wx = pd.concat([st_wx, reg_wx, nat_wx], ignore_index=True)

    # Monthly climatology anomalies (1998-2025)
    unit_wx["month"] = unit_wx.date.dt.month
    base = unit_wx[unit_wx.date.dt.year.between(*CLIM_YEARS)]
    clim = base.groupby(["unit", "month"])[["precip_mm", "tmax_c"]].mean().add_suffix("_clim")
    unit_wx = unit_wx.join(clim, on=["unit", "month"])
    unit_wx["precip_anom_pct"] = (unit_wx.precip_mm / unit_wx.precip_mm_clim - 1) * 100
    unit_wx["tmax_anom_c"] = unit_wx.tmax_c - unit_wx.tmax_c_clim
    unit_wx = unit_wx.drop(columns=["month", "precip_mm_clim", "tmax_c_clim"])

    # Production per unit ---------------------------------------------------------
    keep = prod[prod.state_code.isin(list(region_of) + ["PM", "SBH", "SWK", "MY"])]
    p = keep.rename(columns={"state_code": "unit"})[
        ["unit", "state_name", "date", "cpo_t", "oer_pct", "ffb_processed_t"]]
    p["level"] = np.where(p.unit == "MY", "national",
                          np.where(p.unit == "PM", "region",
                                   np.where(p.unit.isin(["SBH", "SWK"]), "state_region", "state")))
    p["region"] = p.unit.map(region_of).fillna(p.unit)

    # Weather starts in 1998 (for lags); keep those months with empty production.
    panel = unit_wx.merge(p, on=["unit", "date"], how="left")
    names = p.drop_duplicates("unit").set_index("unit")
    for c in ["state_name", "level", "region"]:
        panel[c] = panel.unit.map(names[c])
    panel = panel.merge(oni, on="date", how="left")
    panel = panel.merge(holiday_calendar(), on="date", how="left")
    panel["log_cpo"] = np.log(panel.cpo_t)
    panel["year"] = panel.date.dt.year
    panel["month"] = panel.date.dt.month
    panel["days_in_month"] = panel.date.dt.days_in_month
    panel["cpo_t_per_day"] = panel.cpo_t / panel.days_in_month
    panel = panel.sort_values(["unit", "date"]).reset_index(drop=True)

    GOLD.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(GOLD / "panel_month.parquet", index=False)
    weights.to_csv(GOLD / "weather_weights.csv", index=False)
    print(f"gold    panel_month {len(panel):6d} rows, {panel.unit.nunique()} units "
          f"{panel.date.min():%Y-%m} .. {panel.date.max():%Y-%m}")
    return panel


if __name__ == "__main__":
    build()
