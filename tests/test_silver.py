"""Data tests for the silver layer. Run: python -m pytest -q tests"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import SILVER, STATES  # noqa: E402

STATE_CODES = sorted(v[0] for v in STATES.values())
PM_STATES = sorted(v[0] for v in STATES.values() if v[2] == "PM")


@pytest.fixture(scope="module")
def t():
    return {p.stem: pd.read_parquet(p) for p in SILVER.glob("*.parquet")}


def full_calendar(dates: pd.Series) -> bool:
    expected = pd.date_range(dates.min(), dates.max(), freq="MS")
    return len(expected) == dates.nunique() and set(expected) == set(dates)


# ---------------------------------------------------------------- uniqueness & completeness
@pytest.mark.parametrize("table,key", [
    ("production_state_month", ["state_code", "date"]),
    ("national_month", ["date"]),
    ("oni_month", ["date"]),
    ("weather_point_month", ["point", "date"]),
    ("weather_state_month", ["state_code", "date"]),
    ("price_month", ["date"]),
])
def test_unique_key(t, table, key):
    assert not t[table].duplicated(key).any()


def test_production_complete_panel(t):
    p = t["production_state_month"]
    assert p["date"].min() == pd.Timestamp("2000-01-01")
    for code, g in p.groupby("state_code"):
        assert full_calendar(g["date"]), code
    assert p.groupby("state_code").size().nunique() == 1
    assert sorted(p.loc[~p.is_aggregate, "state_code"].unique()) == STATE_CODES


def test_no_missing_core_values(t):
    p = t["production_state_month"]
    assert p[["cpo_t", "oer_pct"]].notna().all().all()
    w = t["weather_state_month"]
    assert w[["precip_mm", "tmax_c", "water_deficit_mm"]].notna().all().all()


def test_weather_covers_every_state_and_lag_window(t):
    w = t["weather_state_month"]
    assert sorted(w["state_code"].unique()) == STATE_CODES
    # Weather must start >= 24 months before production to support lagged features.
    assert w["date"].min() <= pd.Timestamp("1998-01-01")
    assert w["date"].max() >= t["production_state_month"]["date"].max()
    for code, g in w.groupby("state_code"):
        assert full_calendar(g["date"]), code
        assert (g["n_points"] >= 1).all()


def test_weather_points_full_months(t):
    pts = t["weather_point_month"]
    days = pts["date"].dt.days_in_month
    assert (pts["n_days"] == days).all(), "a point-month is missing daily values"


# ---------------------------------------------------------------- value ranges
def test_value_ranges(t):
    p = t["production_state_month"]
    assert (p["cpo_t"] >= 0).all()
    assert p["oer_pct"].between(14, 24).all()
    w = t["weather_state_month"]
    assert w["precip_mm"].between(0, 1500).all()
    assert w["tmax_c"].between(24, 38).all()
    assert w["rain_days"].between(0, 31).all()
    assert w["water_deficit_mm"].between(0, 150).all()
    assert w["soil_reserve_mm"].between(0, 200).all()
    o = t["oni_month"]
    assert o["oni"].between(-3.5, 3.5).all()
    pr = t["price_month"]
    assert pr["price_usd_t"].between(100, 2500).all()


# ---------------------------------------------------------------- reconciliation
def test_states_sum_to_aggregates(t):
    p = t["production_state_month"].pivot(index="date", columns="state_code", values="cpo_t")
    assert (p[PM_STATES].sum(axis=1) - p["PM"]).abs().max() <= 1
    assert (p["SBH"] + p["SWK"] - p["EM"]).abs().max() <= 1
    assert (p["PM"] + p["EM"] - p["MY"]).abs().max() <= 1


def test_state_file_matches_national_summary(t):
    my = t["production_state_month"].query("state_code == 'MY'")[["date", "cpo_t"]]
    nat = t["national_month"][["date", "cpo_prod_t"]]
    m = my.merge(nat, on="date")
    assert len(m) == len(nat)  # every national month has a state-file match
    assert (m["cpo_t"] - m["cpo_prod_t"]).abs().max() == 0


def test_ffb_processed_consistent(t):
    p = t["production_state_month"]
    implied = p["ffb_processed_t"] * p["oer_pct"] / 100
    assert ((implied - p["cpo_t"]).abs() / p["cpo_t"].clip(lower=1)).max() < 0.001


# ---------------------------------------------------------------- ENSO logic
def test_known_el_nino_events_flagged(t):
    o = t["oni_month"].set_index("date")
    for d in ["1997-11-01", "2009-12-01", "2015-12-01", "2023-12-01", "2026-10-01"]:
        assert o.loc[d, "enso_phase"] == "el_nino", d
    assert o.loc["2015-12-01", "el_nino_strength"] == "very_strong"
    assert o.loc["2011-01-01", "enso_phase"] == "la_nina"


def test_water_balance_behaviour(t):
    w = t["weather_state_month"]
    wet = w["precip_mm"] >= 150
    assert (w.loc[wet, "water_deficit_mm"] == 0).all()
    # A deficit can only happen once the soil reserve is empty.
    assert (w.loc[w["water_deficit_mm"] > 0, "soil_reserve_mm"] == 0).all()
