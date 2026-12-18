"""Data tests for the gold panel and the analysis outputs."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from config import GOLD, REPORTS  # noqa: E402


@pytest.fixture(scope="module")
def panel():
    path = GOLD / "panel_month.parquet"
    if not path.exists():
        pytest.skip("gold layer not built yet")
    return pd.read_parquet(path)


def test_panel_unique_and_complete(panel):
    assert not panel.duplicated(["unit", "date"]).any()
    assert panel.unit.nunique() == 13
    assert panel.groupby("unit").size().nunique() == 1
    prod = panel.dropna(subset=["cpo_t"])
    assert prod.date.min() == pd.Timestamp("2000-01-01")
    assert prod.groupby("unit").size().nunique() == 1


def test_weather_weights_sum_to_one():
    w = pd.read_csv(GOLD / "weather_weights.csv")
    assert np.isclose(w.w_national.sum(), 1)
    assert np.allclose(w.groupby("region").w_region.sum(), 1)


def test_holiday_shares(panel):
    assert panel.ramadan_share.between(0, 1).all() and panel.eid_share.between(0, 1).all()
    my = panel[panel.unit == "MY"].set_index("date")
    # Eid 2015 was 17 July, Eid 2024 was 10 April
    assert my.loc["2015-07-01", "eid_share"] > 0 and my.loc["2024-04-01", "eid_share"] > 0
    assert my.loc["2015-01-01", "eid_share"] == 0


def test_national_weather_between_state_extremes(panel):
    wide = panel.pivot(index="date", columns="unit", values="precip_mm")
    states = wide.drop(columns=["MY", "PM"])
    assert (wide.MY >= states.min(axis=1) - 1e-9).all() and (wide.MY <= states.max(axis=1) + 1e-9).all()


def test_results_are_internally_consistent():
    path = REPORTS / "effect_results.json"
    if not path.exists():
        pytest.skip("models not run yet")
    e = json.loads(path.read_text())
    m = e["main_effect_pct_per_oni"]
    assert m["lo"] < m["est"] < m["hi"]
    f = json.loads((REPORTS / "forecast_results.json").read_text())
    assert set(f["mape_h1_12"]["all"]) >= {"seasonal_naive", "ridge_base", "ridge_enso"}
