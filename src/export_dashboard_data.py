"""Export the small tables the Streamlit dashboard reads (dashboard/data/, < 1 MB)."""
import json
import shutil

import pandas as pd

from config import GOLD, REPORTS, ROOT, SILVER

RES = GOLD / "results"
OUT = ROOT / "dashboard" / "data"


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    p = pd.read_parquet(GOLD / "panel_month.parquet")
    cols = ["unit", "state_name", "date", "cpo_t", "oer_pct", "precip_mm", "water_deficit_mm",
            "tmax_c", "precip_anom_pct", "tmax_anom_c", "oni", "enso_phase"]
    p[p.date >= "2000-01-01"][cols].round(3).to_csv(OUT / "panel_month.csv", index=False)
    pd.read_parquet(SILVER / "oni_month.parquet")[["date", "oni", "enso_phase", "el_nino_strength"]] \
        .to_csv(OUT / "oni_month.csv", index=False)
    pd.read_parquet(SILVER / "price_month.parquet").to_csv(OUT / "price_month.csv", index=False)
    nat = pd.read_parquet(SILVER / "national_month.parquet")
    nat[["date", "po_stock_t", "po_export_t", "ffb_price_rm"]].to_csv(OUT / "national_month.csv", index=False)
    for name in ["oni_lag_profile", "tmax_lag_profile", "rain_lag_profile", "oer_lag_profile", "robustness",
                 "by_unit", "event_path", "event_summary", "channels", "forecast_metrics",
                 "forecast_dm_tests", "projection_forecast_12m", "projection_scenario", "oni_paths",
                 "price_context"]:
        shutil.copy(RES / f"{name}.csv", OUT / f"{name}.csv")
    bt = pd.read_parquet(RES / "forecast_backtest.parquet")
    bt = bt[bt.model.isin(["ridge_enso", "ridge_base", "seasonal_naive"])]
    bt[["T", "h", "tau", "model", "actual_t", "pred_t", "el_nino_aftermath"]].round(0) \
        .to_csv(OUT / "forecast_backtest.csv", index=False)
    summary = {k: json.loads((REPORTS / f"{k}_results.json").read_text())
               for k in ["effect", "forecast", "projection"]}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    size = sum(f.stat().st_size for f in OUT.iterdir()) / 1e3
    print(f"export  dashboard/data  {len(list(OUT.iterdir()))} files, {size:.0f} KB")


if __name__ == "__main__":
    run()
