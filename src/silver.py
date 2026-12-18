"""Silver layer: typed, standardised, documented tables built from bronze.

Tables (all monthly, `date` = first day of the month):
  production_state_month  MPOB CPO production and OER per state + aggregates
  national_month          MPOB national summary (stocks, exports, imports, FFB price)
  oni_month               NOAA ONI mapped to its centre month, with ENSO phase
  weather_state_month     ERA5 weather per state (mean of points) + water balance
  weather_point_month     ERA5 weather per point (for audit)
  price_month             FRED/IMF global palm oil price (USD/t)

Cleaning rules are listed in docs/data_model.md; each function says what it does.
"""
import numpy as np
import pandas as pd

from config import (AGGREGATES, BRONZE, ETP_MM_PER_MONTH, ONI_EL_NINO,
                    ONI_LA_NINA, SILVER, SOIL_RESERVE_MM, STATES)


def _bronze(name: str) -> pd.DataFrame:
    df = pd.read_parquet(BRONZE / f"{name}.parquet")
    return df.drop(columns=[c for c in df.columns if c.startswith("_")])


def _num(s: pd.Series) -> pd.Series:
    """Parse numbers written with thousands separators; blank -> NaN."""
    return pd.to_numeric(s.str.replace(",", "", regex=False).str.strip().replace("", np.nan))


def _yyyymm_to_date(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s.astype(str).str.strip() + "01", format="%Y%m%d")


# --------------------------------------------------------------------------- MPOB
def production_state_month() -> pd.DataFrame:
    df = _bronze("mpob_state_monthly")
    df["mpob_name"] = df["state"].str.strip().str.upper()
    lookup = {k: (v[0], v[1], v[2], False) for k, v in STATES.items()}
    lookup.update({k: (v[0], v[1], v[0], True) for k, v in AGGREGATES.items()})
    unknown = set(df["mpob_name"]) - set(lookup)
    if unknown:
        raise ValueError(f"Unknown MPOB entities: {unknown}")
    df[["state_code", "state_name", "region", "is_aggregate"]] = pd.DataFrame(
        df["mpob_name"].map(lookup).tolist(), index=df.index)
    df["date"] = _yyyymm_to_date(df["yyyymm"])
    df["cpo_t"] = _num(df["cpo_prod_t"])
    df["oer_pct"] = _num(df["oer_pct"])
    # FFB processed by mills (tonnes) implied by CPO output and extraction rate.
    df["ffb_processed_t"] = (df["cpo_t"] / (df["oer_pct"] / 100)).round(0)
    df["is_aggregate"] = df["is_aggregate"].astype(bool)
    cols = ["date", "state_code", "state_name", "region", "is_aggregate",
            "cpo_t", "oer_pct", "ffb_processed_t", "mpob_name"]
    return df[cols].sort_values(["state_code", "date"]).reset_index(drop=True)


def national_month() -> pd.DataFrame:
    df = _bronze("mpob_summary_monthly")
    out = pd.DataFrame({"date": pd.to_datetime(dict(year=_num(df["year"]),
                                                    month=_num(df["month"]), day=1))})
    for c in ["cpo_prod_t", "pk_prod_t", "pko_prod_t", "po_stock_t",
              "po_export_t", "po_import_t", "ffb_price_rm"]:
        out[c] = _num(df[c])
    # Stock-to-usage style ratio: closing stock / exports (months of export cover).
    out["stock_export_ratio"] = out["po_stock_t"] / out["po_export_t"]
    return out.sort_values("date").reset_index(drop=True)


# --------------------------------------------------------------------------- ONI
SEASON_CENTRE = {"DJF": 1, "JFM": 2, "FMA": 3, "MAM": 4, "AMJ": 5, "MJJ": 6,
                 "JJA": 7, "JAS": 8, "ASO": 9, "SON": 10, "OND": 11, "NDJ": 12}


def oni_month() -> pd.DataFrame:
    """ONI is a 3-month running mean; assign it to the centre month (DJF -> Jan).

    ENSO phase follows NOAA: El Niño (La Niña) when ONI >= +0.5 (<= -0.5) for at
    least 5 consecutive overlapping seasons. Event strength from peak ONI:
    weak <1.0, moderate 1.0-1.5, strong 1.5-2.0, very strong >=2.0.
    """
    df = _bronze("noaa_oni")
    out = pd.DataFrame({
        "date": pd.to_datetime(dict(year=_num(df["year"]),
                                    month=df["season"].str.strip().map(SEASON_CENTRE), day=1)),
        "season": df["season"].str.strip(),
        "oni": _num(df["anom"]),
        "nino34_sst": _num(df["total"]),
    }).sort_values("date").reset_index(drop=True)

    def runs(mask: pd.Series) -> pd.Series:
        grp = (mask != mask.shift()).cumsum()
        length = mask.groupby(grp).transform("size")
        return mask & (length >= 5), grp

    warm, gw = runs(out["oni"] >= ONI_EL_NINO)
    cold, gc = runs(out["oni"] <= ONI_LA_NINA)
    out["enso_phase"] = np.select([warm, cold], ["el_nino", "la_nina"], "neutral")

    # Number each El Niño event and record its peak strength.
    ev = (warm & ~warm.shift(fill_value=False)).cumsum().where(warm)
    out["el_nino_event"] = ev.astype("Int64")
    peak = out.groupby("el_nino_event")["oni"].transform("max")
    out["el_nino_peak_oni"] = peak.where(warm)
    out["el_nino_strength"] = pd.cut(out["el_nino_peak_oni"], [0, 1.0, 1.5, 2.0, 9],
                                     labels=["weak", "moderate", "strong", "very_strong"],
                                     right=False).astype(object)
    return out


# --------------------------------------------------------------------------- Weather
def weather_point_month() -> pd.DataFrame:
    df = _bronze("weather_era5_point_monthly")
    out = pd.DataFrame({
        "date": _yyyymm_to_date(df["yyyymm"]),
        "mpob_name": df["state"].str.strip().str.upper(),
        "point": df["point"].str.strip(),
        "lat": _num(df["lat"]), "lon": _num(df["lon"]), "elev_m": _num(df["elev"]),
        "precip_mm": _num(df["precip_mm"]),
        "rain_days": _num(df["rain_days"]),
        "hot_days": _num(df["hot_days"]),
        "tmax_c": _num(df["tmax_c"]),
        "n_days": _num(df["n_days"]),
    })
    out["state_code"] = out["mpob_name"].map({k: v[0] for k, v in STATES.items()})
    if out["state_code"].isna().any():
        raise ValueError("Weather point with unknown state")
    return out.sort_values(["state_code", "point", "date"]).reset_index(drop=True)


def water_balance(precip: pd.Series) -> pd.DataFrame:
    """Monthly soil-water bucket (oil palm convention).

    reserve_t = clip(reserve_{t-1} + P_t - ETP, 0, RESERVE)
    deficit_t = max(0, ETP - P_t - reserve_{t-1})
    Starts full. Returns deficit and reserve (mm).
    """
    reserve, res, defs = SOIL_RESERVE_MM, [], []
    for p in precip.to_numpy():
        deficit = max(0.0, ETP_MM_PER_MONTH - p - reserve)
        reserve = min(SOIL_RESERVE_MM, max(0.0, reserve + p - ETP_MM_PER_MONTH))
        defs.append(deficit)
        res.append(reserve)
    return pd.DataFrame({"water_deficit_mm": defs, "soil_reserve_mm": res}, index=precip.index)


def weather_state_month(points: pd.DataFrame) -> pd.DataFrame:
    """Average the points of each state (equal weights), then add water balance."""
    g = (points.groupby(["state_code", "date"])
         .agg(precip_mm=("precip_mm", "mean"), rain_days=("rain_days", "mean"),
              hot_days=("hot_days", "mean"), tmax_c=("tmax_c", "mean"),
              n_points=("point", "nunique"))
         .reset_index().sort_values(["state_code", "date"]))
    wb = g.groupby("state_code", group_keys=False)["precip_mm"].apply(water_balance)
    g = g.join(wb)
    g["dry_month"] = g["precip_mm"] < 100  # common agronomic threshold
    return g.reset_index(drop=True)


# --------------------------------------------------------------------------- Price
def price_month() -> pd.DataFrame:
    df = _bronze("fred_palm_oil_price")
    return pd.DataFrame({
        "date": pd.to_datetime(df["observation_date"].str.strip()),
        "price_usd_t": _num(df["PPOILUSDM"]),
    }).sort_values("date").reset_index(drop=True)


def build() -> dict:
    SILVER.mkdir(parents=True, exist_ok=True)
    points = weather_point_month()
    tables = {
        "production_state_month": production_state_month(),
        "national_month": national_month(),
        "oni_month": oni_month(),
        "weather_point_month": points,
        "weather_state_month": weather_state_month(points),
        "price_month": price_month(),
    }
    for name, df in tables.items():
        df.to_parquet(SILVER / f"{name}.parquet", index=False)
        print(f"silver  {name:26s} {len(df):6d} rows  "
              f"{df['date'].min():%Y-%m} .. {df['date'].max():%Y-%m}")
    return tables


if __name__ == "__main__":
    build()
