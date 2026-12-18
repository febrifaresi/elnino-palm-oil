# Data model

```
data/raw     files exactly as collected (never edited)
data/bronze  one Parquet per raw file, all columns as text + lineage (_source, _ingested_at, _row)
             + _manifest.json (row counts, SHA-256 of each raw file)
data/silver  typed, standardised monthly tables (this document)
data/gold    analysis-ready panels and features (stage 2)
```

All silver tables are monthly; `date` is the first day of the month.

## production_state_month — key (state_code, date)

| Column | Meaning |
|---|---|
| state_code | JHR, KDH, KTN, NSN, PHG, PRK, SGR, TRG, OTH, SBH, SWK; aggregates PM, EM, MY |
| state_name, region | Display name; region PM / SBH / SWK (aggregates carry their own code) |
| is_aggregate | True for Peninsular (PM), Sabah & Sarawak (EM), Malaysia (MY) |
| cpo_t | Crude palm oil produced by mills in the state (tonnes) |
| oer_pct | Oil extraction rate: CPO ÷ fresh fruit bunches processed (%) |
| ffb_processed_t | Fresh fruit bunches processed, implied = cpo_t ÷ (oer_pct / 100) |

Cleaning rules: thousands separators removed; MPOB names mapped to codes (unknown names fail
the build); each month takes the **revised** figure printed in the following year's report when
available, otherwise the first-published figure. Production is by mill location, so fruit
moving across state lines is counted where it is milled.

## national_month — key (date)

MPOB national summary: `cpo_prod_t, pk_prod_t, pko_prod_t, po_stock_t` (closing palm oil
stocks), `po_export_t, po_import_t, ffb_price_rm` (RM per tonne at 1% OER), and
`stock_export_ratio` = closing stocks ÷ monthly exports.

## oni_month — key (date)

ONI is a 3-month running mean; it is dated to the centre month (DJF → January).
`enso_phase` = el_nino / la_nina / neutral using NOAA's rule (|ONI| ≥ 0.5 for at least five
consecutive overlapping seasons). `el_nino_event` numbers each event; `el_nino_peak_oni` and
`el_nino_strength` (weak < 1.0 ≤ moderate < 1.5 ≤ strong < 2.0 ≤ very strong) describe it.

## weather_point_month — key (point, date)

Per ERA5 grid cell: `precip_mm` (monthly total), `rain_days` (days ≥ 1 mm), `hot_days`
(days with Tmax ≥ 33 °C), `tmax_c` (mean daily maximum), `n_days` (daily values present),
plus the returned grid-cell `lat, lon, elev_m`.

## weather_state_month — key (state_code, date)

Equal-weight mean of the state's points, plus a monthly soil-water bucket used in oil palm
agronomy:

```
reserve_t = clip(reserve_{t-1} + P_t − 150, 0, 200)
deficit_t = max(0, 150 − P_t − reserve_{t-1})
```

with potential evapotranspiration fixed at 150 mm/month and 200 mm of available soil water
(starting full in Jan 1998). `water_deficit_mm` is the monthly shortfall; `dry_month` flags
P < 100 mm. These constants are conventions, not measurements; sensitivity is checked in the
analysis stage.

## price_month — key (date)

`price_usd_t`: global palm oil price (IMF via FRED), USD per metric ton.
