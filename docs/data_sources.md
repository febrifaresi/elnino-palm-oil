# Data sources

All files in `data/raw/` were collected on **17 December 2026** through a web browser (the
analysis workspace cannot reach these sites directly). They are stored exactly as collected;
every later change happens in code (`src/`).

| Raw file | Source | What it holds | Coverage | Access |
|---|---|---|---|---|
| `mpob_state_monthly_2000_2026.csv` | Malaysian Palm Oil Board (MPOB), Economics & Industry Development Division — `bepi.mpob.gov.my/stat/web_report1.php?val=YYYY44` (CPO production by state) and `val=YYYY69` (OER by state) | Monthly crude palm oil production (t) and oil extraction rate (%) for 11 states/groups and 3 aggregates | Jan 2000 – Nov 2026 | Free account required (registered 17 Dec 2026) |
| `mpob_summary_monthly.csv` | MPOB, "Summary of the Malaysian Palm Oil Industry" — `val=YYYY84` | National production (CPO, kernel, kernel oil), closing stocks, exports, imports, FFB price (RM, 1% OER) | Jan 2008 – Nov 2026 | Public |
| `noaa_oni.csv` | NOAA Climate Prediction Center, Oceanic Niño Index — `cpc.ncep.noaa.gov/data/indices/oni.ascii.txt` | 3-month running mean of Niño-3.4 SST and its anomaly | DJF 1995 – SON 2026 | Public |
| `weather_era5_point_monthly.csv` | ECMWF ERA5 reanalysis via the Open-Meteo Historical Weather API (`archive-api.open-meteo.com`, `models=era5`) | Daily precipitation and maximum temperature aggregated to months for 17 oil palm points | Jan 1998 – Nov 2026 | Public, no key |
| `fred_PPOILUSDM.csv` | FRED (St. Louis Fed), series PPOILUSDM, from IMF Primary Commodity Prices | Global palm oil price, USD per metric ton | Jan 1992 – Oct 2026 | Public |
| `openmeteo_weather_region_monthly.csv` | Open-Meteo default ("best match") blend, 7 points averaged to 3 regions | Kept **only** to document why it was rejected | Jan 2003 – Nov 2026 | Public |

## Sources considered and rejected

- **NASA POWER** (`PRECTOTCORR`): monthly precipitation drifts upward from 2021 (Johor mean
  6 → 14 mm/day) and reaches impossible values in 2026 (55–164 mm/day). Not usable.
- **Open-Meteo default blend**: switches from ERA5 to a higher-resolution forecast model in
  2017, which lifts Peninsular rainfall from about 2,000 to 3,500+ mm/yr. Pinning the model to
  ERA5 removes the break (Johor 2017–2026: 2,000–2,800 mm/yr, identical to the blend before 2017).
- **MPOB FFB yield per hectare**: only published as PDFs for 2024–2026, too short for this study.
- **Indonesia (BPS, GAPKI)**: no public monthly production by province; out of scope by design.

## Weather points

Points sit in major oil palm districts of each MPOB reporting state. A state's weather is the
equal-weight mean of its points (ERA5 grid is ~0.25°, so each point is one grid cell).

| MPOB state | Points |
|---|---|
| Johor | Kluang (2.03, 103.32), Segamat (2.50, 102.82) |
| Pahang | Rompin (2.80, 103.20), Jerantut (3.70, 102.50) |
| Perak | Teluk Intan (3.98, 101.05), Kerian (5.00, 100.65) |
| Selangor | Kuala Selangor (3.30, 101.35) |
| Negeri Sembilan | Jempol (2.75, 102.30) |
| Kedah | Kulim (5.45, 100.65) |
| Kelantan | Gua Musang (4.85, 102.00) |
| Terengganu | Kemaman (4.30, 103.20) |
| Other states (Perlis, Penang, Melaka) | Melaka (2.30, 102.30) |
| Sabah | Kinabatangan (5.45, 117.90), Lahad Datu (4.85, 118.15), Tawau (4.45, 117.70) |
| Sarawak | Bintulu (3.20, 113.10), Mukah (2.60, 112.30) |

Coordinates listed are the requested ones; the file stores the grid cell ERA5 returned.

## Licences and attribution

MPOB statistics are used for non-commercial research with attribution. FRED notes that the
IMF price series is copyrighted; it is cited, not redistributed beyond this study. ERA5:
Copernicus Climate Change Service; Open-Meteo data are CC BY 4.0. NOAA data are public domain.
