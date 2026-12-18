# El Niño and Malaysian Palm Oil

> **Status: complete.**
> **Live dashboard:** [elnino-palm-oil.streamlit.app](https://elnino-palm-oil.streamlit.app) ·
> **Slide deck (PDF):** [El Niño and Malaysian Palm Oil](deck/El%20Ni%C3%B1o%20and%20Malaysian%20Palm%20Oil.pdf) ·
> **Notebooks:** [`notebooks/`](notebooks/) · **Write-up:** [reports/findings.md](reports/findings.md)

A strong El Niño is under way: the Oceanic Niño Index reached **+2.73 °C** in Sep–Nov 2026, above
the 2015/16 peak and the highest on record. El Niño brings hot, dry months to Southeast Asia, and oil
palm answers with a long delay. Using 27 years of monthly Malaysian Palm Oil Board (MPOB) output for
11 states, ERA5 weather at 17 plantation locations and NOAA's El Niño index, this project asks
whether, how much and when El Niño cuts Malaysian palm oil output, and what that means for 2027.

## The answer

| | |
|---|---|
| **Effect** | A +1 °C El Niño index, averaged 6–14 months earlier, lowers Malaysian crude palm oil (CPO) output by **4.1%** (95% CI 1.7–6.5%). |
| **Timing** | Nothing in the same month; the hit lands **9–12 months later** (largest at 11), when bunches that aborted in the heat would have been harvested. |
| **Size in tonnes** | 2009/10: −9.4% (≈1.2 Mt CPO); 2015/16: −7.3% (≈1.1 Mt), in the year after the peak. |
| **Where** | All 13 state/region estimates negative, 10 significant. Sabah −5.3%, Peninsular −4.1%, Sarawak −2.7% (the wettest). |
| **Channel** | +1 °C maximum temperature 8 months earlier → −8.4% output; +10% rain 9 months earlier → +2.2%. Oil extraction rate rises 0.13 pp in dry months, then falls 0.11 pp a year later. |
| **Forecasting** | Adding El Niño information cuts the 9-month-ahead error after strong events from **9.4% to 5.1%** (Diebold–Mariano p = 0.01); no gain at 3 months. Best of six models over 2010–2026. |
| **Outlook** | 2026 ≈ 20.5 Mt. **2027 scenario: 18.8 Mt** (range 17.9–19.6), about 7% below a no-El Niño year, deepest around September 2027; recovery in 2028. |

Full write-up: [reports/findings.md](reports/findings.md) · model details: [reports/model_card.md](reports/model_card.md).

![Lag profile](reports/figures/fig02_lag_profile.png)
![Projection](reports/figures/fig10_projection.png)

## Explore

| | |
|---|---|
| **[Live dashboard](https://elnino-palm-oil.streamlit.app)** | Outlook 2027 · the El Niño effect (lag profiles, event explorer, robustness) · by state · forecast lab (pick a horizon, compare models) · data & method |
| **[Slide deck (PDF, 15 slides)](deck/El%20Ni%C3%B1o%20and%20Malaysian%20Palm%20Oil.pdf)** | The answer up front, five findings, forecasting, the 2027 outlook, implications and limits |
| **[Notebooks](notebooks/)** | 01 pipeline · 02 El Niño effect · 03 forecasting · 04 projection 2027, executed, with the reasoning behind each choice |

## Palm oil in five lines

Oil palm trees produce **fresh fruit bunches (FFB)** all year. Mills crush them into **crude palm oil
(CPO)**; the share of oil recovered is the **oil extraction rate (OER)**, about 20%. A bunch takes
roughly three to four years from flower initiation to harvest, and young flower clusters abort under
heat and drought, so dry, hot months show up as fewer bunches about a year later. Malaysia produces
about 19–20 Mt of CPO a year, roughly a quarter of world supply.

## Data

| Data | Source | Coverage |
|---|---|---|
| CPO production & OER by state (11) | MPOB statistics (free account) | Jan 2000 – Nov 2026, monthly |
| Stocks, exports, imports, FFB price | MPOB monthly summary | Jan 2008 – Nov 2026 |
| Oceanic Niño Index | NOAA Climate Prediction Center | 1995 – Sep–Nov 2026 |
| Rain & max temperature, 17 locations | ERA5 via Open-Meteo (`models=era5`) | Jan 1998 – Nov 2026, daily → monthly |
| Global palm oil price | IMF via FRED (`PPOILUSDM`) | Jan 1992 – Oct 2026 |

Two weather sources were rejected after checks (NASA POWER drifts from 2021; Open-Meteo's default blend
switches model in 2017). Provenance in [docs/data_sources.md](docs/data_sources.md); data model in
[docs/data_model.md](docs/data_model.md); checks in [reports/data_quality.md](reports/data_quality.md).

## Method in brief

1. **Pipeline** `raw → bronze → silver → gold` with 21 data tests (unique keys, complete calendars,
   ranges, states summing exactly to the national total, known El Niño events detected).
2. **Effect model** per unit: `log(CPO per day) ~ month + Ramadan/Eid shares + spline trend + mean ONI
   6–14 months earlier`, Newey–West errors; lag profiles 0–36 months, trend sensitivity, placebo with
   future ONI, event study, per-state models, weather channels, OER.
3. **Forecasting**: direct ridge per horizon (1–12 months) with and without El Niño/weather features vs
   seasonal naive, ETS and gradient boosting; expanding-window rolling origin 2010–2026 (no random
   splits); Diebold–Mariano tests.
4. **Outlook**: 12-month forecast with empirical intervals, plus a 2027–28 scenario (no-El Niño baseline ×
   estimated effect along two ONI analog paths, with the effect's 95% CI).

## Reproduce

```bash
pip install -r requirements.txt
python run_all.py                     # raw → bronze → silver → gold → tests → models → figures → notebooks
streamlit run dashboard/app.py        # dashboard locally (reads dashboard/data only)
```

The hosted dashboard runs on Streamlit Community Cloud from `dashboard/app.py` with
`dashboard/requirements.txt` (Python 3.12).

`run_all.py` rebuilds everything from `data/raw/` in about three minutes; models are deterministic.

## Repository

```
data/raw/         source files exactly as collected (bronze/silver/gold are rebuilt, not committed)
src/              config, ingest_bronze, silver, gold, effect_model, forecast, projection,
                  figures, quality_report, export_dashboard_data, build_notebooks
tests/            data tests for silver and gold
notebooks/        01 pipeline · 02 El Niño effect · 03 forecasting · 04 projection 2027 (executed)
reports/          findings, model card, data quality, results JSON, figures/
dashboard/        Streamlit app + its small data extract (theme in .streamlit/ at the root)
deck/             slide deck PDF and the script that generated its slides
docs/             data sources, data model
```

## Limits

Observational evidence (timing, placebo, consistency across states and out-of-sample skill, not an
experiment); only 8 complete El Niño events; the 2026 event exceeds every past one, so 2027 is a linear
extrapolation; state statistics by mill location, not estate data; trend flexibility moves the size
(−2% to −5%) but never the sign.
