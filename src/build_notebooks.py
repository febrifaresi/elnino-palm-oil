"""Build and execute the four project notebooks (narrative in English)."""
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"

SETUP = """import sys, json, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path.cwd().parent
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd, numpy as np
from IPython.display import Image, display, Markdown
pd.set_option("display.width", 140); pd.set_option("display.max_columns", 20)
RES = ROOT / "data" / "gold" / "results"; FIG = ROOT / "reports" / "figures"
def fig(name): display(Image(filename=str(FIG / name), width=860))"""


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


def nb01():
    return [
        md("""
# 01 · Data pipeline

**Question of the project:** does El Niño reduce Malaysian palm oil output, by how much and when,
and what does the strong 2026 event imply for 2027–2028?

This notebook shows where the data come from and how they are made analysis-ready:
`raw → bronze → silver → gold`, with data tests at each step. All code lives in `src/`;
the notebook only calls it and shows the results.
"""),
        code(SETUP),
        md("""
## Sources

| Data | Source | Coverage |
|---|---|---|
| CPO production & oil extraction rate (OER) by state | MPOB statistics (free account) | Jan 2000 – Nov 2026, monthly, 11 states |
| National stocks, exports, FFB price | MPOB monthly summary | Jan 2008 – Nov 2026 |
| El Niño index (ONI) | NOAA Climate Prediction Center | 1995 – Sep–Nov 2026 |
| Weather (rain, max temperature) | ERA5 reanalysis via Open-Meteo, 17 oil palm locations | Jan 1998 – Nov 2026, daily → monthly |
| Global palm oil price | IMF via FRED (`PPOILUSDM`) | Jan 1992 – Oct 2026 |

Two weather sources were **rejected** after checks: NASA POWER (precipitation drifts upward from 2021
and reaches impossible values in 2026) and Open-Meteo's default blend (switches model in 2017, which
lifts Peninsular rainfall by ~60%). Pinning the model to ERA5 removes the break. Details in
`docs/data_sources.md`.
"""),
        md("## Bronze: raw files stored as-is, with a fingerprint"),
        code("""import ingest_bronze
manifest = ingest_bronze.ingest()
pd.DataFrame(manifest["tables"]).T[["raw_file", "rows", "sha256"]].assign(sha256=lambda d: d.sha256.str[:12])"""),
        md("## Silver: typed, standardised monthly tables"),
        code("""import silver
tables = silver.build()
tables["production_state_month"].query("state_code in ['JHR','SBH','SWK','MY']").tail(8)"""),
        md("""
Two cleaning decisions worth calling out:

* **Revisions.** MPOB revises a month in the following year's report. The parser keeps the revised figure.
* **ONI dating.** ONI is a 3-month running mean; it is dated to the centre month (Sep–Nov → October),
  and an El Niño is flagged with NOAA's rule (≥ +0.5 °C for five overlapping seasons).
"""),
        code("""oni = tables["oni_month"]
(oni.dropna(subset=["el_nino_event"]).groupby("el_nino_event")
    .agg(start=("date", "min"), end=("date", "max"), peak_oni=("oni", "max"), strength=("el_nino_strength", "first")))"""),
        md("## Data tests"),
        code("""import subprocess
r = subprocess.run([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")], capture_output=True, text=True, cwd=ROOT)
print(r.stdout[-400:])"""),
        md("""
The tests check unique keys, complete monthly calendars, value ranges, that state output sums exactly
to Peninsular Malaysia and Malaysia, that Malaysia equals the separate national summary in every
month, that known El Niño events are detected, and that the soil-water bucket behaves.
"""),
        md("## Gold: one panel for analysis"),
        code("""import gold
panel = gold.build()
w = pd.read_csv(ROOT / "data/gold/weather_weights.csv")
print("Weather weights (share of 2000–2025 CPO output):")
w.sort_values("w_national", ascending=False).round(3)"""),
        md("""
Region and national weather is the **production-weighted** mean of state weather with *fixed*
weights, so the weights never move with the outcome. Ramadan and the Eid break are added as the
share of each month's days, because harvesting slows during the fast and stops around Eid, and the
date moves ~11 days a year.
"""),
        code("""fig("fig01_oni_and_output.png")"""),
        md("""
**First look.** The deepest slumps in output growth (2010–11, 2016, 2024–25) come roughly a year after
the strongest El Niño peaks. The next notebook tests whether that is more than coincidence.
"""),
    ]


def nb02():
    return [
        md("""
# 02 · Does El Niño cut palm oil output? (questions 1–3)

**Model.** For each unit (Malaysia, regions, states), monthly:

`log(CPO per day) = month effects + Ramadan/Eid shares + smooth trend s(t) + β · ONI(6–14 months earlier) + error`

* `s(t)` is a natural spline (7 degrees of freedom over 27 years, about one knot every four years).
  It absorbs slow changes we cannot measure monthly: planted area (Sarawak's output grew 8×),
  ageing trees (Sabah), labour supply. β is identified from deviations around that trend.
* Standard errors are Newey–West (HAC, 12 lags) because monthly errors are autocorrelated.
* The 6–14 month window was chosen from the lag profile below, then tested for robustness.
"""),
        code(SETUP + "\neff = json.loads((ROOT / 'reports/effect_results.json').read_text())"),
        md("## 1. When does the effect arrive?"),
        code("""fig("fig02_lag_profile.png")
lp = pd.read_csv(RES / "oni_lag_profile.csv")
lp.loc[lp.lag.isin([0, 3, 6, 9, 11, 12, 15, 18, 24, 36]), ["lag", "est", "lo", "hi", "t"]].round(2)"""),
        md("""
The ONI has **no effect in the same months** and a clear negative effect **9–12 months later**
(strongest at lag 11). That matches oil palm biology: drought and heat stress around the time a bunch
is forming cause inflorescences to abort, and the missing bunches show up at harvest about a year later.
The small rebound at 33–36 months is consistent with a recovery after the stress.
"""),
        md("## 2. How big is it, and is it robust?"),
        code("""rob = pd.read_csv(RES / "robustness.csv")
rob[["spec", "est", "lo", "hi", "p", "n"]].round(3)"""),
        code("""m = eff["main_effect_pct_per_oni"]
Markdown(f"**Main estimate: {m['est']:.1f}% output per +1 °C ONI** (95% CI {m['lo']:.1f}% to {m['hi']:.1f}%, p = {m['p']:.4f}).")"""),
        md("""
Reading the robustness table:

* More flexible trends (9 or 12 df) give the same or a larger effect. Very smooth trends (4–5 df) halve
  it, because a near-straight line cannot follow real slow swings such as the 2020–22 labour shortage,
  leaving them in the error. 7 df is the middle ground; the honest range is about −2% to −5%.
* Dropping 2015–2017 (the biggest event) still leaves a significant −2.7%: the result is not one episode.
* **Placebo:** ONI *6–14 months in the future* has no effect (p = 0.25, and p = 0.65 alongside the real
  window). If the model were picking up a shared trend, the future would "predict" the past too.
"""),
        md("## 3. Event by event"),
        code("""fig("fig03_event_study.png")
fig("fig04_dose_response.png")
pd.read_csv(RES / "event_summary.csv").query("complete")[["event", "peak_oni", "strength", "mean_dev_pct", "gap_kt"]].round(1)"""),
        md("""
Deviation = actual output vs the trend + season norm (no El Niño term), averaged over months 6–14 after
each peak. The norm is fitted on all months, so it absorbs part of each dip: these numbers are
conservative. The two strongest-impact episodes, **2009/10 (−9.4%, ≈1.2 Mt CPO)** and
**2015/16 (−7.3%, ≈1.1 Mt)**, line up with the biggest events. 2023/24 was strong in the Pacific but
mild in Malaysia (−3.0%): Malaysian rain during that event was actually 14% above normal. The link between peak strength and the dip is
real but noisy (r ≈ −0.5 over eight events), which is why the model uses the ONI path, not just the peak.
"""),
        md("## 4. Which channel: rain or heat? And what about the oil extraction rate?"),
        code("""fig("fig06_weather_channels.png")
pd.read_csv(RES / "channels.csv")[["spec", "term", "est", "lo", "hi", "p", "adj_r2"]].round(3)"""),
        md("""
Local weather 8–10 months earlier carries the same signal: **+1 °C in maximum temperature → about
−8% output** and **+10% more rain → about +2%**. Hot and dry months go together during El Niño, so the
two cannot be separated reliably (in a joint model both lose significance), and the ONI itself remains
the strongest single predictor. A practical reading: the ONI is an earlier and cleaner warning than the
handful of weather points we can observe.
"""),
        code("""fig("fig07_oer.png")"""),
        md("""
The **oil extraction rate** moves the other way at first: in dry El Niño months fruit carries less water
and more oil (+0.13 percentage points per +1 °C ONI). About a year later OER falls (−0.11 pp at lag 14),
when stressed palms deliver smaller, poorer bunches. The OER effect is small next to the bunch-count
effect (0.1 pp on a ~20% base is about 0.5% of output).
"""),
        md("## 5. Where does it hit hardest?"),
        code("""fig("fig05_by_state.png")
pd.read_csv(RES / "by_unit.csv")[["unit", "name", "est", "lo", "hi", "p", "cpo_2021_25_mt", "dry_month_share"]].round(2)"""),
        md("""
**All 13 estimates are negative; 10 are significant at 5%.** Sabah (−5.3%) is hit hardest among the
three big regions and Sarawak least (−2.7%). Sarawak is the wettest region (only ~1% of months below
100 mm of rain), so an El Niño rarely pushes it into real water stress. Among Peninsular states the
smaller northern and western states (Kedah, Negeri Sembilan, Kelantan, Selangor) react most;
Johor and Terengganu least.
"""),
        md("""
## Answers

1. **Yes.** A +1 °C ONI anomaly sustained 6–14 months earlier cuts Malaysian CPO output by about
   **4%** (95% CI 1.7–6.5%). Strong events cost 1–1.2 Mt of CPO within a year.
2. **The channel** is heat and dryness around 8–10 months before harvest; OER briefly rises, then dips.
3. **Everywhere, unevenly:** Sabah most, Sarawak least.

Limits: monthly national data, 8 complete events, a linear model, and a trend term that is a choice
(shown above). These are associations controlled for trend, season and holidays, supported by a
placebo test and a biological mechanism, not a randomised experiment.
"""),
    ]


def nb03():
    return [
        md("""
# 03 · Does El Niño information improve forecasts? (question 4)

A finding matters for planners only if it helps **out of sample**. Here every model forecasts Malaysia's
monthly output 1–12 months ahead, re-trained at every forecast origin from Jan 2010 to Oct 2026 on
the data available at the time.

**Why not a random train/test split?** Neighbouring months share weather, trees and workers, and the
ONI changes slowly. A random split lets the model see the future around each test month and
overstates skill. A rolling origin is how the forecast would really be used.

**Information at origin T:** output up to T; ERA5 weather up to T; ONI centred up to T−1 (NOAA publishes
it with a lag); calendar of the target month (Ramadan/Eid are known years ahead).
"""),
        code(SETUP),
        md("""
| Model | Description |
|---|---|
| Same month last year | seasonal naive |
| Last year + trend | seasonal naive × trailing 12-month growth |
| Holt-Winters (ETS) | additive season, damped trend, on log output per day |
| Ridge, no weather | one ridge model per horizon: month, holidays, recent output levels and growth |
| **Ridge + El Niño & weather** | the same plus ONI over the relevant window, latest ONI, temperature and rain anomalies |
| Gradient boosting + El Niño | same features as above, non-linear |
"""),
        code("""met = pd.read_csv(RES / "forecast_metrics.csv")
tab = met[met.horizon == "h1-12"].pivot_table(index="model", columns="subset", values=["mape", "rmse_kt"]).round(2)
tab.sort_values(("mape", "all"))"""),
        code("""fig("fig08_forecast_skill.png")
met[met.horizon.isin(["h3", "h9", "h12"]) & met.model.isin(["seasonal_naive", "ridge_base", "ridge_enso"])] \\
   .pivot_table(index=["subset", "horizon"], columns="model", values="mape").round(2)"""),
        md("""
* Over all months the El Niño-aware ridge has the lowest error (**7.5%** MAPE vs 7.9% without weather,
  9.5% for "same month last year").
* The gain is concentrated **9–12 months ahead**, exactly the lag found in notebook 02, and it is large
  where it matters: in the 6–18 months after strong El Niños the error at 9 months ahead falls from
  **9.4% to 5.1%**, and at 12 months from **8.2% to 4.9%**.
* At 3 months ahead there is no gain: the bunches that will be harvested are already on the palm.
* Gradient boosting does worse than ridge. With ~200 training months per horizon, a flexible model
  overfits; the honest choice is the simple one.
"""),
        md("## Are the differences significant?"),
        code("""pd.read_csv(RES / "forecast_dm_tests.csv").round(3)"""),
        md("""
Diebold–Mariano tests (squared errors, Newey–West variance). Negative statistic = first model better.
El Niño information is significantly better than no weather at 9 months (p = 0.05 over all months;
p = 0.01 after strong events) and 12 months after strong events (p = 0.02). The ridge model beats the
seasonal-naive baseline at 3, 6 and 12 months (p < 0.05).
"""),
        code("""fig("fig09_backtest_h9.png")"""),
        md("""
The 9-month-ahead error over time. Without El Niño information the model expected a normal 2016 and
over-forecast by up to 25%; with it, the mean absolute error over Jan 2016 – Jun 2017 falls from 13% to 6%. Outside El Niño aftermaths
the two models track each other.

**Answer to question 4:** yes, adding El Niño information makes 9–12-month forecasts materially more
accurate exactly when it matters, and does no harm otherwise. For a plantation group this is the horizon
of labour planning, fertiliser budgets and forward sales.
"""),
    ]


def nb04():
    return [
        md("""
# 04 · What does the 2026 El Niño imply for 2027–2028? (question 5)

By Sep–Nov 2026 the ONI reached **+2.73 °C**, above the 2015/16 peak (+2.59) and the highest since the
index began. Two views:

* **A. Forecast** (Dec 2026 – Nov 2027): the El Niño-aware ridge from notebook 03, trained on all data,
  with 80% intervals from its own back-test errors.
* **B. Scenario** (to Dec 2028): a no-El Niño baseline × the effect from notebook 02. ONI after Oct 2026
  is unknown, so two analog paths are used: the 1997/98 and 2015/16 declines, scaled to 2026's level.
"""),
        code(SETUP + "\npj = json.loads((ROOT / 'reports/projection_results.json').read_text())"),
        code("""panel = pd.read_parquet(ROOT / "data/gold/panel_month.parquet")
my = panel[panel.unit == "MY"].set_index("date")
events = {"2009/10": ("2009-07", "2010-03"), "2015/16": ("2014-10", "2016-05"),
          "2023/24": ("2023-06", "2024-04"), "2026 (so far)": ("2026-05", "2026-11")}
pd.DataFrame({k: {"rain vs normal (%)": my.loc[a:b].precip_anom_pct.mean(),
                  "max temp vs normal (°C)": my.loc[a:b].tmax_anom_c.mean()} for k, (a, b) in events.items()}).T.round(2)"""),
        md("""
Malaysian weather during each event (production-weighted ERA5). **2026 is the hottest El Niño in the
record so far (+0.9 °C in maximum temperature) but only mildly dry (−6% rain)**, while 2023/24 was
hot *and wet*. Because heat 8–10 months before harvest carries much of the signal (notebook 02),
the 2026 heat matters even without a severe drought.
"""),
        code("""paths = pd.read_csv(RES / "oni_paths.csv", parse_dates=["date"]).set_index("date")
paths.loc["2026-08-01":"2027-12-01"].iloc[::2].round(2)"""),
        md("## A. 12-month forecast"),
        code("""f = pd.read_csv(RES / "projection_forecast_12m.csv", parse_dates=["tau"])
f.assign(**{c: f[c] / 1e6 for c in ["ridge_enso", "ridge_base", "enso_lo80", "enso_hi80"]}).round(3)"""),
        code("""x = pj["forecast_12m"]
Markdown(f"Dec 2026 – Nov 2027: **{x['enso_total_mt']:.1f} Mt** with El Niño information vs "
         f"{x['base_total_mt']:.1f} Mt without (**{x['enso_vs_base_pct']:.1f}%**). "
         f"Summing monthly 80% bands gives {x['lo80_total_mt']:.1f}–{x['hi80_total_mt']:.1f} Mt, a deliberately wide range "
         "(it assumes the monthly errors all go the same way).")"""),
        md("## B. Scenario to 2028"),
        code("""fig("fig10_projection.png")
pd.DataFrame(pj["scenario_annual"]).T.round(2)"""),
        code("""Markdown(f"Estimated 2026 output: **{pj['estimate_2026_mt']:.1f} Mt** (Jan–Nov actual + Dec forecast), "
         f"after {pj['actual_2025_mt']:.1f} Mt in 2025. The scenario puts **2027 at "
         f"{pj['scenario_annual']['2027']['central_mt']:.1f} Mt** "
         f"({pj['scenario_annual']['2027']['low_mt']:.1f}–{pj['scenario_annual']['2027']['high_mt']:.1f}), "
         f"about {abs(pj['scenario_annual']['2027']['central_vs_neutral_pct']):.0f}% below a no-El Niño year, "
         f"with the deepest month around {pd.Timestamp(pj['deepest_month']['tau']):%B %Y} "
         f"({pj['deepest_month']['pct_vs_neutral']:.0f}%). 2028 returns to normal.")"""),
        md("""
The two views agree on direction and timing (Jan–Nov 2027: 17.8 Mt forecast vs 17.3 Mt scenario).
The forecast is milder because it only sees the ONI that has already happened and is shrunk towards
normal by the ridge penalty.

**Caveats, stated plainly**

* The 2026 event is stronger than anything in the estimation sample; the scenario extrapolates a linear
  relationship. If damage accelerates in extreme droughts, 2027 could be worse than the central path.
* The baseline assumes planted area and yields stay at their 2024–2026 level.
* The scenario treats La Niña symmetrically (a slight boost in 2028); the data say little about that.
* Haze, fertiliser prices, labour and policy are outside the model.
"""),
        md("## Context: prices after strong El Niños"),
        code("""fig("fig11_price_context.png")
pd.read_csv(RES / "price_context.csv").round(1)"""),
        md("""
Twelve months after each strong El Niño peak the global palm oil price was **16–61% higher** and
Malaysian stocks were **25–37% lower**. This is descriptive: crude oil, biodiesel mandates and the
2010–11 commodity boom moved prices too. It does show that the output dip has, historically, coincided
with a tighter market.

**Answer to question 5:** expect Malaysian output to fall through 2027, bottoming around the third
quarter at roughly 10% below normal, for about **7% less CPO over 2027 (≈1.4 Mt)**, recovering in 2028.
"""),
    ]


def build():
    NB.mkdir(exist_ok=True)
    books = {"01_data_pipeline": nb01(), "02_el_nino_effect": nb02(),
             "03_forecasting": nb03(), "04_projection_2027": nb04()}
    ep = ExecutePreprocessor(timeout=900, kernel_name="python3")
    for name, cells in books.items():
        nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3",
                                                                       "display_name": "Python 3"}})
        ep.preprocess(nb, {"metadata": {"path": str(NB)}})
        nbf.write(nb, NB / f"{name}.ipynb")
        print("notebook", name)


if __name__ == "__main__":
    build()
