# Findings: El Niño and Malaysian palm oil

_All figures come from `run_all.py` (see `reports/*_results.json` and `data/gold/results/`).
Data: MPOB monthly production by state, Jan 2000 – Nov 2026; NOAA ONI; ERA5 weather; IMF price._

## The answer in one paragraph

El Niño cuts Malaysian palm oil output, with a delay of about a year. A +1 °C ONI anomaly sustained
6–14 months earlier lowers crude palm oil (CPO) output by **about 4%** (95% CI 1.7–6.5%). The two
biggest past episodes cost roughly **1.1–1.2 Mt of CPO** each within the following year. Adding El
Niño information to a forecasting model cuts the 9–12-month-ahead error after strong events from
about 8–9% to about 5%. The 2026 event is the strongest on record (ONI +2.73 in Sep–Nov), so the
central scenario is **about 7% less CPO in 2027 (18.8 Mt, range 17.9–19.6 Mt)**, deepest around
September 2027, with a recovery in 2028.

## 1. Effect, timing and size

| | Estimate |
|---|---|
| Effect per +1 °C ONI (mean ONI 6–14 months earlier) | **−4.1%** (95% CI −6.5 to −1.7; p < 0.001) |
| Lag with the largest single-month effect | 11 months (−3.9%, t = −4.2) |
| Same-month effect | none (−0.1%) |
| Placebo: future ONI | +1.5% (p = 0.25); −0.7% (p = 0.65) with the real window in the model |
| Without 2015–2017 | −2.7% (p = 0.04) |
| Trend flexibility 4 → 12 df | −2.2% to −4.7% |

Events (output vs trend + season, months 6–14 after the ONI peak; conservative):

| Event | Peak ONI | Output vs normal | CPO gap |
|---|---:|---:|---:|
| 2009/10 | +1.50 | −9.4% | −1.18 Mt |
| 2015/16 | +2.59 | −7.3% | −1.08 Mt |
| 2023/24 | +1.99 | −3.0% | −0.37 Mt |
| 2018/19 | +1.05 | −3.9% | −0.50 Mt |

2023/24 was mild in Malaysia because local rain was 14% above normal during the event.

## 2. Channel

* Maximum temperature 8 months earlier: **−8.4% output per +1 °C** (t = −5.2).
* Rain 9 months earlier: **+2.2% output per +10% rain** (t = +6.2).
* Heat and dryness co-move during El Niño and cannot be separated reliably; the ONI itself is the
  strongest and earliest single signal.
* Oil extraction rate: **+0.13 pp** in the same month (drier fruit), **−0.11 pp** 14 months later.
  Small next to the bunch-count effect.

## 3. Where

All 13 units negative, 10 significant at 5%. Sabah −5.3%, Peninsular −4.1%, Sarawak −2.7% (the
wettest region: ~1% of months under 100 mm). Most sensitive states: Kedah (−8.9%), Negeri Sembilan
(−6.4%), Kelantan (−6.0%); least: Terengganu (−2.0%), Johor (−2.7%).

## 4. Forecasting (rolling origin, Jan 2010 – Oct 2026)

| Model | MAPE, all months | MAPE, 6–18 m after strong El Niños |
|---|---:|---:|
| Same month last year | 9.5% | 11.0% |
| Holt-Winters (ETS) | 10.1% | 9.1% |
| Gradient boosting + El Niño | 9.4% | 10.5% |
| Ridge, no weather | 7.9% | 8.8% |
| **Ridge + El Niño & weather** | **7.5%** | **6.6%** |

At 9 months ahead after strong events: 9.4% → **5.1%** (Diebold–Mariano p = 0.01); at 12 months:
8.2% → **4.9%** (p = 0.02). No gain at 3 months, as the biology predicts.

## 5. Outlook

| | Mt CPO |
|---|---:|
| 2025 actual | 20.28 |
| 2026 estimate (Jan–Nov actual + Dec forecast) | 20.52 |
| Dec 2026 – Nov 2027, forecast with El Niño info | 19.56 (vs 20.34 without, −3.9%) |
| 2027 scenario, central | **18.77** (17.93–19.61), −7.1% vs no El Niño |
| 2028 scenario, central | 20.32 (recovery) |

2026 is the hottest El Niño in the record so far in Malaysia (+0.9 °C maximum temperature) but only
mildly dry (−6% rain). Historically, 12 months after strong peaks the global palm oil price was 16–61%
higher and Malaysian stocks 25–37% lower (descriptive).

## Limits

Monthly national/state statistics (not estate data); 8 complete El Niño events; a linear effect
extrapolated to a record event; a spline trend whose flexibility changes the size (not the sign) of the
effect; no planted-area, age, fertiliser or labour data. The evidence is observational, supported by a
placebo test, consistent timing across states, a forecast test and a known biological mechanism.
