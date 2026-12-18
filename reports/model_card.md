# Model card

## 1. El Niño effect model (`src/effect_model.py`)

* **Purpose:** estimate how much and when El Niño changes Malaysian CPO output.
* **Form:** OLS per unit, `log(CPO per day) ~ month + Ramadan share + Eid share + natural spline(t, 7 df) + mean ONI(t−14 … t−6)`.
* **Data:** Jan 2000 – Nov 2026 (323 months), 13 units (Malaysia, Peninsular, 11 states/groups).
* **Inference:** Newey–West HAC, 12 lags.
* **Checks:** lag profile 0–36 months; trend 4–12 df; COVID labour dummy; later ONI windows; drop
  2015–17; since 2008; placebo with future ONI; per-state estimates; weather-channel models; OER.
* **Main result:** −4.1% per +1 °C ONI (95% CI −6.5 to −1.7).
* **Known weaknesses:** effect size depends on trend flexibility (−2.2% to −4.7%); linear in ONI;
  production is recorded by mill location, not estate; weather is 17 ERA5 grid points.

## 2. Forecast model (`src/forecast.py`)

* **Purpose:** forecast Malaysia's monthly CPO output 1–12 months ahead.
* **Chosen model:** `ridge_enso`, a direct ridge regression per horizon (StandardScaler + RidgeCV,
  α chosen by generalised cross-validation from 10⁻³…10³).
* **Features at origin T:** target month dummies; Ramadan/Eid shares of the target month; output in
  the same month last year; mean log output over the last 12 and 3 months; trailing 12-month growth;
  ONI over the part of the 6–14-month window already observed; latest ONI; 12-month mean ONI;
  national temperature and rain anomalies over the observed window and the last 3 months.
* **Information discipline:** ONI used up to T−1 (publication lag); output and ERA5 weather up to T;
  calendar known in advance.
* **Evaluation:** expanding-window rolling origin, origins Jan 2010 – Oct 2026, re-trained monthly
  (GBM quarterly). 2,358 forecasts per model.
* **Performance:** MAPE 7.5% (all), 6.6% after strong El Niños; best of six models. See `reports/findings.md`.
* **Not suitable for:** state-level or estate-level planning without re-fitting; horizons beyond 12 months.
* **Intervals:** empirical 10th/90th percentiles of back-test errors per horizon.

## 3. Scenario (`src/projection.py`)

* No-El Niño baseline = mean output per day by calendar month over Dec 2023 – Nov 2026, with that
  period's El Niño effect removed and holiday effects re-applied.
* Effect = model 1's β × mean ONI 6–14 months earlier along two ONI analog paths (1997/98, 2015/16
  declines scaled to the 2026 Sep–Nov value; scaling applied only while the analog is warm).
* Range = both paths × the 95% CI of β.
* **Extrapolation warning:** the 2026 event exceeds every event in the estimation sample.

## Reproducibility

`python run_all.py` rebuilds everything from `data/raw/` (raw file SHA-256 in `data/bronze/_manifest.json`).
Library versions are pinned in `requirements.txt`. Models are deterministic (GBM `random_state=0`).
