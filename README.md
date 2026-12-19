# Basel III / IFRS 9 Credit Risk & ECL Engine

An institutional-grade **Probability of Default (PD)**, **Exposure at Default (EAD)**, **Loss Given Default (LGD)**, **IFRS 9 Staging**, and **Macroeconomic Stress Testing** engine built on the LendingClub dataset (`2012–2018`) with strict anti-leakage controls and an interactive **Streamlit + Plotly** executive dashboard.

## Architecture & Pipeline

1. **Phase 1 — DuckDB Ingestion, Anti-Leakage & OOT Split** (`sql/01_clean_and_split.sql`, `src/01_run_phase1.py`)
   - Streams `data/raw/accepted_2007_to_2018Q4.csv` via DuckDB without loading the raw CSV into pandas memory.
   - Filters to matured outcomes (`Fully Paid`, `Charged Off`, `Default`, `Late (31-120 days)`) and drops censored loans (`Current`, `In Grace Period`, `Late (16-30 days)`).
   - Separates Day-1 origination PD features (`pd_dataset`) from internal grades (`grade`, `sub_grade`, `int_rate`) and post-default recovery fields (`ecl_targets`).
   - Applies strict Out-of-Time splits: `train` (`2012–2016`), `val` (`2017`), `oot` (`2018`).

2. **Phase 2 — PD Modeling, WoE/IV & Validation** (`src/woe_binner.py`, `src/pd_metrics.py`, `src/02_run_phase2.py`)
   - Bins Day-1 features on `train` only and selects `29 / 63` features with `IV >= 0.02`.
   - **Champion**: `WoE + Logistic Regression` (`OOT AUC: 0.6720`, `Gini: 0.3440`, `KS: 0.2503`, `PSI: 0.0176`).
   - **Challenger**: `LightGBM` (`OOT AUC: 0.6980`, `Gini: 0.3960`, `KS: 0.2854`, `PSI: 0.0113`).

3. **Phase 3 — IFRS 9 ECL, PiT Calibration & Stress Testing** (`src/03_run_phase3_ecl.py`)
   - Logit-intercept Point-in-Time (`PiT`) PD calibration (`offset = +0.326754`) aligning OOT mean PD to `25.33%` while preserving `ROC-AUC = 0.6980`.
   - Leak-free conservative LGD & CCF estimates from `train/val` (`2012–2017`) segmented by `(grade, term)`.
   - IFRS 9 Staging (`Stage 1` 12m ECL `<15%`, `Stage 2` SICR `15–50%`, `Stage 3` Impaired `>=50%`) and 3-scenario macro stress testing (`Baseline`: `$207.2M`, `Mild`: `$272.1M`, `Severe`: `$346.8M`, `Probability-Weighted`: `$250.8M`).

4. **Interactive Dashboard** (`app.py`)
   - Portfolio & IFRS 9 Staging (including the 10-decile IFRS 9 "Cliff Effect"), Live Macro Stress Simulator, and Model Validation / IV Feature Drivers.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

*(To regenerate the full DuckDB & Parquet pipeline from scratch, place `accepted_2007_to_2018Q4.csv` in `data/raw/` and run `src/01_run_phase1.py`, `src/02_run_phase2.py`, and `src/03_run_phase3_ecl.py`.)*

## Deploy Live (Access on Any Phone or Laptop)

1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io/), sign in with GitHub, click **Create app**, select this repo (`main` branch, `app.py`), and click **Deploy**.
3. Open the generated `https://*.streamlit.app` URL from any mobile phone or laptop browser.
