# KARN — One-Page Project Summary

## Problem
Solar flare monitoring on **Aditya-L1** (**SoLEXS** soft X-ray + **HEL1OS** hard X-ray) requires strictly causal signal processing (zero future-data leakage), separation between **nowcasting** (`T = 0s` event detection) and **forecasting** (`T + 120s` flux / flare-onset prediction), and honest statistical evaluation under scarce labeled flares.

## Verified Data Inventory
- **Paired SoLEXS + HEL1OS FITS (`2026-07-30`, `2026-08-01`):** `2` days, `86,378` synchronized 1s rows (`21` causal features `closed='left'`; `3` C, `1` M, `0` X official usable NOAA events + `1` missing-`end_time` C2.0; `80,433` Quiet, `1,924` C, `4,021` M, `0` X `seconds (rows)`).
- **SoLEXS-only Explorer Parquet (`2025-09-01`..`2025-10-03`):** `25` dates, `2,160,000` 1s `COUNTS` rows, split chronologically (`17` train / `4` val / `4` test) for ML experiments and evaluated in full (`34,564` observed minutes) against `data/official/noaa_ncei_goes_flare_report_2025.csv` (`237` official 2025 events: `210` C, `24` M, `3` B, `0` X).
- **Not in repo:** Fermi data (not used — future work), HMI/SHARP magnetograms, and Colab `2026-05-08..10` raw ZIPs (stored externally in `Downloads`).

## Deployed System (`main`, Unchanged) & Isolated Research Additions
1. **Engine 1 — Primary Causal Nowcasting (`ml/nowcasting.py`, `ml/live_nowcast.py`, UNCHANGED):**
   - 15s causal median smoothing, 900s trailing 20th-percentile background, 30s trigger/recovery, 300s cross-instrument match.
   - **Independent 25-day Parquet benchmark (`results/experiments/nowcast_event_eval.json`):** `98.45%` minute-level precision (`FAR 0.0155 [0.0049, 0.0300]`, `TSS 0.2410 [0.2073, 0.2808]`, `HSS 0.3589 [0.3145, 0.4106]`); **`83/139` (`59.71%`, Wilson 95% CI `[51.4%, 67.5%]`)** covered official events including **`13/13` (`100.0%`, CI `[77.2%, 100.0%]`) M-class** and **`70/126` (`55.6%`, CI `[46.8%, 63.9%]`) C-class**, `+6.0s` median peak lag (`0` X events); `1` of `82` detected events had no NOAA match. Minute-level recall (`POD 0.2415`) is low because the detector flags the conspicuous peak core rather than decay tails. Paired 2026 days (`2026-07-30`, `08-01`) are in-sample dev days (`NOT INDEPENDENT`), and HEL1OS was evaluated only there (`FAR 0.8613`, `1/5` event hits, `9` unmatched triggers).
2. **Engine 2 — 120s Count-Rate Forecasting (`ml/forecast_inference.py`, Ridge Default Preserved):**
   - Default Ridge (`models/forecast/ridge_model.pkl`) achieves `MAE 6.62 / R² 0.9101` on 25d Parquet and `3.90` quiet MAE on Paired FITS (`26.15` vs `43.17` Persistence advantage on sharp Paired FITS flares).
   - **Phase 1 Forecast v2 (`results/experiments/forecast_v2.json`):** `ridge_log1p` reduced overall MAE on both test sets (`11.42` vs `11.99`; `7.75` vs `10.85`), and `hgb_eng_logdelta` cut Paired FITS onset MAE (`26.61` vs `39.18`), **but promotion criteria were not met (baseline Ridge retained)** (`26.57` vs `26.15` Persistence on Paired FITS flare-active; val winner `ridge_eng_logdelta` worsened overall test MAE `12.17` vs `11.99`).
3. **Research Additions (Read-Only Research Tab in UI):**
   - **Phase 2 Probabilistic 120s Flare-ONSET (`results/experiments/onset_forecast.json`, Gate B PASSED):** **Headline `quiet_now_only` (pre-onset quiet, `0.67%` base rate, `20` episodes):** `LogReg` `TSS 0.8064 [0.6613, 0.9447]` (`FAR 0.8575`), `HGB` `TSS 0.7866 [0.6682, 0.9075]` (`FAR 0.8495`, `BSS +0.1571`) vs `Persistence 0.0000`. **Secondary `all_windows`:** `LogReg TSS 0.9202`, `HGB 0.8924` (`BSS +0.6379`, includes ongoing flares where Persistence scores `0.7314`; `FAR ~58-60%`).
   - **Phase 4 PRELIMINARY SoLEXS-to-GOES Calibration (`147` B/C/M events, `n_X = 0`):** Majority baseline (`always-C`) is **`88.4%`** all / **`80.4%`** holdout. Holdout (`n=46`): OLS `86.96%` (`C 37/37`, `M 3/9 = 33.3%`), Huber `100.0%` (`C 37/37`, `M 9/9 = 100.0%`, `MAE_log10 = 0.0296`). LOOCV (`n=147`): OLS `95.92%` (`B 0/3`, `C 129/130`, `M 12/14`), Huber `96.60%` (`B 1/3`, `C 128/130`, `M 13/14`). Strictly PRELIMINARY; never extrapolate to X-class.

## What Remains Unvalidated
- **X-class flares (`0` observed)**, universal `"all-class"` claims, `24h` magnetic-field flare forecasting, and live PRADAN/ISSDC telemetry streaming.
