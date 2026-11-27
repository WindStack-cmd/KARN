# KARN — One-Page Project Summary

## Problem
Solar flares disrupt satellite operations, HF communications, and space weather forecasting. Building reliable flare monitoring on **Aditya-L1** (**SoLEXS** soft X-ray + **HEL1OS** hard X-ray) requires strict causal processing (zero future-data leakage), honest handling of scarce labeled flares, and clear separation between **nowcasting** (detecting an active event at `T = 0s`) and **forecasting** (predicting future count rate at `T + 120s`).

## Verified Data Inventory
- **Paired SoLEXS + HEL1OS FITS (`2026-07-30`, `2026-08-01`):** `2` days, `86,378` synchronized 1s rows (`21` causal features using `closed='left'`).
- **Official NOAA/NCEI 2026 Catalog Overlaps:** `3` C-class, `1` M-class, `0` X-class **events** (`aditya_labels.csv` per-second counts: `80,433` Quiet, `1,924` C, `4,021` M, `0` X `seconds (rows)`).
- **SoLEXS-only Explorer Parquet (`2025-09-01`..`2025-10-03`):** `25` days, `2,160,000` 1s `COUNTS` rows (used for date-disjoint local forecast backtesting).
- **Not in repo:** Fermi data (none present) and Colab Ridge raw `2026-05-08..10` training files.

## Two Independent Engines
1. **Engine 1 — Primary Causal Nowcasting (`ml/nowcasting.py`, `ml/live_nowcast.py`):**
   - Independent SoLEXS and HEL1OS causal state machines: 15s median smoothing, 900s trailing 20th-percentile background (excluding current/future samples), 30s persistence trigger, 30s recovery, 300s cross-instrument association.
   - Interactive Historical Replay API (`/api/nowcast/*`) + one-click flare demo (`11.46s` end-to-end).
   - Secondary **Exploratory CNN-LSTM Classifier** (`KarnMultiTaskEngine`): preserved for research comparison only.
2. **Engine 2 — 120s-Ahead Forecasting (`ml/forecast_inference.py`, Ridge Regression):**
   - Validates 600 strictly increasing 1s observations (`max gap <= 2s`, finite `solexs_flux` in `counts/s`) and predicts SoLEXS count rate `120s` ahead (`/api/forecast/*`).

## Verified Results
- **Causal Nowcasting:** `16` master events (`3` SoLEXS on `2026-08-01`, `13` HEL1OS on `2026-07-30`, `0` `BOTH` because the two channels never co-triggered within `300s`).
- **Forecasting (Local Sanity Backtest, `results/forecast_backtest.json`):**
  - *25-day SoLEXS Parquet (`1,962,294` windows):* Ridge `MAE 6.62 / RMSE 19.52 / R² 0.9101` vs. Persistence `7.84 / 20.56 / 0.9003` (Quiet: `4.67 vs 5.77`; Flare-active: `25.78 vs 28.19`).
  - *Paired FITS days (`84,221` windows):* Ridge beats Persistence on quiet windows (`MAE 3.90 vs 4.88`), while Persistence is lower-error on sharp flare-active segments (`MAE 26.15 vs 43.17`).
  - *Inherited Colab Handoff (`2026-05-10`, not reproducible locally):* Ridge `R² 0.9753` vs. Persistence `0.9673`.
- **Verification Suite:** `scripts/preflight_check.py` (`10/10` checks PASS), `pytest -q` (`14` passed), `ml/validate_pipeline.py` (PASS), `npm run lint` & `npm run build` (0 errors).

## Honest Limitations & Future Work
- Only `2` paired FITS days exist (`0` validation flare windows), blocking threshold calibration and DL generalization (archived exploratory binary test had `3.92%` precision and `22,097` FP windows).
- **Next:** Acquire multi-date paired SoLEXS+HEL1OS FITS from PRADAN/ISSDC with C/M/X coverage, rebuild supervised splits with positive validation flares, and retrain forecasting/nowcasting models in one unified local pipeline.
