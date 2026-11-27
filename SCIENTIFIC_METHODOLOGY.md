# Scientific Methodology

## Systems

KARN contains two independent operational/research paths:

1. **Nowcasting (Primary: Deterministic Causal Detector; Secondary: Exploratory CNN-LSTM):**
   - Primary (`ml/nowcasting.py`, `ml/live_nowcast.py`): causal 15s median smoothing, 900s trailing 20th-percentile background (excluding current and future samples), 30s persistence trigger, 30s recovery rule, and 300s SoLEXS–HEL1OS temporal association.
   - Secondary (`ml/models_v3.py`): exploratory binary Quiet/Flare CNN-LSTM over 21 causal features (`closed='left'`) and 30-step windows.
2. **Forecasting (Ridge Regression, 120s Ahead):**
   - `ml/forecast_inference.py` validates 600 strictly increasing observations (max timestamp gap `2s`, finite `solexs_flux` in counts/s) and predicts SoLEXS count rate 120s ahead.

The pipelines do not share model artifacts or predictions.

## Data and Preprocessing

- **Paired FITS telemetry:** `2026-07-30` (`43,191` rows) and `2026-08-01` (`43,187` rows), synchronized at 1s cadence (`86,378` rows). Official NOAA/NCEI catalog overlaps yield `3` C-class and `1` M-class **events** (`0` X-class events); per-second label rows in `aditya_labels.csv` are `{Quiet: 80,433 seconds (rows), C: 1,924 seconds (rows), M: 4,021 seconds (rows), X: 0 seconds (rows)}`.
- **SoLEXS-only archive (`SoLEXS_dataset.parquet`):** `25` days (`2025-09-01` to `2025-10-03`, `2,160,000` rows) used for date-disjoint local Ridge forecasting sanity backtests (`ml/backtest_forecast.py`).
- **Leakage controls:** Rolling features use `closed='left'`; chronological window splits enforce a 29-row purge with zero raw-window overlap; replay resets state across partition boundaries.

## Evaluation Policy

- Deterministic causal nowcasting reports event counts and replay state transitions without unsupported precision/recall claims against non-instrument-specific GOES catalogs.
- The exploratory neural classifier is not claimed as production-ready; its archived pre-official FP diagnostic (`22,097` FP Quiet windows, precision `0.039177`, `0` validation flare examples) is preserved in `results/legacy/`.
- Forecasting separates inherited Colab metrics (`metadata.json`, not reproducible locally) from locally computed backtest metrics (`results/forecast_backtest.json`).
