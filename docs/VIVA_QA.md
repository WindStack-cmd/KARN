# KARN Viva & Invigilator Q&A

Concise, evidence-backed answers grounded strictly in repository files.

### 1. What data sources and amounts are actually in this repository?
- **Paired Aditya-L1 SoLEXS + HEL1OS FITS (`data/raw/day_20260730/`, `day_20260801/`):** `2` days (`86,378` synchronized 1s rows: `43,191` + `43,187`).
- **Official NOAA/NCEI 2026 Flare Report (`data/official/noaa_ncei_goes_flare_report_2026.csv`):** Overlaps `3` C-class (`C1.0`, `C1.9`, `C2.5`), `1` M-class (`M1.9`), and `0` X-class **events** across those 2 paired days (`aditya_labels.csv` per-second tokens: `80,433` Quiet, `1,924` C, `4,021` M, `0` X `seconds (rows)`).
- **SoLEXS-only Explorer Parquet (`data/raw/solexs_explorer/SoLEXS_dataset.parquet`):** `25` dates (`2025-09-01` to `2025-10-03`, `2,160,000` rows, `COUNTS` only).
- **Legacy GOES + DONKI (`goes_flux_combined.csv`, `donki_flare_catalog.csv`):** Used only by legacy `ml/karn_lstm_v2.pth` (no saved metrics, not used by active API).

### 2. What leakage safeguards are enforced?
- Rolling mean/std features in `ml/feature_engineering.py` use `closed='left'` (strictly prior samples).
- Windowed splits in `ml/dataset_v3.py` enforce a `29`-row chronological purge with `0` raw-window overlap across train/val/test.
- In `ml/live_nowcast.py`, the 900s 20th-percentile background is computed *before* appending the current smoothed value, excluding current and future observations, and detector state resets across partition boundaries.

### 3. Why is the deterministic causal nowcaster primary instead of the CNN-LSTM classifier?
Because `2` paired days (`3` C, `1` M, `0` X official events) are insufficient for supervised deep-learning generalization, whereas the deterministic causal detector (`ml/nowcasting.py`, `ml/live_nowcast.py`) requires no flare-label training and operates causally with transparent physical thresholds.

### 4. Why is the exploratory classifier's flare precision only ~3.92%?
In the archived temporal binary experiment (`results/legacy/eval_results/temporal_binary_eval_metrics.json`), `21:1` inverse-frequency class weighting penalized missed flares ~41× more than false alarms, producing `22,097` false-positive Quiet windows (`0.039177` precision, `0.4880` accuracy). Further analysis (`results/legacy/diagnostics/temporal_false_positive_analysis.md`) showed Quiet false positives shared a low-SoLEXS-flux regime with the test positives.

### 5. Why does the validation split have 0 flare examples?
On `2026-07-30`, the `M1.9` flare occurred in the first 85% of the day (`train`), leaving the trailing 15% (`val`, `6,441` windows from `22:12:31` to `23:59:51`) completely Quiet. Because `2026-08-01` was held out as `test`, no positive validation period was available for threshold calibration.

### 6. Why did you archive old evaluation files to `results/legacy/`?
Those files depended on a superseded 2-row hand-shaped catalog (`data/raw/noaa_flare_catalog.csv`) that listed an unverified `2026-08-01` X-flare (`901` windows). When audited against `data/official/noaa_ncei_goes_flare_report_2026.csv`, there are `0` X-class events on `2026-08-01`, so we archived the legacy reports rather than deleting them or presenting stale X-recall claims.

### 7. Why use Ridge Regression instead of an LSTM for 120s forecasting?
The Colab handoff (`models/forecast/ridge_model.pkl`) is a lightweight, deterministic `(1, 600)` autoregressive linear model over raw `COUNTS`, achieving `R² = 0.9101` (`MAE 6.62 counts/s`) across `1.96M` local Parquet windows. Training a new deep LSTM without the original Colab training dataset or multi-date paired coverage is not scientifically justified.

### 8. Why does Persistence beat Ridge on sharp flare-active segments of the paired FITS days?
`results/forecast_backtest.json` shows Ridge beats Persistence on quiet windows (`MAE 4.67 vs 5.77` on Parquet; `3.90 vs 4.88` on paired FITS) and overall on the 25-day Parquet (`6.62 vs 7.84`), because it tracks flare decay smoothly. However, on sharp impulsive rises (`results/forecast_backtest_flare.png` and paired FITS flare-active `MAE 43.17 vs 26.15`), a linear lag filter on `COUNTS` lags by ~120s and can overshoot right after peak.

### 9. Why does local backtest R² (`0.9101`) differ from Colab R² (`0.9753`)?
Colab `R² = 0.9753` (`metadata.json`) was computed on `2026-05-10` (inherited, not reproducible locally because `2026-05-08..10` raw data is absent). Our local sanity backtest evaluates `1,962,294` windows across `25` different dates (`2025-09-01` to `2025-10-03`, date-disjoint) and `84,221` windows on `2026-07-30`/`08-01`, which naturally have different flare amplitudes and variance.

### 10. What was the `solexs_rate` vs `solexs_flux` bug you fixed?
`metadata.json` states `ridge_model.pkl` was trained on `COUNTS` (`counts/s`), stored in `solexs_flux`. Previously, the API/UI fed `solexs_rate` (the first derivative `diff(solexs_flux)` centered near `0`), collapsing predictions to `~1.46` (near the intercept `1.59`). Switching to `solexs_flux` restored physically valid predictions (`7.91 counts/s` on latest quiet window; `896.81 counts/s` on flare window).

### 11. Why is `both = 0` in `nowcasting_summary.json`?
All `13` HEL1OS triggers occurred on `2026-07-30` (where SoLEXS rose gradually to max smoothed ratio `2.98 < 3.0` threshold), and all `3` SoLEXS triggers occurred on `2026-08-01` (where HEL1OS 15s-median stayed `0.0`). Thus the two instruments never co-triggered within `300s`.

### 12. Did you use Fermi data? (Why is Fermi not included?)
**No.** A full search of working files, `colab/`, notebooks, git history, Desktop, Documents, and Downloads found zero Fermi (GBM/LAT) data, scripts, or checkpoints. It is explicitly listed under *"Not included in this repository"* and *"Not claimed"* in `docs/MODEL_PROVENANCE.md`.

### 13. What happens if a client sends bad input to `/api/forecast/prediction`?
`ml/forecast_inference.py` (`validate_input`) returns HTTP `422` for: row count != `600`, missing `timestamp` or `solexs_flux` (including `solexs_rate`-only payloads), non-datetime/duplicate/decreasing timestamps, gaps `> 2s`, and `NaN`/`Inf` values. If `ridge_model.pkl` is missing, `/api/forecast/status` returns `model_available: false` and `/api/forecast/prediction` returns HTTP `503`.

### 14. Why does loading `ridge_model.pkl` emit an `InconsistentVersionWarning`?
`ridge_model.pkl` was pickled in `scikit-learn 1.6.1`, while `.venv` pins `1.9.0` so all 6 `models/baseline_*.pkl` artifacts (`ml/validate_pipeline.py`) run without `LogisticRegression.multi_class` errors. We verified `ridge_model.pkl` produces identical output (`7.905866010881844`) under both versions.

### 15. Is `SoLEXS_dataset.parquet` used for nowcasting or classifier training?
No. It contains SoLEXS `COUNTS` only (no HEL1OS), so it cannot feed the dual-instrument 21-feature classifier or dual-channel causal nowcaster. It is used solely for the date-disjoint local Ridge forecasting sanity backtest (`ml/backtest_forecast.py`).

### 16. How does the "Jump to real flare event" demo button work without cheating?
It calls `POST /api/nowcast/replay/reset?start_index=15629` (`2026-07-30 16:20:30 UTC`) and `POST /api/nowcast/replay/advance?steps=955` to warm up the real 900s causal background, then auto-replays `60` real observations per `700ms` through the `16:36:54` trigger and recovery in ~`11.5s`. Zero detector thresholds or future peeks are altered.

### 17. What happened to your earlier GOES model (`ml/karn_lstm_v2.pth`)? Is it used in the app?
It is a **legacy prototype** (`ml/train_v2.py` + `ml/dataset_v2.py`) trained on 7 days of GOES-18 flux (`goes_flux_combined.csv`) plus `full_catalog_v2.csv` (`2,183` rows = `1,544` M, `300` Q, `254` C, `85` X), where `dataset_v2.py` synthesized Gaussian flare curves whenever real GOES coverage was absent. It has no saved metrics JSON, is **retired**, and is **not** loaded by `ml/main.py` or the frontend. An even earlier `ml/train_cnn.py` (`1787dde`) produced `baseline_cnn.pth` locally, which was never committed and is not on disk.

### 18. Why does the Replay UI say "HISTORICAL REPLAY" instead of "LIVE"?
There is no live PRADAN/ISSDC Aditya-L1 streaming endpoint or credential in the repository. Labeling it **Historical Replay** ensures scientific transparency.

### 19. How do you distinguish row counts from event counts?
Event counts (`3` C, `1` M, `0` X) count distinct solar flares overlapping our FITS coverage; per-second label counts (`80,433` Quiet, `1,924` C, `4,021` M, `0` X `seconds (rows)`) count individual 1-second timestamps between flare start and peak.

### 20. What is the concrete future work required to make ML classification production-ready?
1) Acquire multi-week paired SoLEXS+HEL1OS Level-1 FITS observations from PRADAN/ISSDC spanning Quiet, C, M, and X flares; 2) Rebuild supervised tensors from `aditya_labels.csv` with a flare-positive validation split; 3) Calibrate thresholds strictly on validation; 4) Evaluate event-level precision/recall and retrain forecasting models in one unified, locally reproducible pipeline.
