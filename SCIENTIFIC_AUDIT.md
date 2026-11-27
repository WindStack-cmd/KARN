# KARN Scientific and Technical Audit

## Scope

This audit covers raw and processed telemetry, official NOAA/NCEI labels, causal feature engineering, training windows, exploratory classifier checkpoints, Ridge forecasting handoff, API inference, and the React dashboard.

## Current Architecture

### Primary Nowcasting (Causal Detector + Replay)
Paired SoLEXS and HEL1OS FITS observations (`2026-07-30` and `2026-08-01`, `86,378` rows) are synchronized into `aditya_synced_timeline.csv`. `ml/nowcasting.py` and `ml/live_nowcast.py` run independent causal 15s median smoothing and 900s trailing 20th-percentile baselines (excluding current/future samples), producing `3` SoLEXS, `13` HEL1OS, and `16` master events (`0` `BOTH`).

### Exploratory Neural Classifier
`KarnMultiTaskEngine` (`ml/models_v3.py`) consumes `(batch, 30, 21)` causal windows. Because only two paired days exist (`3` C, `1` M, `0` X official overlaps) and the validation slice contains `0` flare windows, supervised DL generalization and threshold calibration remain blocked. Legacy pre-official evaluations are archived under `results/legacy/`.

### Forecasting (Ridge Regression)
`models/forecast/ridge_model.pkl` consumes `(1, 600)` raw SoLEXS `COUNTS` (`solexs_flux`, counts/s) and predicts 120s ahead. The Phase 1 audit identified and fixed a mismatch where `solexs_rate` (first derivative) was previously supplied instead of `solexs_flux` (`COUNTS`).

## Evidence-Backed Findings

| Area | Finding | Evidence | Status |
|---|---|---|---|
| Forecast input bug | Model trained on `COUNTS` (`solexs_flux`), previously fed `solexs_rate` (`diff`) | `colab/KARN_Ridge_Backend_Handoff/metadata.json`, `ml/read_fits.py`, `ml/feature_engineering.py` | **Fixed in Phase 1** (`solexs_flux`) |
| Label/artifact mismatch | Official NOAA/NCEI catalog gives `3 C, 1 M, 0 X`; legacy tensors/reports had superseded `noaa_flare_catalog.csv` | `results/real_data_availability_report.md`, `aditya_labels.csv` | **Archived legacy reports to `results/legacy/`** |
| Classifier specificity | Archived binary test had `22,097` FP Quiet windows (precision `0.039177`) | `results/legacy/diagnostics/temporal_false_positive_analysis.md` | **Documented as exploratory only** |
| Data inventory | `2` paired FITS days (`86,378` rows); `25` SoLEXS-only parquet days (`2.16M` rows); `0` Fermi files | `docs/MODEL_PROVENANCE.md` | **Audited and documented** |
| Environment & ports | Frontend defaulted to `8000` while docs ran `8001`; baseline pickles used sklearn `1.9.0` | `frontend/.env`, `requirements.txt` | **Fixed in Phase 2** |
