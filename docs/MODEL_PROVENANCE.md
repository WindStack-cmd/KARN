# Model Provenance Audit

This document records the verifiable provenance of every model, data source, and evaluation artifact present on branch `experiment/max-improvements`, grounded strictly in source scripts, saved metadata, disk artifacts, and git history.

---

## 1. Project Evolution

1. **Early GOES / DONKI Prototype (`ml/karn_lstm_v2.pth`, `ml/train_cnn.py`):**
   - `ml/train_cnn.py` (commit `1787dde`, `2026-07-28`) trained `FlareBaselineCNN` locally (`baseline_cnn.pth`, never committed and not on disk).
   - `ml/karn_lstm_v2.pth` (commit `79cb170`, `2026-08-01`) trained `FlareRecurrentLSTM` on `goes_flux_combined.csv` + `full_catalog_v2.csv` via `ml/dataset_v2.py` (synthesizes Gaussian flare curves where real GOES flux is absent). Retired, no saved metrics, not used by active API.
2. **Real Aditya-L1 SoLEXS + HEL1OS Pipeline:**
   - Synchronized paired Level-1 FITS observations (`day_20260730` and `day_20260801`, `86,378` rows) with `21` causal features (`closed='left'`) and official NOAA/NCEI 2026 overlaps. Exploratory CNN-LSTM (`karn_binary_flare_temporal_experiment.pt`) frozen due to `2` paired days (`0` validation flares).
3. **Verified Default Production Pipeline on `main` (Preserved Untouched):**
   - **Primary Nowcasting (`T = 0s`):** Deterministic causal SoLEXS/HEL1OS detector and Historical Replay (`ml/nowcasting.py`, `ml/live_nowcast.py`).
   - **Forecasting (`T + 120s`):** Colab-handoff Ridge Regression (`models/forecast/ridge_model.pkl`) over `600s` raw `COUNTS` (`solexs_flux`).
4. **Isolated Research Experiments (`experiment/max-improvements`):**
   - `ml/exp_forecast_v2.py`: Count-rate regression v2 (`models/forecast_v2/{ridge_log1p.pkl, ridge_eng_logdelta.pkl, hgb_eng_logdelta.pkl, mlp_eng_logdelta.pt}`). Promotion criteria not met -> NOT wired into deployed API.
   - `ml/exp_onset_forecast.py`: Probabilistic 120s flare-ONSET classifiers (`models/forecast_v2/{onset_logreg_balanced.pkl, onset_hgb_classifier.pkl}`). Gate B passed -> surfaced read-only in Research UI.
   - `ml/exp_nowcast_eval.py`: Quantitative per-minute & per-event evaluation of unchanged `phase-a-1.0` detector against official NOAA 2026 (paired) and newly archived NOAA 2025 (`data/official/noaa_ncei_goes_flare_report_2025.csv`, 25-day Parquet).
   - `ml/exp_calibration.py`: PRELIMINARY SoLEXS-to-GOES power-law flux/class calibration across `147` B/C/M events (`n_X = 0`).

---

## 2. Leakage & Threshold Independence Audit

- **Nowcaster threshold origin (`ml/nowcasting.py`):** Git history confirms `SOLEXS_PARAMETERS` (`ratio_threshold=3.0`, `minimum_excess=12.0`) and `HEL1OS_PARAMETERS` (`ratio_threshold=4.0`, `minimum_excess=15.0`) were introduced in commit `a61045d` (`2026-08-30`) when `2026-07-30` and `2026-08-01` were the repo dataset. Commit `fa339f3` (`2026-09-03`) replaced the whole-partition quantile floor with an expanding causal floor without changing threshold constants.
  - **Paired FITS evaluation (Phase 3a):** Explicitly labeled **`NOT INDEPENDENT`**.
  - **25-day Parquet evaluation (Phase 3b):** Evaluated on `2025-09-01`..`2025-10-03` (added later, disjoint dates and independent NOAA 2025 ground truth) with **zero threshold changes**, labeled **`INDEPENDENT / DATE-DISJOINT`**.
- **Forecast v2 & Onset chronological splits (`SoLEXS_dataset.parquet`):**
  - Train: `17` days (`2025-09-01`..`2025-09-18`)
  - Validation: `4` days (`2025-09-19`, `2025-09-20`, `2025-09-23`, `2025-09-25`) — hyperparameters and decision thresholds selected here ONLY.
  - Parquet Test: `4` days (`2025-09-30`..`2025-10-03`) — touched ONCE.
  - Paired FITS Out-of-Time Test: `2` days (`2026-07-30`, `2026-08-01`) — never trained on; disjoint from both Parquet train/val and Colab Ridge training (`2026-05-08..09`).

---

## 3. Complete Artifact Inventory

| Artifact | Task / Type | Verified Source & Date Range | Split / Calibration Method | Metrics Source |
| --- | --- | --- | --- | --- |
| `models/forecast/ridge_model.pkl` | Active 120s Ridge forecast (`600` raw lags) | Colab `2026-05-08..09` train / `05-10` test (raw ZIPs in Downloads) | Chronological date holdout | `colab/KARN_Ridge_Backend_Handoff/metadata.json`, `results/forecast_backtest.json`, `results/ridge_reproduction.json` |
| `ml/nowcasting.py` & `ml/live_nowcast.py` | **PRIMARY Causal Nowcasting** | Paired FITS (`2026-07-30`, `2026-08-01`) & 25d Parquet SoLEXS (`2025-09-01..10-03`) | Strictly causal sequential stream (unchanged `phase-a-1.0`) | `data/processed/nowcasting/nowcasting_summary.json`, `results/experiments/nowcast_event_eval.json` |
| `models/forecast_v2/ridge_log1p.pkl`, `ridge_eng_logdelta.pkl`, `hgb_eng_logdelta.pkl`, `mlp_eng_logdelta.pt` | Experimental 120s v2 regression (`Gate A FAILED`) | `SoLEXS_dataset.parquet` train (`2025-09-01..18`), `seed=42` | Chronological `17/4/4` day split + `2`d Paired OOT | `results/experiments/forecast_v2.json` |
| `models/forecast_v2/onset_logreg_balanced.pkl`, `onset_hgb_classifier.pkl` | Experimental 120s probabilistic onset (`Gate B PASSED`) | `SoLEXS_dataset.parquet` train (`2025-09-01..18`), 50 causal features, `seed=42` | Chronological `17/4/4` day split (val-max TSS threshold; Bayes prior adjusted) | `results/experiments/onset_forecast.json` |
| `results/experiments/solexs_goes_calibration.json` | PRELIMINARY empirical flux/class calibration | `147` NOAA events (`142` in `2025-09-01..10-03` + `5` in `2026-07-30/08-01`) | Chronological split (`<=2025-09-23` -> later) + LOOCV (`147` events) | `results/experiments/solexs_goes_calibration.json` |
| `ml/checkpoints/karn_binary_flare_temporal_experiment.pt` | Frozen exploratory binary CNN-LSTM (`21` causal feats) | Paired FITS (`2026-07-30` train/val, `08-01` test), superseded catalog | 85/15 chronological with 29-row purge (`0` val flares) | `results/legacy/eval_results/temporal_binary_eval_metrics.json` |
| `ml/karn_lstm_v2.pth` | Retired legacy GOES/DONKI LSTM | `goes_flux_combined.csv` + `full_catalog_v2.csv` (`2,183` rows: `1,544` M, `300` Q, `254` C, `85` X) | 80/20 subset (`ml/dataset_v2.py` synthetic Gaussian fill) | Legacy, no saved metrics, not used by active API |

---

## 4. Official & Raw Data Inventory

1. **Paired Aditya-L1 SoLEXS + HEL1OS FITS (`2026-07-30`, `2026-08-01`):** `86,378` synchronized 1s rows (`aditya_labels.csv`: `80,433` Quiet, `1,924` C, `4,021` M, `0` X `seconds (rows)`). Official NOAA 2026 overlaps: `3` C (`C1.0`, `C1.9`, `C2.5`), `1` M (`M1.9`), `0` X (`C2.0` at `20:02` lacked official `end_time`, handled in Phase 3 via peak fallback -> `5` covered events).
2. **SoLEXS-only Explorer Parquet (`data/raw/solexs_explorer/SoLEXS_dataset.parquet`):** `2,160,000` rows across `25` dates (`2025-09-01`..`2025-10-03`, `COUNTS` only).
3. **Official NOAA NCEI Multi-GOES Flare Reports (`data/official/`):**
   - `noaa_ncei_goes_flare_report_2026.csv` (`2,152` rows).
   - `noaa_ncei_goes_flare_report_2025.csv` (`3,280` rows; `237` events in `2025-09-01..10-03`: `210 C, 24 M, 3 B, 0 X`), retrieved `2026-11-27T13:05:42Z` from NOAA NCEI `xrsf-l2-flrpt_science/csv/sci_xrsf-l2-flrpt_geo_y2025_v1-0-1.csv` (`data/official/README.md`).

---

## 5. Not Included & Not Claimed

- **Not in repo:** Fermi (GBM/LAT) data/models; Colab raw `2026-05-08..10` ZIPs (stored externally in `C:\Users\DELL\Downloads\`); `baseline_cnn.pth`; HMI/SHARP photospheric magnetograms.
- **Not Claimed:** No Fermi usage; no `99%+` LSTM v2 recall; no `100%` X recall or `901` X windows; **no X-class calibration or validation (`0` real X events observed anywhere)**; **never claim the system *"predicts all flare classes"* or `24h` flare forecasting**.
