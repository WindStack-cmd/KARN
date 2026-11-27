# Model Provenance Audit

This document records the verifiable provenance of every model and checkpoint present in this repository, based strictly on source scripts, saved checkpoint metadata, data files on disk, and git history.

---

## 1. Project Evolution

1. **Early GOES / DONKI Prototype (`ml/karn_lstm_v2.pth`, `ml/train_cnn.py`):**
   - `ml/train_cnn.py` (commit `1787dde`, `2026-07-28`) trained `FlareBaselineCNN` on `goes_flux_combined.csv` + `full_catalog.csv` and saved `baseline_cnn.pth` locally, but `baseline_cnn.pth` was never committed to git and is not on disk.
   - `ml/karn_lstm_v2.pth` (commit `79cb170`, `2026-08-01`) trained `FlareRecurrentLSTM` on `goes_flux_combined.csv` + `full_catalog_v2.csv` via `ml/dataset_v2.py`, which **synthesizes Gaussian flare windows** wherever real GOES flux coverage is absent (`2024-01-01`..`2026-07-24`). It has no saved metrics JSON on disk, is retired, and is **not** used by the active API.
2. **Real Aditya-L1 SoLEXS + HEL1OS Pipeline:**
   - Synchronized paired Level-1 FITS observations (`day_20260730` and `day_20260801`, `86,378` rows) with `21` causal features (`closed='left'`) and official NOAA/NCEI 2026 labels (`3` C, `1` M, `0` X events).
   - Produced exploratory `KarnMultiTaskEngine` checkpoints (`karn_real_weights_current.pt` and `karn_binary_flare_temporal_experiment.pt`) and sklearn baselines. Because only `2` paired days exist (`0` validation flares), the binary CNN-LSTM was frozen as an exploratory baseline only.
3. **Current Active System:**
   - **Primary Nowcasting (`T = 0s`):** Deterministic causal SoLEXS/HEL1OS detector and Historical Replay (`ml/nowcasting.py`, `ml/live_nowcast.py`).
   - **Forecasting (`T + 120s`):** Colab-handoff Ridge Regression (`models/forecast/ridge_model.pkl`) over `600s` raw `COUNTS` (`solexs_flux`), backed by a date-disjoint local sanity backtest (`ml/backtest_forecast.py`).
   - **Exploratory Secondary Classifier:** `karn_binary_flare_temporal_experiment.pt` kept frozen for research comparison only.

---

## 2. Summary Inventory

| Artifact | Task / Type | Verified Training Source | Date Range | Samples / Class Counts | Split Method | Metrics Source |
| --- | --- | --- | --- | --- | --- | --- |
| `models/forecast/ridge_model.pkl` (copy of `colab/KARN_Ridge_Backend_Handoff/best_model.pkl`) | 120s-ahead SoLEXS count-rate forecast (`Ridge`, 600 lags) | Colab handoff (`COUNTS` in counts/s); raw training ZIPs (`2026-05-08..10`) are in `C:\Users\DELL\Downloads\`, outside repo | Train: `2026-05-08`, `2026-05-09`; Test: `2026-05-10` (per `metadata.json`) | Regression (no C/M/X classes) | Chronological date holdout (per `metadata.json`) | `colab/KARN_Ridge_Backend_Handoff/metadata.json` (inherited, not reproducible locally); `results/forecast_backtest.json` (date-disjoint local sanity backtest) |
| `ml/nowcasting.py` & `ml/live_nowcast.py` (**PRIMARY Nowcasting**) | Deterministic causal event detector & replay | Paired SoLEXS + HEL1OS FITS (`data/processed/aditya_synced_timeline.csv`) | `2026-07-30` & `2026-08-01` | `86,378` synchronized rows; `3` SoLEXS, `13` HEL1OS, `16` master events (`0` `BOTH`) | Strictly causal sequential stream | `data/processed/nowcasting/nowcasting_summary.json` |
| `ml/checkpoints/karn_binary_flare_temporal_experiment.pt` | Exploratory binary CNN-LSTM (`KarnMultiTaskEngine(21, 64, 2)`) | Paired FITS tensors (`data/processed/training_windows/*_binary.pt`) built with **superseded** `data/raw/noaa_flare_catalog.csv` | `2026-07-30` (train/val) & `2026-08-01` (test) | Train: `35,791` Quiet, `872` legacy-M; Val: `6,441` Quiet, `0` Flare; Test: `42,257` Quiet, `901` legacy-X | Final period holdout; 85/15 chronological train/val with 29-row purge | `results/legacy/eval_results/temporal_binary_eval_metrics.json` (archived) |
| `ml/checkpoints/karn_real_weights_current.pt` | Exploratory 4-class CNN-LSTM (`KarnMultiTaskEngine(21, 64, 4)`) | Paired FITS tensors (`data/processed/training_windows/*.pt`) built with **superseded** `data/raw/noaa_flare_catalog.csv` | `2026-07-30` & `2026-08-01` | Train: `35,791` Q, `0` C, `872` M, `0` X; Val: `6,441` Q; Test: `42,257` Q, `0` C, `0` M, `901` legacy-X | Same as above | `results/legacy/eval_results/eval_metrics.json` (archived) |
| `models/baseline_logistic_regression*.pkl` & `models/baseline_random_forest*.pkl` (6 files) | Non-sequential baselines (`ml/train_baselines.py`) | Same superseded tensors (`data/processed/training_windows/*.pt`, sklearn `1.9.0`) | `2026-07-30` & `2026-08-01` | Same as above (`0` C samples in all splits) | Same as above | `results/legacy/baseline_metrics.json` (archived) |
| `models/stage1_flare_detector.pt` & `models/fusion_stage1.pt` | Day 11 software integration prototypes (`Stage1ConvNet`, `FusionStage1Model`) | Legacy 1-day prototype synthetic-label dataset (`ml/train_stage1.py`, `ml/train_fusion_stage.py`) | Prototype 1-day (`906` / `258` / `186` windows, `23` features) | `31` synthetic positives per split (`875` / `227` / `155` negatives) | Chronological split | `results/stage1_metrics.json`, `results/fusion_metrics.json`, `results/day11_report.md` (`PROTOTYPE_ONLY`) |
| `ml/karn_lstm_v2.pth` | Legacy LSTM (`FlareRecurrentLSTM`, 2 inputs, 4 outputs) | `data/raw/goes_flux_combined.csv` (GOES-18 soft/hard X-ray) + `data/processed/full_catalog_v2.csv` via `ml/dataset_v2.py` | GOES flux: `2026-07-25` to `2026-08-01` (`20,156` rows); catalog: `2024-01-01` to `2026-07-30` (`2,183` rows; synthetic fill when GOES absent) | `full_catalog_v2.csv`: `2,183` rows = `1,544` M, `300` Quiet, `254` C, `85` X (`1,883` DONKI events + `300` Quiet samples) | 80/20 sequential subset split (`ml/train_v2.py`) | Legacy, no saved metrics, retired and not used by the active API |

---

## 3. Official Current Data Inventory on Disk

1. **Paired Aditya-L1 SoLEXS + HEL1OS FITS (`data/raw/day_20260730/`, `data/raw/day_20260801/`):**
   - Synchronized in `data/processed/aditya_synced_timeline.csv` and `data/processed/aditya_features.csv`: **`86,378` rows** (`43,191` on `2026-07-30`; `43,187` on `2026-08-01`).
   - Current official labels in `data/processed/aditya_labels.csv` (derived from `data/official/noaa_ncei_goes_flare_report_2026.csv` by `ml/create_labels.py`):
     - **Per-second label rows (`seconds (rows)`):** `{0 (Quiet): 80,433 seconds (rows), 1 (C): 1,924 seconds (rows), 2 (M): 4,021 seconds (rows), 3 (X): 0 seconds (rows)}`
     - **Overlapping official NOAA flare events (`results/real_data_availability_report.md`):** **`3` C-class events (`C1.0`, `C1.9`, `C2.5`), `1` M-class event (`M1.9`), `0` X-class events**.
2. **SoLEXS-only Explorer Parquet (`data/raw/solexs_explorer/SoLEXS_dataset.parquet`):**
   - **`2,160,000` rows** across **`25` dates** (`2025-09-01` through `2025-10-03`, `86,400` rows/date, columns `DATE`, `TIME`, `COUNTS`). Contains SoLEXS only (no HEL1OS). Covers different dates than the Colab training window (`2026-05-08..09`), so local backtesting (`ml/backtest_forecast.py`) is date-disjoint (labeled a local sanity backtest, not an independent test).
3. **GOES + DONKI Legacy Data (`data/raw/goes_flux_combined.csv`, `data/raw/donki_flare_catalog.csv`):**
   - `goes_flux_combined.csv`: `20,156` rows (`2026-07-25` to `2026-08-01`, GOES satellite 18 `0.05-0.4nm` & `0.1-0.8nm`).
   - `donki_flare_catalog.csv`: `1,884` rows (`2024-01-01` to `2026-07-30`).
   - `data/processed/full_catalog_v2.csv`: `2,183` rows (`1,544` M, `300` Quiet, `254` C, `85` X).
   - Used only by legacy scripts (`ml/dataset_v2.py`, `ml/train_v2.py`, `ml/train_cnn.py`, `ml/evaluate.py`) for `ml/karn_lstm_v2.pth` (**legacy, no saved metrics, retired and not used by the active API**).

---

## 4. Not Included in This Repository & Not Claimed

### Not Included in This Repository
- **Fermi (GBM / LAT) data, scripts, notebooks, or checkpoints:** Zero evidence exists anywhere in the repository, git history, Desktop, Documents, or Downloads.
- **Colab Ridge training dataset (`2026-05-08` to `2026-05-10`) and training notebook:** Only the exported `best_model.pkl` and `metadata.json` are in `colab/KARN_Ridge_Backend_Handoff/`. Note: the raw `2026-05-08..10` SoLEXS/HEL1OS ZIPs (`AL1_SLX_L1_20260508..10_v1.0.zip`, `HLS_20260508..10*.zip`) and `KARN_Project_Handoff_Report_PS15.pdf` reside outside the repo in `C:\Users\DELL\Downloads\`.
- **`baseline_cnn.pth` (from `ml/train_cnn.py`, commit `1787dde`):** Produced locally in an early GOES experiment (`goes_flux_combined.csv` + `full_catalog.csv`: `88 C, 33 Q, 3 M`), never committed to git, and not on disk.
- **Additional paired Aditya-L1 SoLEXS+HEL1OS dates inside the repo beyond `2026-07-30` and `2026-08-01`.**

### Not Claimed
- No Fermi data, training, or validation.
- No `99%+` recall from `ml/karn_lstm_v2.pth` (retired legacy prototype using synthetic Gaussian augmentation).
- No `100%` X-flare recall or `901` X-flare windows (came from superseded 2-row `data/raw/noaa_flare_catalog.csv`).
- Never claim the system *"predicts all flare classes"* (only `3` C, `1` M, `0` X official overlapping events exist in the paired FITS data).
