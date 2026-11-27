# Model Provenance Audit

This document records the verifiable provenance of every model and checkpoint present in this repository, based strictly on source scripts, saved checkpoint metadata, data files on disk, and git history.

---

## 1. Summary Inventory

| Artifact | Task / Type | Verified Training Source | Date Range | Samples / Class Counts | Split Method | Metrics Source |
| --- | --- | --- | --- | --- | --- | --- |
| `models/forecast/ridge_model.pkl` (copy of `colab/KARN_Ridge_Backend_Handoff/best_model.pkl`) | 120s-ahead SoLEXS count-rate forecast (`Ridge`, 600 lags) | Colab handoff (`COUNTS` in counts/s); raw training files **not in repo** | Train: `2026-05-08`, `2026-05-09`; Test: `2026-05-10` (per `metadata.json`) | Regression (no C/M/X classes) | Chronological date holdout (per `metadata.json`) | `colab/KARN_Ridge_Backend_Handoff/metadata.json` (inherited, not reproducible locally); `results/forecast_backtest.json` (date-disjoint local sanity backtest) |
| `ml/nowcasting.py` & `ml/live_nowcast.py` (**PRIMARY Nowcasting**) | Deterministic causal event detector & replay | Paired SoLEXS + HEL1OS FITS (`data/processed/aditya_synced_timeline.csv`) | `2026-07-30` & `2026-08-01` | `86,378` synchronized rows; `3` SoLEXS, `13` HEL1OS, `16` master events (`0` `BOTH`) | Strictly causal sequential stream | `data/processed/nowcasting/nowcasting_summary.json` |
| `ml/checkpoints/karn_binary_flare_temporal_experiment.pt` | Exploratory binary CNN-LSTM (`KarnMultiTaskEngine(21, 64, 2)`) | Paired FITS tensors (`data/processed/training_windows/*_binary.pt`) built with **superseded** `data/raw/noaa_flare_catalog.csv` | `2026-07-30` (train/val) & `2026-08-01` (test) | Train: `35,791` Quiet, `872` legacy-M; Val: `6,441` Quiet, `0` Flare; Test: `42,257` Quiet, `901` legacy-X | Final period holdout; 85/15 chronological train/val with 29-row purge | `results/legacy/eval_results/temporal_binary_eval_metrics.json` (archived) |
| `ml/checkpoints/karn_real_weights_current.pt` | Exploratory 4-class CNN-LSTM (`KarnMultiTaskEngine(21, 64, 4)`) | Paired FITS tensors (`data/processed/training_windows/*.pt`) built with **superseded** `data/raw/noaa_flare_catalog.csv` | `2026-07-30` & `2026-08-01` | Train: `35,791` Q, `0` C, `872` M, `0` X; Val: `6,441` Q; Test: `42,257` Q, `0` C, `0` M, `901` legacy-X | Same as above | `results/legacy/eval_results/eval_metrics.json` (archived) |
| `models/baseline_logistic_regression*.pkl` & `models/baseline_random_forest*.pkl` (6 files) | Non-sequential baselines (`ml/train_baselines.py`) | Same superseded tensors (`data/processed/training_windows/*.pt`, sklearn `1.9.0`) | `2026-07-30` & `2026-08-01` | Same as above (`0` C samples in all splits) | Same as above | `results/legacy/baseline_metrics.json` (archived) |
| `models/stage1_flare_detector.pt` & `models/fusion_stage1.pt` | Day 11 software integration prototypes (`Stage1ConvNet`, `FusionStage1Model`) | Legacy 1-day prototype synthetic-label dataset (`ml/train_stage1.py`, `ml/train_fusion_stage.py`) | Prototype 1-day (`906` / `258` / `186` windows, `23` features) | `31` synthetic positives per split (`875` / `227` / `155` negatives) | Chronological split | `results/stage1_metrics.json`, `results/fusion_metrics.json`, `results/day11_report.md` (`PROTOTYPE_ONLY`) |
| `ml/karn_lstm_v2.pth` | Legacy LSTM (`FlareRecurrentLSTM`, 2 inputs, 4 outputs) | `data/raw/goes_flux_combined.csv` (GOES-18 soft/hard X-ray) + `data/processed/full_catalog_v2.csv` (NASA DONKI) via `ml/dataset_v2.py` | GOES flux: `2026-07-25` to `2026-08-01` (`20,156` rows); DONKI catalog: `2024-01-01` to `2026-07-30` (`1,883` events; synthetic fill when GOES absent) | `full_catalog_v2.csv`: `1,544` M, `254` C, `85` X (`0` Quiet in catalog; `dataset_v2.py` pads/synthesizes where GOES unavailable) | 80/20 sequential subset split (`ml/train_v2.py`) | Legacy, no saved metrics, not used by the active API |

---

## 2. Official Current Data Inventory on Disk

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
   - Used only by legacy scripts (`ml/dataset_v2.py`, `ml/train_v2.py`, `ml/train_cnn.py`, `ml/evaluate.py`) for `ml/karn_lstm_v2.pth` (**legacy, no saved metrics, not used by the active API**).

---

## 3. Detailed Notes on Each Artifact

### `models/forecast/ridge_model.pkl`
- **Source & Shape:** Identical (5,245 bytes) to `colab/KARN_Ridge_Backend_Handoff/best_model.pkl`. Expects `(1, 600)` raw `COUNTS` (`solexs_flux` in counts/s) and predicts 120s ahead.
- **Inherited Colab Metrics (`colab/KARN_Ridge_Backend_Handoff/metadata.json` — inherited, not reproducible locally):**
  - Persistence (`2026-05-10`): MAE `15.3870`, RMSE `75.3311`, R² `0.9673`
  - Ridge (`2026-05-10`): MAE `12.9455`, RMSE `65.4980`, R² `0.9753`
- **Important Caveat:** The raw `2026-05-08..10` training/test dataset and Colab training script are not present in this repository, so those Colab metrics are inherited and cannot be reproduced here. The 25-day parquet covers different dates (`2025-09-01` to `2025-10-03`), so `results/forecast_backtest.json` is date-disjoint, but is labeled a local sanity backtest rather than an independent test.

### `ml/checkpoints/karn_binary_flare_temporal_experiment.pt`
- **Status:** Exploratory baseline only (`ml/main.py` `/api/model/*`); **not** production-ready and **not** claimed to predict all flare classes.
- **Legacy Evaluation Caveat:** Evaluated before the official NOAA/NCEI label update (`results/legacy/eval_results/temporal_binary_eval_metrics.json`). Test precision was **`0.039177`** (`22,097` false-positive Quiet windows out of `42,257` Quiet test windows; accuracy `0.4880`), and the validation split had **`0` positive flare examples**, preventing valid threshold calibration.

### `ml/karn_lstm_v2.pth` (GOES + DONKI — Legacy)
- **Status:** **Legacy, no saved metrics, not used by the active API.**
- **Evidence:** `ml/train_v2.py` trains `FlareRecurrentLSTM(input_dim=2, hidden_dim=128, num_layers=2)` on `SolarFlareDatasetV2` (`ml/dataset_v2.py`), which reads `goes_flux_combined.csv` and `full_catalog_v2.csv`. Where GOES timestamps do not overlap DONKI events (`2024-01-01..2026-07-24`), `dataset_v2.py` explicitly falls back to synthetic flux generation. No saved evaluation metrics JSON exists on disk.

---

## 4. Not Included in This Repository

The following items are **absent** after searching all working files, `colab/`, notebooks (`sun-explorer.ipynb`), and git history:
- **Fermi (GBM / LAT) data, scripts, notebooks, or checkpoints:** **No evidence exists anywhere in the repository or git history.** No README or UI component may claim Fermi training or Fermi data support.
- **Colab Ridge training dataset (`2026-05-08` to `2026-05-10`) and training notebook/code:** Only the exported `best_model.pkl` and `metadata.json` are present.
- **`baseline_cnn.pth` (from `ml/train_cnn.py`):** Script exists referencing `goes_flux_combined.csv` and `full_catalog.csv` (`88 C, 33 Q, 3 M`), but no saved checkpoint exists on disk.
- **Additional paired Aditya-L1 SoLEXS+HEL1OS dates beyond `2026-07-30` and `2026-08-01`.**
