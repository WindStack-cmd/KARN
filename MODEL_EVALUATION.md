# Model Evaluation

## 1. Forecasting (Ridge Regression, 120s Ahead)

### Inherited Colab Handoff Metrics (Inherited, Not Reproducible Locally)
`colab/KARN_Ridge_Backend_Handoff/metadata.json` records metrics for the `2026-05-10` test date (inherited, not reproducible locally because the raw `2026-05-08..10` dataset and Colab training script are not included in this repository):

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Persistence | 15.3870 | 75.3311 | 0.9673 |
| Ridge | 12.9455 | 65.4980 | 0.9753 |

### Locally Reproduced Metrics (`ml/backtest_forecast.py` — Local Sanity Backtest)
Generated locally from real `COUNTS` (`solexs_flux`) telemetry using sliding 600s windows and a 120s horizon (`results/forecast_backtest.json`, `results/forecast_backtest_flare.png`). The 25-day parquet covers different dates (`2025-09-01` to `2025-10-03`) than the Colab training window (`2026-05-08` to `2026-05-09`), so the local backtest is date-disjoint, but it is labeled a **local sanity backtest** (not an independent test) because the Colab training script and raw data are absent from this repository. Flare-active windows are defined as `max(600s window) >= 120` or `target >= 120 counts/s` (≥95th percentile of `SoLEXS_dataset.parquet`).

#### A. 25-Day SoLEXS Explorer Parquet (`2025-09-01` to `2025-10-03`, `1,962,294` contiguous windows)

| Slice | Windows | Persistence MAE / RMSE / R² | Ridge MAE / RMSE / R² |
|---|---:|---|---|
| Overall (all 25 days) | 1,962,294 | `7.8438` / `20.5566` / `0.9003` | **`6.6161`** / **`19.5193`** / **`0.9101`** |
| Quiet windows | 1,780,942 | `5.7721` / `8.0015` / `0.7888` | **`4.6650`** / **`6.7351`** / **`0.8504`** |
| Flare-active windows | 181,352 | `28.1885` / `62.7986` / `0.8281` | **`25.7763`** / **`60.6393`** / **`0.8397`** |
| Late chronological slice (`2025-09-25`..`10-03`) | 421,889 | `12.3529` / `34.4383` / `0.9006` | **`10.8047`** / **`33.0447`** / **`0.9085`** |

#### B. Paired Aditya-L1 FITS Days (`2026-07-30` & `2026-08-01`, `84,221` contiguous windows)

| Slice | Windows | Persistence MAE / RMSE / R² | Ridge MAE / RMSE / R² |
|---|---:|---|---|
| Overall | 84,221 | **`8.6474`** / **`15.9129`** / **`0.9932`** | `10.8535` / `24.7911` / `0.9835` |
| Quiet windows | 69,313 | `4.8830` / `6.7552` / `0.8276` | **`3.9020`** / **`5.5103`** / **`0.8853`** |
| Flare-active windows | 14,908 | **`26.1497`** / **`34.9052`** / **`0.9856`** | `43.1733` / `57.7143` / `0.9608` |

**Honest Findings:** On `results/forecast_backtest.json`, Ridge beats Persistence on quiet windows (`MAE 4.6650` vs `5.7721 counts/s` on the 25-day SoLEXS Parquet; `MAE 3.9020` vs `4.8830 counts/s` on the paired FITS days) and across the 25-day Parquet flare-active slice (`MAE 25.7763` vs `28.1885 counts/s` due to closer decay tracking), **while Persistence is lower-error on sharp flare-active segments of the paired FITS days (`MAE 26.1497` vs `43.1733 counts/s`, `RMSE 34.9052` vs `57.7143 counts/s`)**. Impulsive flare rises still exhibit an ~120s autoregressive lag (`results/forecast_backtest_flare.png`).

---

## 2. Primary Nowcasting (Deterministic Causal Detector)

`ml/nowcasting.py` and `ml/live_nowcast.py` detect `16` master events (`3` SoLEXS, `13` HEL1OS, `0` `BOTH`) across the two paired days (`2026-07-30` and `2026-08-01`).
- Precision/recall/F1 are intentionally **not** reported for the deterministic catalogues because available historical NOAA labels are not independently verified per-instrument event-detection ground truth.
- `both = 0` because SoLEXS (`3` triggers) and HEL1OS (`13` triggers) never independently crossed thresholds within `300s` of each other in the synchronized telemetry.

---

## 3. Exploratory Neural Classifier (Archived Legacy Diagnostic)

The frozen binary CNN-LSTM (`ml/checkpoints/karn_binary_flare_temporal_experiment.pt`) is an **exploratory baseline only** and is **not production-ready**:
- Under the official NOAA/NCEI 2026 catalog (`data/official/noaa_ncei_goes_flare_report_2026.csv`), the two paired FITS days overlap only **3 C-class, 1 M-class, and 0 X-class events** (`data/processed/aditya_labels.csv` per-second label counts: Quiet `80,433 seconds (rows)`, C `1,924 seconds (rows)`, M `4,021 seconds (rows)`, X `0 seconds (rows)`). Two days are insufficient for supervised deep-learning generalization.
- Pre-official evaluation reports that used the superseded 2-row `data/raw/noaa_flare_catalog.csv` are archived in `results/legacy/`. That archived run documented severe false-positive burden (`22,097` false-positive Quiet test windows out of `42,257`; flare precision `0.039177`; accuracy `0.4880`; `0` validation flare windows blocking threshold calibration).
