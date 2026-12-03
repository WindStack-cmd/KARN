# KARN — Solar Flare Nowcasting & Forecasting

KARN is a research prototype built on real Aditya-L1 **SoLEXS** and **HEL1OS**
X-ray telemetry. It separates **real-time causal nowcasting (T=0s)** from
**short-horizon forecasting (T+120s)** with strict leakage controls and honest
reporting.

## System Overview

1. **Primary Nowcasting — Deterministic Causal Detector (`ml/nowcasting.py`, `ml/live_nowcast.py`)**
   - Independent causal SoLEXS and HEL1OS state machines (15s median smoothing,
     900s trailing 20th-percentile background excluding current/future samples,
     30s persistence trigger, 30s causal recovery, 300s cross-instrument
     association).
   - Produces 16 master events across the two paired days (`3` SoLEXS, `13`
     HEL1OS, `0` `BOTH`) and supports interactive Historical Replay via FastAPI.
   - Independently validated unchanged on `25` unseen 2025 SoLEXS Parquet days
     (`results/experiments/nowcast_event_eval.json`): `98.45%` minute-level
     precision (flagged minutes inside NOAA flare windows; `1` of `82` detected
     events had no NOAA match), `83/139` (`59.71%`) official NOAA events (`13/13` M-class,
     `70/126` C-class, `0` X-class).
2. **Exploratory Neural Classifier (`ml/models_v3.py`, frozen checkpoint)**
   - Archived baseline only; **not used for decisions**. Two paired
     observation days are insufficient for supervised deep-learning
     generalization (see known false-positive diagnostic below).
3. **120-Second Forecasting (`ml/forecast_inference.py`, Ridge Regression)**
   - Uses the latest contiguous 600-second window of SoLEXS count rate
     (`solexs_flux`, raw `COUNTS` in counts/s) to forecast SoLEXS count rate 120
     seconds ahead.
4. **Read-Only Research Tab (`/api/experiments/summary`, `experiment/max-improvements`)**
   - Displays experimental Forecast v2 (promotion criteria not met, baseline Ridge retained),
     120s Flare-ONSET models, 25-day independent nowcaster evaluation, and
     PRELIMINARY SoLEXS-to-GOES peak flux calibration (`0` X-class events).

---

## Data & Evaluation Provenance

| Dataset / Source | Scope on Disk | Notes |
| --- | --- | --- |
| Paired Aditya-L1 FITS (`data/raw/day_20260730/`, `day_20260801/`) | **2 paired days, 86,378 synchronized 1s rows** (`43,191` + `43,187`) | Derived `aditya_synced_timeline.csv` & `aditya_features.csv` (21 causal features) |
| Official NOAA/NCEI 2026 Flare Report (`data/official/noaa_ncei_goes_flare_report_2026.csv`) | **3 C-class, 1 M-class, 0 X-class events** overlapping paired FITS | Per-second label rows in `aditya_labels.csv`: Quiet `80,433 seconds (rows)`, C `1,924 seconds (rows)`, M `4,021 seconds (rows)`, X `0 seconds (rows)` |
| SoLEXS Explorer Parquet (`data/raw/solexs_explorer/SoLEXS_dataset.parquet`) | **25 SoLEXS-only days, 2,160,000 rows** (`2025-09-01` to `2025-10-03`) | Single-instrument `COUNTS`; date-disjoint local forecast sanity backtest (`ml/backtest_forecast.py`) |
| Legacy GOES + DONKI (`goes_flux_combined.csv`, `donki_flare_catalog.csv`) | `20,156` GOES rows (`2026-07-25`..`2026-08-01`); `1,884` DONKI events | Legacy (`ml/karn_lstm_v2.pth`, `dataset_v2.py` synthesizes flux where GOES is missing): **legacy, no saved metrics, not used by the active API** |
| Fermi data | **Not included in this repository** | No Fermi scripts, data, or checkpoints exist in the repo or git history |

### Leakage Safeguards & Known Limitations
- **Causal features (`ml/feature_engineering.py`):** Rolling mean/std windows use `closed='left'` (strictly prior samples).
- **Split purge (`ml/dataset_v3.py`):** Chronological split with a 29-row purge and zero raw-window overlap across train/val/test.
- **Causal replay (`ml/live_nowcast.py`):** Background quantile is computed *before* appending the current smoothed value, excluding current and future samples; state resets across partition boundaries.
- **Exploratory classifier diagnostic (`results/legacy/`):** Evaluated on pre-official superseded labels (`data/raw/noaa_flare_catalog.csv`). Showed severe false positives (`22,097` false-positive Quiet windows out of `42,257`, flare precision `0.039177`, accuracy `0.4880`), and the validation split had `0` flare windows (threshold calibration blocked). Those legacy reports are archived under `results/legacy/`.
- **Why `both = 0` in nowcasting:** Across the 2 paired days, SoLEXS (`3` events) and HEL1OS (`13` events) never triggered independently within the `300s` association window (`data/processed/nowcasting/nowcasting_summary.json`), reflecting real timing/threshold differences between soft and hard X-ray channels rather than a software error.

See [docs/MODEL_PROVENANCE.md](docs/MODEL_PROVENANCE.md) and [MODEL_EVALUATION.md](MODEL_EVALUATION.md) for complete artifact-by-artifact provenance and metrics.

---

## Run the Demo (2 Commands)

Start the FastAPI backend on port `8001` (from repository root):

```powershell
.\.venv\Scripts\python.exe -m uvicorn ml.main:app --host 127.0.0.1 --port 8001
```

Start the React/Vite frontend in a second terminal (`frontend/.env` already sets `VITE_API_URL=http://127.0.0.1:8001`):

```powershell
cd frontend; npm.cmd run dev -- --host 127.0.0.1 --port 5173
```

Open `http://127.0.0.1:5173`.

Run all maintained tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

---

## API Routes

- `GET /api/health`, `/api/status`
- `GET /api/telemetry`, `/api/telemetry/latest`
- `GET /api/forecast/status`, `/api/forecast/observations`, `/api/forecast/backtest`
- `POST /api/forecast/prediction` (600 timestamped `solexs_flux` count-rate rows)
- `GET /api/model/status`, `/api/model/prediction`
- `GET /api/evaluation`, `/api/evaluation/confusion-matrix`, `/api/evaluation/class-distribution`, `/api/evaluation/temporal`, `/api/evaluation/false-positives`
- `GET /api/dataset`, `/api/features`
- `GET /api/nowcasting/summary`, `/api/nowcasting/solexs`, `/api/nowcasting/helios`, `/api/nowcasting/master`, `/api/nowcasting/event/{event_id}`
- `GET /api/nowcast/live`, `/api/nowcast/status`, `/api/nowcast/events`
- `POST /api/nowcast/replay/reset?start_index=0`, `POST /api/nowcast/replay/advance?steps=60`
