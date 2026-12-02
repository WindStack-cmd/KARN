# Project Architecture

```text
Stored Aditya-L1 FITS telemetry (2 paired days, 86,378 rows)
        |
        +-> Parsing & synchronization -> 21 causal features (closed='left')
        |       |
        |       +-> Primary Nowcasting: Causal SoLEXS/HEL1OS detectors & replay
        |       |   (ml/nowcasting.py, ml/live_nowcast.py -> /api/nowcast/*)
        |       |
        |       +-> Exploratory Baseline: Frozen CNN-LSTM classifier
        |           (ml/models_v3.py -> /api/model/*)
        |
        +-> Latest contiguous 600s SoLEXS count-rate window (solexs_flux)
                |
                v
Stored Ridge artifact (models/forecast/ridge_model.pkl)
        |
        +-> FastAPI forecast validation & 120s-ahead prediction (/api/forecast/*)
        +-> Local sanity backtest on SoLEXS_dataset.parquet (ml/backtest_forecast.py)
        +-> React Forecast panel (frontend/src/components/ForecastPanel.jsx)
```

## Backend

`ml/main.py` exposes health, telemetry, causal nowcasting, exploratory classifier, evaluation, and forecast routes on port `8001`. Forecast validation and `(1, 600)` `solexs_flux` (`COUNTS`) inference live in `ml/forecast_inference.py`.

## Frontend

The React/Vite application loads API data through `frontend/src/lib/api.js` (defaulting to `http://127.0.0.1:8001/api`). Navigation includes Overview, Live Telemetry, Nowcasting, Flare Detection, Forecast, Model Evaluation, Research (read-only `/api/experiments/summary`), Dataset, and About / Methodology views.

## Integrity Boundaries

- Deterministic causal nowcasting and Ridge forecasting use separate inputs, artifacts, and evaluation claims.
- No forecast output is fed into the classifier or causal nowcaster.
- Legacy pre-official evaluation artifacts that relied on `data/raw/noaa_flare_catalog.csv` are archived in `results/legacy/`.
