# KARN Changelog of Fixes

Running log of verified fixes, scientific honesty corrections, and verification results.

---

## Phase 1: Fix Forecasting Input Bug (`solexs_flux` / `COUNTS` vs `solexs_rate`)

- **Problem:** `colab/KARN_Ridge_Backend_Handoff/metadata.json` documents that `models/forecast/ridge_model.pkl` was trained on 600-second raw SoLEXS `COUNTS` (`counts/sec`), which `ml/read_fits.py` stores in `solexs_flux`. However, `ml/forecast_inference.py`, `ml/main.py` (`/api/forecast/observations`), `frontend/src/components/ForecastPanel.jsx`, and the forecast tests were passing `solexs_rate` (the first derivative `solexs_flux.diff() / delta` centered near `0`).
- **Pre-fix confirmation on the last 600 rows of `data/processed/aditya_features.csv`:**
  - `solexs_flux` (`mean = 9.3217`) -> Ridge prediction `7.9059`
  - `solexs_rate` (`mean = -0.0117`) -> Ridge prediction `1.4601` (near the Ridge intercept `1.5870`)
- **Changes made:**
  - `ml/forecast_inference.py`: switched `FORECAST_FEATURE` to `"solexs_flux"`, updated `validate_input()` (including explicit `ts.isna().any()` guard) and error/docstring labels to `"SoLEXS count rate (counts/s)"`.
  - `ml/main.py`: updated `/api/forecast/status`, `/api/forecast/observations`, and `/api/forecast/prediction` to select, validate, and report `solexs_flux` with `"units": "counts/s"`.
  - `frontend/src/components/ForecastPanel.jsx`: updated prediction label to `"Predicted SoLEXS count rate (counts/s)"`.
  - `tests/test_forecast.py` & `tests/test_forecast_contract.py`: updated tests to assert `solexs_flux` usage, verify `solexs_rate`-only payloads are rejected (`422`), verify a constant `100.0 counts/s` window predicts `~90.9` (`70 < pred < 110`), and verify the real latest window prediction is within `5.0` of the input window mean (`> 5.0`).
- **Verification:** Pending Phase 1 test run.

---

## Phase 2: Environment, Dependencies, and Port Alignment

- **Ports unified to `8001`:**
  - Updated `frontend/.env`, `frontend/.env.example`, `.env.example`, `frontend/src/lib/api.js`, and `DEPLOYMENT.md` to default to `http://127.0.0.1:8001` (`api.js` normalizes trailing slashes and appends `/api` once).
- **Supabase leftovers removed:**
  - Confirmed via repo-wide search that `frontend/src/lib/supabase.js` and Supabase env vars were unused.
  - Deleted `frontend/src/lib/supabase.js`, removed `@supabase/supabase-js` from `frontend/package.json`, cleaned Supabase keys from `frontend/.env` and `ml/.env`, and added `*.env` / `frontend/.env` to `.gitignore`. Verified `git ls-files "*env*"` tracks only `.env.example` (and `frontend/.env.example` when staged).
- **`requirements.txt` & `scikit-learn` verification:**
  - Verified `httpx2==2.16.0` is a real PyPI package (`pydantic/httpx2`) explicitly imported by `starlette.testclient` in Starlette `1.6.0`/`1.10.0` (kept `httpx2==2.16.0`).
  - Audited `.pkl` artifacts: `models/forecast/ridge_model.pkl` and `colab/KARN_Ridge_Backend_Handoff/best_model.pkl` were serialized with `scikit-learn 1.6.1`; all 6 `models/baseline_*.pkl` artifacts were serialized with `scikit-learn 1.9.0`.
  - Tested clean `pip install -r requirements.txt` in a fresh venv and verified `scikit-learn==1.9.0` allows `ml/validate_pipeline.py` to pass completely while `ridge_model.pkl` produces identical output (`7.905866010881844`, with a benign `InconsistentVersionWarning`). Updated `requirements.txt` and `.venv` to `scikit-learn==1.9.0`.

---

## Phase 3 & 3b: Stale Label / Artifact Reconciliation & Model Provenance Audit

- **Legacy artifacts archived to `results/legacy/`:**
  - Moved `ml/eval_results/` pre-official evaluation JSONs/NPZs, `diagnostics/final_validation_data_audit.md`, `diagnostics/temporal_false_positive_analysis.md`, `results/baseline_metrics.json`, and `data/processed/training_windows/*validation_report.json` into `results/legacy/` with `results/legacy/README.md` explaining they relied on the superseded 2-row `data/raw/noaa_flare_catalog.csv`.
- **Active honest summary generated:**
  - Created `ml/eval_results/current_evaluation_summary.json` directly from disk artifacts (`86,378` paired rows across 2 days; official NOAA/NCEI overlapping events: `3` C, `1` M, `0` X; `aditya_labels.csv` row tokens `{0: 80433, 1: 1924, 2: 4021}`; `25` SoLEXS-only parquet days / `2,160,000` rows; archived FP diagnostic `22,097` FPs / `0.039177` precision / `0` validation flare windows).
- **Updated API, UI, and documentation:**
  - Updated `ml/main.py`, `frontend/src/App.jsx`, `README.md`, `frontend/README.md`, `PROJECT_ARCHITECTURE.md`, `MODEL_EVALUATION.md`, `SCIENTIFIC_AUDIT.md`, `SCIENTIFIC_METHODOLOGY.md`, `LIMITATIONS_AND_FUTURE_WORK.md`, and `plan.md`.
  - Presented deterministic causal nowcasting (`ml/nowcasting.py`, `ml/live_nowcast.py`) as the **primary** nowcasting method and framed the neural classifier as exploratory only.
  - Added "Data & Evaluation Provenance" in `README.md` and `App.jsx`.
- **Phase 3b Provenance Audit (`docs/MODEL_PROVENANCE.md`):**
  - Catalogued every checkpoint/pickle (`ridge_model.pkl`, `karn_binary_flare_temporal_experiment.pt`, `karn_real_weights_current.pt`, `baseline_*.pkl`, `stage1_flare_detector.pt`, `fusion_stage1.pt`, and `ml/karn_lstm_v2.pth`).
  - Confirmed `ml/karn_lstm_v2.pth` used `goes_flux_combined.csv` + `full_catalog_v2.csv` (DONKI, with synthetic fill when GOES absent), and confirmed **zero evidence of Fermi data/scripts/checkpoints** anywhere in the repo or git history (explicitly listed under "Not included in this repository").

---

## Phase 4: Local Forecast Sanity Backtest (`ml/backtest_forecast.py`)

- Created and ran `ml/backtest_forecast.py` on real `COUNTS` (`solexs_flux`) using sliding 600s windows and a 120s horizon, generating `results/forecast_backtest.json` and `results/forecast_backtest_flare.png`.
- **SoLEXS Parquet (`25` days, `2025-09-01`..`2025-10-03`, `1,962,294` contiguous windows):**
  - Overall: Ridge MAE `6.6161`, RMSE `19.5193`, R² `0.9101` vs Persistence MAE `7.8438`, RMSE `20.5566`, R² `0.9003`.
  - Quiet (`1,780,942`): Ridge `4.6650` / `6.7351` / `0.8504` vs Persistence `5.7721` / `8.0015` / `0.7888`.
  - Flare-active (`181,352`): Ridge `25.7763` / `60.6393` / `0.8397` vs Persistence `28.1885` / `62.7986` / `0.8281`.
  - Late chronological slice (`421,889`): Ridge `10.8047` / `33.0447` / `0.9085` vs Persistence `12.3529` / `34.4383` / `0.9006`.
- **Paired FITS days (`84,221` contiguous windows):**
  - Overall: Persistence `8.6474` / `15.9129` / `0.9932` vs Ridge `10.8535` / `24.7911` / `0.9835` (Ridge improves quiet windows `3.9020` vs `4.8830`, while Persistence is lower error on sharp flare-active segments `26.1497` vs `43.1733`).
- Updated `MODEL_EVALUATION.md` to separate inherited Colab metrics (not reproducible locally) from the local sanity backtest metrics.

---

## Phase 5: Frontend Upgrades & Nowcasting `both = 0` Investigation

- **`ml/main.py`:** Added `window` query parameter (`latest` vs `flare`) to `GET /api/forecast/observations` (returning `window_start`, `window_end`, `target_timestamp`, and the 600-row `solexs_flux` slice) and `GET /api/forecast/backtest` serving `results/forecast_backtest.json`.
- **`frontend/src/components/ForecastPanel.jsx`:** Upgraded with a 600s input + `t+120s` Recharts projection chart, start/end/target timestamps, Persistence vs. Ridge comparison with delta, window selector (`latest` vs `2026-07-30` flare peak), local sanity backtest metrics table, clear provenance text, and Retry handling.
- **`frontend/src/App.jsx`:**
  - Added side-by-side **Nowcasting (T=0s)** and **Forecasting (T+120s)** engine cards on Overview.
  - Added **JUMP TO REAL FLARE EVENT** shortcut (`start_index=15629`, warms 945 samples to `2026-07-30 16:36:14 UTC`, then auto-replays `16:36:54` trigger through recovery in ~15 seconds).
  - Documented the exact verified cause of `both = 0`: all 13 HEL1OS events triggered on `day_20260730` (where SoLEXS max smoothed ratio was `2.98 < 3.0`), and all 3 SoLEXS events triggered on `day_20260801` (where HEL1OS 15s-median stayed `0.0`).
  - Added graceful API-unavailable error state with **Retry Connection** button.

---

## Phase 6: Consolidated Tests, Cleanup, and End-to-End Smoke Test

- **Consolidated tests (`tests/`):**
  - Expanded `tests/test_forecast.py` to cover all validation cases previously in `tmp/test_ridge_integration.py` (`<600` rows, `>600` rows, `NaN`, `Inf`, duplicate timestamps, decreasing timestamps, gap `>2s`, missing model `503`, `solexs_rate`-only rejection, `window=flare`, `/api/forecast/backtest`).
  - Added `tests/test_nowcast.py` covering `/api/nowcasting/*` catalogues, `/api/nowcast/*` replay endpoints, the `start_index=15629` flare-demo jump, and sequential causality invariants from `ml/validate_live_nowcast.py`.
- **Stray files removed (all covered by `tests/` or obsolete):**
  - `debug_nan.py`, `test_output.txt`, `run_tests.py`, `test_forecast_endpoint.py`, `tmp/test_ridge_integration.py` (and empty `tmp/` directory).
- **Verification:** Running consolidated `pytest -q` and final live smoke test across backend (`8001`) and frontend (`5173`).
- **Final verification results:**
  - `.\.venv\Scripts\python.exe -m pytest -q`: **`14 passed`** (`tests/test_forecast.py`, `tests/test_forecast_contract.py`, `tests/test_nowcast.py`).
  - `ml/validate_pipeline.py` (under `scikit-learn==1.9.0`): **`ALL DAY 10 CORE PIPELINE VALIDATION TESTS: SUCCESS (PASS)`**.
  - `frontend` `npm.cmd run lint` & `npm.cmd run build`: **`0` errors** (`dist/` built cleanly).
  - **Live end-to-end smoke test (`127.0.0.1:8001` + `127.0.0.1:5173`):**
    - `GET /api/forecast/status` -> `model_available: true`, `feature: "solexs_flux"`, `units: "counts/s"`.
    - `POST /api/forecast/prediction` (latest window) -> `7.905866010881844 counts/s`.
    - `POST /api/forecast/prediction` (flare-active `2026-07-30` window) -> `896.8078525770713 counts/s`.
    - `POST /api/nowcast/replay/reset?start_index=15629` -> `state=NORMAL`, `cursor=15629`.
    - `POST /api/nowcast/replay/advance?steps=985` -> `helios=NOWCAST TRIGGERED`, `ts=2026-07-30T16:36:54Z`.
    - `GET http://127.0.0.1:5173` -> HTTP `200`.

---

## Final Hardening Pass (Steps 1–5)

- **Step 1 (Honest-Findings Clarity):**
  - Added visible **Honest Findings** note in `frontend/src/components/ForecastPanel.jsx` and `MODEL_EVALUATION.md` detailing where Ridge beats Persistence (quiet windows + 25-day Parquet) vs. where Persistence has lower error (sharp flare-active segments on paired FITS days: `MAE 26.15 vs 43.17 counts/s`).
  - Distinguished `seconds (rows)` (`80,433` Q, `1,924` C, `4,021` M, `0` X) from flare `events` (`3` C, `1` M, `0` X) across UI and docs.
  - Marked Colab metrics (`R² 0.9753`) as *inherited, not reproducible locally*, noted the 25-day Parquet is *date-disjoint* (`2025-09-01`..`2025-10-03` vs `2026-05-08..09`), and described `ml/karn_lstm_v2.pth` / `dataset_v2.py` strictly as *legacy, no saved metrics, not used by the active API*.
- **Step 2 (Demo Reliability & Layout):**
  - Tuned replay jump (`FLARE_DEMO_WARMUP_STEPS = 955`, `steps = 60` at `700ms`): measured end-to-end duration **`11.46s`** (`< 15s`), reaching `COMPLETED_EVENTS: 1`.
  - Added `.metrics-grid.cols-3`, `.metrics-grid.cols-4`, and `.table-wrap` overflow guards in `frontend/src/App.css`.
- **Step 3 (Repo Hygiene):**
  - Ran `npm.cmd install` in `frontend/` (removed 8 unused `@supabase/supabase-js` packages from `package-lock.json`), `npm.cmd run lint` (0 errors), and `npm.cmd run build` (`12.48s`).
  - Removed `tmp/test_ridge.py`, `tmp/__pycache__`, and empty `tmp/`.
  - Audited `git log --all --oneline -- "*.env"`: **0 commits** ever included `.env` files.
  - Added `node_modules/` and `frontend/dist/` to root `.gitignore`.
- **Step 4 (Preflight & Demo Scripts):**
  - Created `scripts/preflight_check.py` (`10/10 checks PASSED`) and `scripts/start_demo.ps1`.
- **Step 5 (Presentation Package):**
  - Created `docs/DEMO_SCRIPT.md`, `docs/VIVA_QA.md`, and `docs/ONE_PAGE_SUMMARY.md`.
