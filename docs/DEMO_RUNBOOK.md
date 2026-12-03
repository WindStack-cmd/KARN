# KARN Competition Demo Runbook

## 1. Exact Startup Commands (Windows PowerShell)

**Recommended (single launcher):**
```powershell
.\scripts\start_demo.ps1
```

**Manual two-terminal startup (from `c:\Users\DELL\OneDrive\Desktop\KARN`):**
- Terminal 1 — FastAPI backend (`8001`):
  ```powershell
  .\.venv\Scripts\python.exe -m uvicorn ml.main:app --host 127.0.0.1 --port 8001
  ```
- Terminal 2 — React/Vite frontend (`5173`):
  ```powershell
  Set-Location frontend
  npm.cmd run dev -- --host 127.0.0.1 --port 5173
  ```

Open `http://127.0.0.1:5173` and verify the sidebar status indicator reads **`API connected`** with a green dot.

**Pre-demo health check (runs offline + API + 22 pytest checks):**
```powershell
.\.venv\Scripts\python.exe scripts/preflight_check.py
```

---

## 2. Page Order & 5-Minute Talk Track (Verified On-Disk Numbers Only)

### 1) `Overview` (~45 s)
- **What to show:** Top KPI strip + `Independent nowcaster validation (SoLEXS · 25 days of 2025 · 139 official NOAA events)` + Engine 1 / Engine 2 cards.
- **Talk track:**
  - *"KARN separates real-time causal nowcasting at `T=0s` (`ml/nowcasting.py`) from short-horizon count-rate forecasting at `T+120s` (`ml/forecast_inference.py`)."*
  - *"Rather than reporting legacy classifier numbers, Overview highlights independent validation of our unchanged deterministic SoLEXS detector across 25 unseen 2025 days (`34,564` minute bins) against official NOAA NCEI flare reports: `83/139` (`59.71%`, 95% Wilson CI `[51.4%, 67.5%]`) events detected, `98.45%` per-minute precision (`FAR 0.0155`, `TSS 0.2410 [0.2073, 0.2808]`), and **`13/13` (`100.0%`, Wilson CI `[77.2%, 100.0%]`) M-class** recall (`70/126 = 55.6%` C-class, `0` X-class)."*
  - *"Minute-level recall (`POD 0.2415`) is low because the detector flags the conspicuous impulsive core of each flare rather than slow decay tails. The exploratory CNN-LSTM is an archived baseline, not used for decisions."*

### 2) `Nowcasting` (~90 s)
- **What to show:** Click **`JUMP TO REAL FLARE EVENT`**, then scroll to `SOLEXS NOWCAST`, `HEL1OS NOWCAST`, and `MASTER FLARE CATALOGUE`.
- **Talk track:**
  - *"This is explicitly labeled `HISTORICAL REPLAY`—real saved 1-second Aditya-L1 FITS observations processed strictly in chronological order where background excludes current and future samples."*
  - *"`JUMP TO REAL FLARE EVENT` resets to `2026-07-30 16:20:30`, warms up `955` trailing samples, and plays the real `16:36:54` HEL1OS trigger through peak and recovery without peeking ahead."*
  - *"Below, `SOLEXS NOWCAST` shows the `3` triggers on `2026-08-01`—noting transparently that SoLEXS did not trigger on the slow `2026-07-30` M1.9 rise because the trailing 900s baseline kept max ratio at `2.98 < 3.0`—while `HEL1OS NOWCAST` shows `13` triggers on `2026-07-30` (`0` co-triggers within 300s)."*

### 3) `Forecast` (~60 s)
- **What to show:** Default `Latest contiguous window (2026-08-01)` -> switch dropdown to `Flare-active sample window (2026-07-30 peak)` -> scroll to `Local Sanity Backtest Metrics`.
- **Talk track:**
  - *"Ridge regression uses `600s` of raw SoLEXS `COUNTS` (`solexs_flux`, counts/s) to forecast `120s` ahead."*
  - *"On the latest quiet window (`2026-08-01 23:59:46`), latest observation is `8.0` counts/s and Ridge predicts `7.906` (`7.905866010881844`) counts/s. Switching to the `2026-07-30` flare window updates the trace and forecast dynamically."*
  - *"On `results/forecast_backtest.json` across the date-disjoint `25`-day Parquet (`1,962,294` windows), Ridge beats Persistence on quiet windows (`4.67` vs `5.77` MAE) and overall (`6.62` vs `7.84`, R² `0.9101`), while on sharp Paired FITS flares Persistence wins (`26.15` vs `43.17` MAE)."*

### 4) `Model Evaluation` (~45 s)
- **What to show:** Grouped bar chart (`Quiet` / `C` / `M` per partition), `Independent nowcaster validation (SoLEXS, 25 days of 2025, 139 NOAA events)`, and `Flare Detection` comparison if asked.
- **Talk track:**
  - *"Here is the complete independent 25-day SoLEXS validation (`TP 954, FP 15, FN 2,997, TN 30,598`, median peak lag `+6.0s`), alongside an explicit scope warning that the `2` paired 2026 days (`2026-07-30`, `08-01`) are in-sample dev days (`NOT INDEPENDENT`) and HEL1OS was evaluated only there (`FAR 0.861`, `1/5` events, `9` unmatched triggers)."*

### 5) `Research` (~45 s)
- **What to show:** Read-only experimental banner + all 4 panels (`Forecast v2`, `Onset`, `Nowcast eval`, `PRELIMINARY Calibration`).
- **Talk track:**
  - *"All improvements stay isolated in read-only Research (`experiment/max-improvements`): Forecast v2 promotion criteria were not met, so baseline Ridge was retained (`26.57` vs `26.15` Persistence on Paired FITS flares)."*
  - *"For `120s` Flare-ONSET, our headline **`quiet_now_only`** subset (`0.67%` base rate, `20` episodes, excluding already-active flares) reaches `TSS 0.806` (LogReg) and `0.787` (HGB, `BSS +0.157`) vs Persistence `0.000`, at high `FAR ~0.85–0.86` (vs `0.920` all-windows secondary)."*
  - *"Phase 4 `PRELIMINARY` SoLEXS-to-GOES scaling (`147` events, `0 X`) includes the **`always-C` majority baseline (`88.4%` all / `80.4%` holdout)** and per-class breakdown (`Holdout OLS: C 37/37, M 3/9 = 33.3%`; `Huber: M 9/9`)."*

### 6) `About / Methodology` (~15 s)
- **What to show:** Clean methodology summary confirming `Data: Aditya-L1 SoLEXS and HEL1OS; labels: NOAA/NCEI GOES flare reports (2025, 2026). Legacy prototypes are archived and not used. Fermi is not used (future work).`

---

## 3. Fallback Plan if Backend / Browser Fails During Live Demo

1. **Port conflict or stale process (`8001` / `5173`):**
   ```powershell
   Get-NetTCPConnection -LocalPort 8001,5173 -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }
   .\scripts\start_demo.ps1
   ```
2. **Backend slow or unresponsive in browser (`Retry Connection` banner shown):**
   - Run direct API check in PowerShell:
     ```powershell
     .\.venv\Scripts\python.exe -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8001/api/health', timeout=5).read().decode())"
     ```
   - If terminal 1 is missing `.venv`, verify `.venv\Scripts\python.exe` is active (do NOT use global system Python).
3. **Hard-fallback offline visual presentation (zero backend required):**
   - Open saved high-DPI evaluation figures and tables directly from disk:
     - [results/forecast_backtest_flare.png](results/forecast_backtest_flare.png)
     - [results/experiments/forecast_v2_comparison.png](results/experiments/forecast_v2_comparison.png) & `forecast_v2_flare_trace.png`
     - [results/experiments/onset_forecast_skill.png](results/experiments/onset_forecast_skill.png)
     - [results/experiments/nowcast_event_eval.png](results/experiments/nowcast_event_eval.png)
     - [results/experiments/solexs_goes_calibration.png](results/experiments/solexs_goes_calibration.png)
     - [results/experiments/comparison_current_vs_after.md](results/experiments/comparison_current_vs_after.md) and [docs/ONE_PAGE_SUMMARY.md](docs/ONE_PAGE_SUMMARY.md).
