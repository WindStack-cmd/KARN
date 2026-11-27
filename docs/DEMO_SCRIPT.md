# KARN 5-Minute Live Demo Script

**Before starting:** Run `.\scripts\start_demo.ps1` (or launch backend on `8001` and frontend on `5173`) and open `http://127.0.0.1:5173`. Confirm the sidebar footer reads `API connected` with a green dot.

---

## 0:00 – 1:00 | Overview (Two Independent Engines + Data Provenance)
1. **Click:** Start on **Overview**.
2. **Point out:**
   - The top banner and metric cards showing **Primary nowcasting: Causal (T=0)** and **Forecasting: Ridge (T+120s)**.
   - The **Engine 1 (Nowcasting)** and **Engine 2 (Forecasting)** side-by-side cards.
   - The **Data & Evaluation Provenance** card: `2` paired SoLEXS+HEL1OS FITS days (`86,378` synchronized 1s rows), `25` SoLEXS-only Parquet days (`2,160,000` rows), and `3` C, `1` M, `0` X overlapping official NOAA/NCEI flare **events**.
3. **What to say:**
   > "KARN separates real-time causal nowcasting at T=0 from 120-second count-rate forecasting at T+120s. Everything shown here is backed by local Aditya-L1 telemetry and saved artifacts—no synthetic flares, no live-feed spoofing, and no unverified claims."

---

## 1:00 – 2:30 | Nowcasting (Causal Historical Replay)
1. **Click:** **Nowcasting** in the left sidebar.
2. **Point out:** The banner explicitly labels this **HISTORICAL REPLAY** (not a live satellite feed).
3. **Click:** **JUMP TO REAL FLARE EVENT** (blue primary button).
   - *Wait ~11.5 seconds* while it resets to `2026-07-30 16:20:30` (`cursor=15629`), warms up `955` causal baseline samples, and plays the real `16:36:54` HEL1OS trigger through recovery.
   - Point out the **LIVE X-RAY REPLAY** chart showing flux, trailing 900s 20th-percentile background, and detector threshold, plus the **LIVE NOWCAST ALERT** card updating `peak_so_far` and `duration_so_far` without peeking at future peaks.
4. **Scroll down** to **HISTORICAL / OFFLINE ANALYSIS**:
   - Point out `16` master events (`3` SoLEXS on `2026-08-01`, `13` HEL1OS on `2026-07-30`, `0` `BOTH`).
   - Click any row in **MASTER FLARE CATALOGUE** to show the per-event detail card.
5. **What to say:**
   > "At each second, the causal background is computed *before* appending the current sample, so zero future data leaks. Both-source count is zero honestly because HEL1OS triggered 13 times on July 30 while SoLEXS triggered 3 times on August 1."

---

## 2:30 – 4:00 | Forecast (600s COUNTS -> 120s Ahead)
1. **Click:** **Forecast** in the left sidebar (or click **Open 120s Forecast Panel** from Overview).
2. **Point out:**
   - Provenance text: `Ridge Regression, 120s ahead, input: 600s COUNTS (solexs_flux, counts/s)`.
   - Default **Latest contiguous window (`2026-08-01`)**: Persistence `y(t)` vs. Ridge prediction `7.906 counts/s` (and delta).
3. **Switch dropdown:** Select **Flare-active sample window (`2026-07-30` peak)** and watch the chart update (`~896.81 counts/s` forecast at `t+120s`).
4. **Scroll down** to **Local Sanity Backtest Metrics (`results/forecast_backtest.json`)**:
   - Read the **Honest Findings** note: on the date-disjoint 25-day Parquet (`1,962,294` windows), Ridge beats Persistence overall (`MAE 6.62 vs 7.84`, `R² 0.9101 vs 0.9003`), while on sharp flare-active segments of the 2 paired FITS days Persistence has lower MAE (`26.15 vs 43.17 counts/s`).
5. **What to say:**
   > "We fixed an earlier input-unit bug where the derivative `solexs_rate` was passed instead of raw `COUNTS` (`solexs_flux`). We also report our local sanity backtest honestly—including where Persistence beats Ridge on sharp flare rises."

---

## 4:00 – 5:00 | Model Evaluation & Provenance
1. **Click:** **Model Evaluation** in the left sidebar.
2. **Point out:**
   - Official NOAA/NCEI overlapping events (`3` C, `1` M, `0` X) and the bar chart of per-second label counts (`seconds (rows)`: `80,433` Quiet, `1,924` C, `4,021` M, `0` X).
   - Archived exploratory neural classifier diagnostic: `3.92%` flare precision, `22,097` false-positive Quiet windows, `0` validation flare windows (blocking threshold calibration).
3. **What to say:**
   > "Two paired days are not enough for deep-learning generalization, which is why we present the deterministic causal detector as primary and document the neural classifier's false-positive burden transparently."
