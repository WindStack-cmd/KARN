# KARN 5-Minute Live Demo Script

**Before starting:** Run `.\scripts\start_demo.ps1` (or launch backend on `8001` and frontend on `5173`) and open `http://127.0.0.1:5173`. Confirm the sidebar footer reads `API connected` with a green dot.

---

## 0:00 – 1:00 | Overview (Two Independent Engines + Independent 25-Day Validation)
1. **Click:** Start on **Overview**.
2. **Point out:**
   - The top banner and metric cards showing **Primary nowcasting: Causal (T=0)**, **Forecasting: Ridge (T+120s)**, and **Indep. 25d precision (`98.45%`)** alongside the **Independent nowcaster validation** block (`25` days of `2025`, `139` official NOAA events: `83/139` detected, `13/13` M-class, `70/126` C-class with 95% Wilson CIs, `0` X-class, `TSS 0.2410`).
   - Note explicitly: *"Minute-level recall is low because the detector flags the conspicuous core of each flare; exploratory CNN-LSTM is an archived baseline, not used for decisions."*
   - The **Engine 1 (Nowcasting)** and **Engine 2 (Forecasting)** side-by-side cards and **Data & Evaluation Provenance** card.
3. **What to say:**
   > "KARN separates real-time causal nowcasting at T=0 from 120-second count-rate forecasting at T+120s. Everything shown here is backed by local Aditya-L1 telemetry and saved JSON artifacts—no synthetic flares, no live-feed spoofing, and no unverified claims."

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

## 4:00 – 5:00 | Model Evaluation, Research & Methodology
1. **Click:** **Model Evaluation** in the left sidebar.
2. **Point out:**
   - Official NOAA/NCEI overlapping paired-day events (`3` C, `1` M, `0` X) and the grouped bar chart (`Quiet` / `C-class` / `M-class`) per partition (`day_20260730`, `day_20260801`).
   - **Independent nowcaster validation (`25` days of `2025`, `139` NOAA events):** `98.45%` precision (`TP 954, FP 15`), `83/139` (`59.71%`) events detected (`13/13` M-class, `70/126` C-class), median peak lag `+6.0s`, plus the explicit warning that paired 2026 days are in-sample (`NOT INDEPENDENT`) and HEL1OS was evaluated only there (`FAR 0.861`, `1/5` hits, `9` unmatched triggers).
3. **Briefly show:** **Research** (Gate A promotion criteria not met / baseline Ridge retained; Pre-Onset Quiet headline; PRELIMINARY calibration with Always-C baseline) and **About / Methodology** (concise provenance summary).
4. **What to say:**
   > "Two paired days are not enough for deep-learning generalization, so our primary causal detector is backed by independent 25-day validation against official 2025 NOAA catalogs, while every experimental improvement stays isolated in the Research view."
