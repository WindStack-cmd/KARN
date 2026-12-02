# KARN Viva & Invigilator Q&A

Concise, evidence-backed answers grounded strictly in repository files and saved evaluation JSONs.

### 1. What data sources and amounts are actually in this repository?
- **Paired Aditya-L1 SoLEXS + HEL1OS FITS (`data/raw/day_20260730/`, `day_20260801/`):** `2` days (`86,378` synchronized 1s rows: `43,191` + `43,187`).
- **Official NOAA/NCEI 2026 Flare Report (`data/official/noaa_ncei_goes_flare_report_2026.csv`):** Overlaps `3` C-class (`C1.0`, `C1.9`, `C2.5`), `1` M-class (`M1.9`), and `0` X-class usable events with valid end times (plus `1` event `C2.0` at `20:02` missing `end_time` in NCEI) across those 2 paired days (`aditya_labels.csv` per-second tokens: `80,433` Quiet, `1,924` C, `4,021` M, `0` X `seconds (rows)`).
- **SoLEXS-only Explorer Parquet (`data/raw/solexs_explorer/SoLEXS_dataset.parquet`):** `25` dates (`2025-09-01` to `2025-10-03`, `2,160,000` rows, `COUNTS` only).
- **Official NOAA/NCEI 2025 Flare Report (`data/official/noaa_ncei_goes_flare_report_2025.csv`):** Retrieved `2026-11-27T13:05:42Z` from NOAA NCEI (`3,280` rows in 2025; `237` events in `2025-09-01`..`2025-10-03`: `210` C, `24` M, `3` B, `0` X).

### 2. What leakage safeguards are enforced?
- Rolling mean/std features in `ml/feature_engineering.py` use `closed='left'`; Phase 1/2 causal features in `ml/exp_common.py` only access indices `<= t` and reset at gap/day boundaries.
- Experimental regression & onset splits (`ml/exp_forecast_v2.py`, `ml/exp_onset_forecast.py`) split chronologically by whole DAY (`17` train / `4` val / `4` test + `2` paired OOT), never shuffling windows; hyperparameters and thresholds are frozen on validation before touching test once.
- In `ml/live_nowcast.py`, the 900s 20th-percentile background is computed *before* appending the current smoothed value.

### 3. Why is the deterministic causal nowcaster primary instead of the CNN-LSTM classifier?
Because `2` paired days are insufficient for supervised deep-learning generalization, whereas the deterministic causal detector (`ml/nowcasting.py`) requires no label training and achieves `98.45%` per-minute precision (`FAR 0.0155`) and `13/13` M-class recall across `25` unseen days (`results/experiments/nowcast_event_eval.json`).

### 4. Why does the exploratory classifier output `Flare` (`84.98%`) on the latest quiet window (`2026-08-01 23:59:46`), and why is its archived precision only `3.92%`?
At the latest timestamp (`2026-08-01 23:59:46`), actual `solexs_flux` is quiet (`8.0` counts/s, `Quiet` class `0`), and the primary causal detector is **`NORMAL`** (`smoothed 8.0`, `background 9.0`, `threshold 27.0`). Yet the archived CNN-LSTM predicts `Flare` (`84.98%`). In `results/legacy/eval_results/temporal_binary_eval_metrics.json` and `ml/main.py` (`/api/evaluation/false-positives`), `21:1` class weighting penalized missed flares ~41× more than false alarms with `0` validation flare windows, producing `22,097` false-positive Quiet windows (`3.92%` / `0.0392` precision, `0.4880` accuracy) whose mean false-positive `P(Flare)` is **`0.836`** (`0.835741`). Thus `84.98%` on a quiet row matches its documented false-positive behavior—which is why the exploratory classifier is never used for decisions.

### 5. Why did you archive old evaluation files to `results/legacy/`?
They used a superseded 2-row catalog listing an unverified `2026-08-01` X-flare (`901` windows). Official NOAA NCEI data confirms `0` X-class events on `2026-08-01`.

### 6. Why did the SoLEXS detector miss the slow `2026-07-30` M1.9 flare rise?
In `ml/nowcasting.py`, SoLEXS compares 15s smoothed flux against a **trailing 900s (15-minute) 20th-percentile baseline** requiring `ratio >= 3.0` (`minimum_excess = 12.0` counts/s) sustained for `30s`. During the slow, multi-hour `2026-07-30` ramp (`15:53..17:00 UTC`), the trailing 900s 20th-percentile window gradually rises along with the slow X-ray increase, keeping SoLEXS's peak ratio at **`2.98`** (`2.984 < 3.0`), just short of triggering. A clean algorithmic improvement for future work is **freezing baseline updates during elevated excursions/active events**; we intentionally **did not** apply that fix here because detector parameters are frozen and our independent 25-day validation (`results/experiments/nowcast_event_eval.json`) relies on evaluating those exact frozen thresholds unchanged.

### 7. Why is HEL1OS per-minute FAR `0.861` (`~0.86`) on the 2 paired days?
On `phase_3a_paired_days`, HEL1OS achieved `FAR = 0.8613` (`33 TP, 205 FP`), `1/5` official event hits (`M1.9`), and `9` unmatched triggers on `2026-07-30` (`2,936s` total duration, `1,170` MAD anomaly samples, including `HEL-20260730T175028-004` spanning `9,482s`). Critically, **HEL1OS was evaluated ONLY on those 2 in-sample paired development days** (the 25-day Parquet contains SoLEXS only, so HEL1OS lacks independent multi-day testing). Without Aditya-L1 Level-0 housekeeping or particle flags, the physical causes of the 9 unmatched HEL1OS excursions (sub-GOES HXR microflares, `1.0` counts/s floor clamping sensitivity, or unmodeled particle/background drift) remain unverified hypotheses.

### 8. Why does M-class `13/13` (`100%`) have a wide 95% Wilson CI (`[77.2%, 100.0%]`)?
Across the 25 unseen 2025 Parquet days, SoLEXS covered **`13` M-class** and `126` C-class (`0` X-class) official NOAA flares. Even at `13/13` (`100.0%`), small binomial sample size (`n = 13`) produces wide finite-sample uncertainty under the 95% Wilson score interval (`[77.2%, 100.0%]`), compared with `C`-class (`70/126 = 55.6%`, Wilson CI `[46.8%, 63.9%]`) and combined (`83/139 = 59.71%`, CI `[51.4%, 67.5%]`). On per-minute bins, recall is low (`POD 0.2415`) because the detector flags the conspicuous impulsive core of each flare (`98.45%` per-minute precision, `+6.0s` median peak lag) rather than extended decay tails.

### 9. Why did Forecast v2 not get promoted (promotion criteria not met, baseline Ridge retained)?
On `results/experiments/forecast_v2.json`, pre-registered Gate A criteria required beating BOTH Persistence and Current Ridge on flare-active windows in BOTH test sets without degrading overall MAE beyond `+2%`:
- Validation selected `ridge_eng_logdelta`, which worsened overall Parquet Test MAE (`12.17` vs `11.99` Current Ridge, R² `0.8808` vs `0.9069`).
- Simple `ridge_log1p` cut MAE vs Current Ridge on both test sets (`11.42` vs `11.99` on Parquet; `7.75` vs `10.85` overall and `26.57` vs `43.17` flare-active on Paired FITS), yet still **trailed Persistence (`26.15`) by `+0.42` counts/s on Paired FITS flare-active windows** and increased overall Parquet Test RMSE (`39.92` vs `36.69`). On Parquet flare-active, the day-block CI vs Current Ridge (`[−2.10, +2.32]`) also crossed zero. We kept baseline Ridge in production rather than cherry-picking or deploying after the fact.

### 10. Why does Persistence beat Ridge on sharp flare-active segments of the Paired FITS days?
Ridge beats Persistence on quiet windows (`MAE 4.6650` vs `5.7721` on 25d Parquet; `3.9020` vs `4.8830` on Paired FITS) and 25d Parquet flare-active windows (`25.7763` vs `28.1885`), because linear damping tracks gradual trends and smooth decay cleanly. On sharp impulsive rises (`2026-07-30`), linear filtering lags sudden acceleration by ~120s (`43.1733` vs `26.1497` MAE). Univariate soft X-ray history alone lacks magnetic free-energy predictors needed to anticipate steep eruptions 120s ahead.

### 11. Onset forecasting: why report `quiet_now_only` TSS (`0.8064` / `0.7866`) as headline instead of `all_windows` TSS `0.9202`, and why is FAR `~0.60–0.86`?
- **`all_windows` (`0.9202` LogReg, `0.8924` HGB) vs. headline `quiet_now_only` (`0.8064` LogReg, `0.7866` HGB):** `all_windows` includes `6,533` windows where a 30s sustained exceedance is **already active** at forecast time `t` (where `Persistence Rule` alone scores `TSS 0.7314` / `HSS 0.8139`). Restricting to **`quiet_now_only`** (`331,126` windows, `20` episodes, `2,203` positives, `0.67%` base rate, where Persistence scores **`TSS 0.0000`**) isolates genuine transitions out of quiet state: LogReg reaches `TSS 0.8064` (`[0.6613, 0.9447]`, `BSS -0.4275`) and HGB reaches `TSS 0.7866` (`[0.6682, 0.9075]`, `BSS +0.1571`).
- **Why FAR is high (`~0.60` all-windows; `~0.85–0.86` pre-onset quiet):** Positive onset rate is very rare (`2.44%` all windows, `0.67%` pre-onset quiet). Choosing threshold `tau` (`0.01122` LogReg, `0.000583` HGB) to maximize `TSS = POD - POFD` heavily prioritizes catching rare rises (`POD 81.8%–95.5%`), inevitably flagging minor fluctuations (`FAR 0.5956` / `0.5802` overall; `0.8575` / `0.8495` pre-onset quiet) and yielding lower `HSS` (`0.55–0.56` vs `0.8139` Persistence overall).
- **Important baseline-circularity / overlap audit (`ml/exp_onset_forecast.py` & `ml/exp_common.py`):** While there is **zero temporal future leakage** (all features strictly use indices `<= t`, labels use `(t, t+120s]`), both the target threshold `max(3.0 * trailing_900s_q20, 70.0)` and the engineered baseline features (`quiet_baseline_900`, `excess_over_baseline`, `log_ratio_last_baseline`) share the **exact same `trailing_900s_q20` quiet baseline**. Empirically on Parquet Test `quiet_now_only`, `1,123` of `2,203` positive windows ALREADY have `COUNTS[t] >= threshold(t)` for `<30` seconds (early ramp still building toward the `30s` requirement). Exogenous prediction of official NOAA start times without shared-baseline definition remains future work.

### 12. Why does Phase 4 calibration accuracy need the `always-C` majority baseline (`~88%`) and per-class breakdown?
In `results/experiments/solexs_goes_calibration.json` (`N=147`: `3 B_or_below, 130 C, 14 M, 0 X`), C-class makes up **`130/147 = 88.4%`** of all events (`37/46 = 80.4%` of chronological holdout). Thus a trivial **`always-C` classifier** gets `88.4%` overall (`80.4%` holdout) without learning any intensity scaling:
- On holdout (`n=46`), OLS reaches `86.96%` overall (`C 37/37 = 100.0%`, but only **`M 3/9 = 33.3%`**); Huber reaches `100.0%` (`C 37/37 = 100.0%`, `M 9/9 = 100.0%`), improving `M`-class separation on just `9` holdout M flares (`train:M n=5 < 8`).
- On LOOCV (`n=147`), OLS gets `95.92%` (`B 0/3 = 0.0%`, `C 129/130 = 99.2%`, `M 12/14 = 85.7%`) and Huber gets `96.60%` (`B 1/3 = 33.3%`, `C 128/130 = 98.5%`, `M 13/14 = 92.9%`). It remains strictly **`PRELIMINARY`** with `0` X-class events observed (`max M2.7`, `1,772 counts/s`).

### 13. How many X-class events exist across ALL datasets, and can KARN classify every flare (`C/M/X`)?
**Zero (`0`) real X-class events** exist in any Aditya-L1 telemetry we evaluated (`0` on `2026-07-30` & `08-01`, and `0` in `2025-09-01..2025-10-03` SoLEXS Parquet). KARN **cannot** classify every flare (`C/M/X`): the primary nowcaster outputs algorithmic *relative-intensity* categories (`low/medium/high`), and Phase 4 empirical flux scaling is preliminary, unvalidated for `X`-class (`n_X = 0`), and not wired into the production API.

### 14. Did you use Fermi data? What happened to `ml/karn_lstm_v2.pth`?
- **No Fermi data** exists anywhere in the repo (Fermi is future work).
- `ml/karn_lstm_v2.pth` is an archived GOES/DONKI prototype (`ml/dataset_v2.py` synthesized Gaussian windows where GOES data was absent), has no saved metrics JSON, and is never loaded by the active API.

### 15. Why does loading `ridge_model.pkl` emit an `InconsistentVersionWarning`, and why does Replay say `"HISTORICAL REPLAY"`?
`ridge_model.pkl` was serialized in `scikit-learn 1.6.1` while `.venv` runs `1.9.0`; prediction on the latest window (`7.905866010881844` counts/s) is verified identical across both versions. Replay is explicitly labeled `HISTORICAL REPLAY` because no live PRADAN/ISSDC Aditya-L1 feed exists in this repo.
