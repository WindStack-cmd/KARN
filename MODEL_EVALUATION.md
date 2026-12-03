# Model Evaluation

## 1. Deployed Default Forecasting (Ridge Regression, 120s Ahead)

### Inherited Colab Handoff Metrics (Inherited, Not Reproducible From Repo-Only Files)
`colab/KARN_Ridge_Backend_Handoff/metadata.json` records metrics for `2026-05-10` (reproduced locally in `results/ridge_reproduction.json` from raw ZIPs stored outside the repo in `C:\Users\DELL\Downloads\`):

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Persistence (Colab metadata) | 15.3870 | 75.3311 | 0.9673 |
| Ridge (Colab metadata) | 12.9455 | 65.4980 | 0.9753 |

### Locally Reproduced Metrics (`ml/backtest_forecast.py` — Local Sanity Backtest)
Evaluates `models/forecast/ridge_model.pkl` on raw `COUNTS` (`solexs_flux`) using sliding `600s -> t+120s` windows (`results/forecast_backtest.json`). Date-disjoint from Colab training (`2026-05-08..09`), labeled a **local sanity backtest** because Colab raw files are external to the repo. Flare-active windows: `max(600s) >= 120.0` or `target >= 120.0 counts/s`.

| Dataset / Slice | Windows | Persistence MAE / RMSE / R² | Ridge MAE / RMSE / R² |
|---|---:|---|---|
| SoLEXS Parquet (25d Overall) | 1,962,294 | `7.8438` / `20.5566` / `0.9003` | **`6.6161`** / **`19.5193`** / **`0.9101`** |
| SoLEXS Parquet — Quiet windows | 1,780,942 | `5.7721` / `8.0015` / `0.7888` | **`4.6650`** / **`6.7351`** / **`0.8504`** |
| SoLEXS Parquet — Flare-active windows | 181,352 | `28.1885` / `62.7986` / `0.8281` | **`25.7763`** / **`60.6393`** / **`0.8397`** |
| Paired FITS (`2026-07-30` & `08-01`) Overall | 84,221 | **`8.6474`** / **`15.9129`** / **`0.9932`** | `10.8535` / `24.7911` / `0.9835` |
| Paired FITS — Quiet windows | 69,313 | `4.8830` / `6.7552` / `0.8276` | **`3.9020`** / **`5.5103`** / **`0.8853`** |
| Paired FITS — Flare-active windows | 14,908 | **`26.1497`** / **`34.9052`** / **`0.9856`** | `43.1733` / `57.7143` / `0.9608` |

**Honest Findings:** On `results/forecast_backtest.json`, Ridge beats Persistence on quiet windows (`MAE 4.6650` vs `5.7721` on 25d Parquet; `3.9020` vs `4.8830` on Paired FITS) and across the 25d Parquet flare-active slice (`25.7763` vs `28.1885`), **while Persistence is lower-error on sharp flare-active segments of the Paired FITS days (`MAE 26.1497` vs `43.1733`, `RMSE 34.9052` vs `57.7143`)**.

---

## 2. Experimental Forecast v2 & Promotion Status (`results/experiments/forecast_v2.json`)

Evaluated on strictly chronological Parquet splits (`17` train days `2025-09-01..18`, `4` val days `2025-09-19..25`, `4` test days `2025-09-30..10-03`, `337,659` test windows) and out-of-time Paired FITS (`2026-07-30`, `2026-08-01`, `84,221` windows). Validation winner: `ridge_eng_logdelta`. Day-block bootstrap 95% CIs (`B=1000, seed=42`).

| Test Set | Segment (Windows) | Persistence MAE | Current Ridge MAE | `ridge_log1p` MAE (R²) | `ridge_eng_logdelta` MAE (R²) | `hgb_eng_logdelta` MAE (R²) | `mlp_eng_logdelta` MAE (R²) |
|---|---|---:|---:|---:|---:|---:|---:|
| Parquet Test | Overall (`337,659`) | `13.56` | `11.99` | **`11.42`** (`0.8897`) | `12.17` (`0.8808`) | `12.03` (`0.8845`) | `14.06` (`0.7855`) |
| Parquet Test | Quiet (`261,431`) | `7.62` | `6.39` | `5.87` (`0.7848`) | `5.85` (`0.7885`) | `5.89` (`0.7792`) | **`5.83`** (`0.7884`) |
| Parquet Test | Flare-active (`76,228`) | `33.93` | `31.20` | **`30.44`** (`0.8189`) | `33.85` (`0.8037`) | `33.09` (`0.8103`) | `42.27` (`0.6420`) |
| Parquet Test | Onset (`5,019`) | `139.06` | `130.33` | `134.78` (`0.2362`) | `127.51` (`0.3465`) | `130.97` (`0.1947`) | **`126.13`** (`0.1911`) |
| Paired FITS | Overall (`84,221`) | `8.65` | `10.85` | **`7.75`** (`0.9925`) | `9.99` (`0.9815`) | `8.04` (`0.9906`) | `23.66` (`0.7591`) |
| Paired FITS | Quiet (`69,313`) | `4.88` | `3.90` | `3.70` (`0.8944`) | `3.69` (`0.8947`) | `3.68` (`0.8977`) | **`3.64`** (`0.9003`) |
| Paired FITS | Flare-active (`14,908`) | **`26.15`** | `43.17` | `26.57` (`0.9831`) | `39.26` (`0.9558`) | `28.30` (`0.9782`) | `116.72` (`0.4059`) |
| Paired FITS | Onset (`110`) | `39.18` | `32.98` | `32.29` (`0.2745`) | `32.90` (`0.2615`) | **`26.61`** (`0.4473`) | `28.90` (`0.4126`) |

**Promotion criteria not met, baseline Ridge retained (`gate_a.passed = false`, FAILED):** Neither `ridge_eng_logdelta` nor any v2 variant beat BOTH Persistence and Current Ridge on flare-active windows in BOTH test sets (`ridge_log1p` missed Persistence on Paired FITS flare-active by `+0.42 counts/s`, `26.57` vs `26.15`, and raised Parquet overall RMSE `39.92` vs `36.69`). All `models/forecast_v2/` regression models remain isolated from the deployed API.

---

## 3. Experimental Probabilistic 120s Flare-ONSET (`results/experiments/onset_forecast.json`)

**Pre-Registered Event Rule (Training Days Only):** Sustained `30s` exceedance of `max(3.0 * quiet_bg_900s, 70.00)` inside `(t, t+120s]`, where `70.00 counts/s` is the 95th percentile of training quiet samples (`<120`). Training base rate `pi_train = 0.008333` (`39` episodes; `7` val episodes). Validation-tuned TSS thresholds (`tau = 0.01122` LogReg, `0.000583` HGB) applied once to test:

- **Headline Result — Pre-Onset Quiet Subset (`quiet_now_only`, `331,126` windows, `20` test episodes, `2,203` positives, base rate `0.67%` = `0.006653`):**
  - Persistence Rule scores `TSS = 0.0000` (it never alarms before a flare starts).
  - `LogReg (bal + Bayes cal)`: **`TSS = 0.8064`** (`[0.6613, 0.9447]`), `POD = 0.8402`, `POFD = 0.0339`, **`FAR = 0.8575`**, `HSS = 0.2350`, `BSS = -0.4275`.
  - `HGB Classifier`: **`TSS = 0.7866`** (`[0.6682, 0.9075]`), `POD = 0.8175`, `POFD = 0.0309`, **`FAR = 0.8495`**, `HSS = 0.2457`, **`BSS = +0.1571`**.
- **Secondary Result — All Windows (`all_windows`, `337,659` windows, `8,248` positives; includes windows during already-ongoing flares):**

| Test Set / Slice | Model | TSS `[95% CI]` | HSS | POD / POFD / FAR | Brier / BSS |
|---|---|---|---:|---|---|
| **Parquet Test — Pre-Onset Quiet (HEADLINE)** | LogReg / HGB | **`0.8064`** `[0.6613, 0.9447]` / `0.7866` `[0.6682, 0.9075]` | `0.2350` / `0.2457` | `0.8402` / `0.0339` / `0.8575` (LR); `0.8175` / `0.0309` / `0.8495` (HGB) | `0.00944` (`-0.4275`) / `0.00557` (`+0.1571`) |
| Parquet Test — All windows (Secondary, `20` ep.) | Persistence Rule | `0.7314` `[0.6033, 0.7831]` | `0.8139` | `0.7329` / `0.0015` / `0.0747` | — |
| Parquet Test — All windows (Secondary) | Climatology (`0.008333`) | `0.0000` | `0.0000` | `0.0000` / `0.0000` / `0.0000` | `0.02409` / `0.0000` |
| Parquet Test — All windows (Secondary) | LogReg (bal + Bayes cal) | `0.9202` `[0.8479, 0.9604]` | `0.5529` | `0.9554` / `0.0352` / `0.5956` | `0.01068` / `0.5567` |
| Parquet Test — All windows (Secondary) | HGB Classifier | `0.8924` `[0.8223, 0.9527]` | `0.5627` | `0.9243` / `0.0320` / `0.5802` | **`0.00872`** / **`0.6379`** |
| Paired FITS (`2`d) | LogReg / HGB | Undefined (`0` pos. ep.) | `0.0000` | POFD `0.0277` / `0.0207` | BSS `-67.88` / `-10.00` |

**Gate B Result — PASSED (`passed = true`, surfaced read-only in Research UI):** Matched day-block CI lower bounds of `TSS_model - TSS_persistence` on Parquet Test are `+0.1638` (LogReg) and `+0.0687` (HGB) `> 0`. Honest caveats: small sample (`20` test episodes), high `FAR ~58-60%` overall and `~85-86%` pre-onset quiet (`15.0%` of HGB / `14.3%` of LogReg alerts are true positives) at TSS-optimal thresholds, rule misses slow `2026-07-30` M1.9 rise, and both rule and causal features share the trailing `900s` quiet baseline (`results/experiments/onset_circularity_audit.json`: `1,123/2,203` = `51.0%` of pre-onset quiet positives already exceed threshold at `t`, and `1,840/2,203` = `83.5%` cross threshold within `30s` of `t`; see `docs/VIVA_QA.md`).

---

## 4. Primary Causal Nowcaster Evaluation (`results/experiments/nowcast_event_eval.json`)

Thresholds in `ml/nowcasting.py` (`phase-a-1.0`, `SOLEXS ratio=3.0 / excess=12.0`, `HEL1OS ratio=4.0 / excess=15.0`) are completely **unchanged**. Evaluated on observed 1-minute bins overlapping official NOAA C/M/X `[start, end] +/- 300s`:

| Benchmark & Independence | Track | TP / FP / FN / TN (min) | Min POD | Min FAR (ratio) | Minute-level Precision (flagged min in NOAA windows) | Min TSS `[95% CI]` | Min HSS `[95% CI]` | Event Hits |
|---|---|---|---:|---:|---:|---|---|---|
| **3b 25d Parquet (INDEPENDENT)** | SoLEXS | `954 / 15 / 2997 / 30598` | `0.2415` `[0.2076, 0.2810]` | `0.0155` `[0.0049, 0.0300]` | **`98.45%`** | `0.2410` `[0.2073, 0.2808]` | `0.3589` `[0.3145, 0.4106]` | **`83/139` (`59.71%`)** |
| **3a Paired FITS (NOT INDEPENDENT — in-sample dev days)** | SoLEXS | `34 / 0 / 190 / 1216` | `0.1518` | `0.0000` | `100.00%` | `0.1518` | `0.2321` | `4/5` (`4/4 C, 0/1 M`) |
| **3a Paired FITS (NOT INDEPENDENT — in-sample dev days)** | HEL1OS | `33 / 205 / 191 / 1011` | `0.1473` | `0.8613` | `13.87%` | `-0.0213` | `-0.0207` | `1/5` (`1/1 M`, `9` unmatched) |
| **3a Paired FITS (NOT INDEPENDENT — in-sample dev days)** | Either | `67 / 205 / 157 / 1011` | `0.2991` | `0.7537` | `24.63%` | `0.1305` | `0.1200` | `5/5` |

**Independent 25d Parquet Event Breakdown (2025, `139` NOAA events, median peak lag `+6.0s`, causal trigger lag `451.0s`):**
- **Overall:** `83/139` (`59.71%`, 95% Wilson CI `[51.4%, 67.5%]`); `1` of `82` detected events had no NOAA match.
- **M-class:** `13/13` (`100.0%`, 95% Wilson CI `[77.2%, 100.0%]`).
- **C-class:** `70/126` (`55.6%`, 95% Wilson CI `[46.8%, 63.9%]`).
- **X-class:** `0` X-class events observed in the data.
- **Note:** Minute-level recall (`POD 0.2415`) is low because the detector flags the conspicuous peak segment rather than long flare decay tails. **The 2 paired 2026 days (`2026-07-30`, `2026-08-01`) are in-sample for the detector parameters (`NOT INDEPENDENT`), and HEL1OS was evaluated only on those 2 days.**

---

## 5. PRELIMINARY SoLEXS-to-GOES Calibration (`results/experiments/solexs_goes_calibration.json`)

Matched **`147` official NOAA events** (`142` from 25d 2025 Parquet + `5` from 2026 Paired FITS: **`3 B_or_below, 130 C, 14 M, 0 X`**; observed range `1.0..1772.0 counts/s`, `7.73e-07..2.72e-05 W/m²` up to `M2.7`):
- **Majority-Class Baseline (`Always-C`):** `130/147` (**`88.4%`**) across all matched events; `37/46` (**`80.4%`**) on the chronological holdout test set.
- **Chronological Split (`<= 2025-09-23` fit `n=101` [`3 B, 93 C, 5 M`] -> later holdout `n=46` [`37 C, 9 M`]):**
  - OLS (`slope 0.6088`, `t`-CI95 `[0.5447, 0.6730]`): holdout `MAE_log10 = 0.0705` (`1.18x` flux factor), `R² = 0.9107`, class accuracy **`86.96%`** (`40/46` vs `80.4%` Always-C; **per-class:** `C 37/37 = 100.0%`, `M 3/9 = 33.3%`).
  - Huber (`slope 0.7799`): holdout `MAE_log10 = 0.0296` (`1.07x` factor), `R² = 0.9878`, class accuracy **`100.0%`** (`46/46`; **per-class:** `C 37/37 = 100.0%`, `M 9/9 = 100.0%`).
- **LOOCV (`n=147` vs `88.4%` Always-C):**
  - OLS `MAE_log10 = 0.0573` (`1.14x`), `R² = 0.8226`, class accuracy **`95.92%`** (`B 0/3 = 0.0%`, `C 129/130 = 99.2%`, `M 12/14 = 85.7%`).
  - Huber `MAE_log10 = 0.0421` (`1.10x`), `R² = 0.8412`, class accuracy **`96.60%`** (`B 1/3 = 33.3%`, `C 128/130 = 98.5%`, `M 13/14 = 92.9%`).
- **Small-sample & extrapolation limits:** `fit:M` (`n=5 < 8`) and `B_or_below` (`n=3 < 8`) are not statistically meaningful; **`n_X = 0`**, so X-class claims or extrapolation above `M2.7` / `1772 counts/s` are strictly invalid. Kept out of default API classifier.

---

## 6. Exploratory Neural Classifier (Archived Legacy Diagnostic) & What Remains Unvalidated

- **Exploratory CNN-LSTM (`karn_binary_flare_temporal_experiment.pt`):** Legacy archived run (`results/legacy/`) had `0` validation flare windows, `22,097` FP Quiet test windows (`0.0392` precision), and mean `P(Flare) = 0.8357` (`0.836`) on false positives. On the latest quiet observation (`2026-08-01T23:59:46`, `solexs_flux = 8.0 counts/s`, `Quiet`), the exploratory model outputs `Flare` (`84.98%`) while the primary causal detector remains `NORMAL`. Archived baseline only, not used for decisions. `data/processed/aditya_labels.csv` under official NOAA 2026 covers `80,433` Quiet, `1,924` C, `4,021` M, `0` X `seconds (rows)` (`3` C, `1` M, `0` X events).
- **Still Unvalidated:** X-class flare detection/calibration (`0` real X events), universal `"predicts all flare classes"` capability, `24h` solar flare forecasting (lacks HMI/SHARP magnetograms and multi-year paired coverage), and live PRADAN/ISSDC operational telemetry streaming.
