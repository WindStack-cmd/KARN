# Experiment Log (`experiment/max-improvements`)

Branch: `experiment/max-improvements` (branched from `main`, pre-experiment tag `demo-freeze-pre-experiment-2026-11-27`).
Rule: zero changes merged to `Authors` or `main` in this session; no synthetic data; no test-set tuning; default API/UI behavior unchanged unless explicitly gated & opt-in.

---

## Phase 0 — Setup, Baselines, and Shared Utilities

### Environment & Isolation Verification
- Verified clean working tree on `main`, created local safety tag `demo-freeze-pre-experiment-2026-11-27`, and switched to branch `experiment/max-improvements`.
- Confirmed `..\KARN_MODEL_BACKUP_2026-11-27` exists (`ml/`, `models/`, `results/`, `backup_manifest.txt`).
- Installed runtime confirmed: `scikit-learn 1.9.0`, `numpy 2.5.2`, `pandas 3.0.5`, `scipy 1.18.1`, `torch 2.13.0+cpu`.
- Audited `data/raw/solexs_explorer/SoLEXS_dataset.parquet`: 25 dates (`2025-09-01`..`2025-10-03`), 2,160,000 rows (`86,400` rows/day, 1s `TIME` grid with `146,488` `NaN` counts and zero sub-day time-step jumps other than `1s`).

### Leakage & Provenance Audit
- **Nowcaster threshold origin (`ml/nowcasting.py`, git log):** `SOLEXS_PARAMETERS` (`ratio_threshold=3.0`, `minimum_excess=12.0`) and `HEL1OS_PARAMETERS` (`ratio_threshold=4.0`, `minimum_excess=15.0`) were introduced in commit `a61045d` (`2026-08-30`) alongside the two paired FITS days (`2026-07-30`, `2026-08-01`), before `SoLEXS_dataset.parquet` (`2025-09-01`..`2025-10-03`) existed in the repo. Commit `fa339f3` (`2026-09-03`) later fixed a future-floor leak and gap-handling in smoothing/baseline calculation without altering threshold constants. Therefore:
  - Paired-day (`2026-07-30`, `2026-08-01`) nowcaster evaluation results are labeled **NOT INDEPENDENT** (thresholds were developed when those 2 days were the primary dataset).
  - 25-day Parquet (`2025-09-01`..`2025-10-03`) SoLEXS evaluation (Phase 3b, if NOAA 2025 ground truth is obtainable) is **date-disjoint / independent** of both those paired-day thresholds and the Colab Ridge (`2026-05-08..09`) training window.
- **Colab Ridge training overlap:** `colab/KARN_Ridge_Backend_Handoff/metadata.json` states training dates `2026-05-08`, `2026-05-09` and test date `2026-05-10`. Both our 25-day Parquet (`2025-09-01`..`2025-10-03`) and paired FITS days (`2026-07-30`, `2026-08-01`) are date-disjoint from `2026-05-08..10`.

### Files Created in Phase 0
- `results/experiments/current_reference.json` — snapshot of current `results/forecast_backtest.json`, `ml/eval_results/current_evaluation_summary.json`, `data/processed/nowcasting/nowcasting_summary.json`, `colab/KARN_Ridge_Backend_Handoff/metadata.json`, `results/ridge_reproduction.json`, and leakage audit metadata.
- `ml/exp_common.py` — chronological day splitter, contiguous 1s window builder (`600s` -> `t+120s`), regression/contingency/skill metrics (`MAE`, `RMSE`, `R2`, `POD`, `POFD`, `FAR`, `Precision`, `CSI`, `TSS`, `HSS`, `Brier`, `BSS`, reliability table), day-block bootstrap CIs, and leakage audit utilities.

---

## Phase 1 — Forecast v2 (120s-Ahead Count Rate Regression) & Gate A

### Experimental Design
- **Splits (`SoLEXS_dataset.parquet`, `2025-09-01`..`2025-10-03`):** Train = 17 days (`2025-09-01`..`2025-09-18`, `1,312,403` windows), Validation = 4 days (`2025-09-19`..`2025-09-25`, `312,232` windows), Test Set 1 = 4 days (`2025-09-30`..`2025-10-03`, `337,659` windows).
- **Out-of-Time Test Set 2:** Paired FITS (`2026-07-30`, `2026-08-01`, `84,221` windows; never trained on). Notice `Paired FITS` has only 2 days, so day-block bootstrap (`B=1000`, `seed=42`) draws from 3 distinct day pairs and produces coarse CIs.
- **Bug Fixed During Phase 1:** `load_paired_fits_series` in `ml/exp_common.py` initially divided `timestamp.astype("int64")` by `10**9`, which failed under pandas `3.0.5` (`datetime64[us, UTC]` uses microseconds, not nanoseconds). Replaced with `(timestamp - UTC_EPOCH).dt.total_seconds().round()` and verified exact parity (`84,221` windows across runs `[4351, 38840]` and `[43187]`).
- **Training-Only Onset Definition:** `y(t+120)/max(y(t),1) >= 1.5 AND y(t+120) > 70.00` (where `70.00` is the 95th percentile of training quiet rows `< 120.0 counts/s`).
- **Models Evaluated (`seed=42`, tuned strictly on Validation):**
  - `ridge_log1p` (`alpha=1.0` selected on val; fitted on all `1.31M` training rows via exact float64 sufficient statistics -> `models/forecast_v2/ridge_log1p.pkl`).
  - `ridge_eng_logdelta` (`alpha=10000.0` selected on val; 50 causal features predicting `log-delta` -> **validation winner**, `models/forecast_v2/ridge_eng_logdelta.pkl`).
  - `hgb_eng_logdelta` (`HistGradientBoostingRegressor`, `squared_error`, `max_iter=200`, `max_leaf_nodes=63`, `lr=0.05`, `min_samples_leaf=100`, `l2=5.0` -> `models/forecast_v2/hgb_eng_logdelta.pkl`).
  - `mlp_eng_logdelta` (Stretch: seeded PyTorch 2-hidden-layer 64-unit SiLU MLP with SmoothL1 loss and early stopping on val epoch 2 -> `models/forecast_v2/mlp_eng_logdelta.pt`).

### Key Results (`results/experiments/forecast_v2.json`)
- **Parquet Test (`337,659` overall / `261,431` quiet / `76,228` flare_active / `5,019` onset):**
  - Overall MAE: Persistence `13.56`, Current Ridge `11.99`, `ridge_log1p` **`11.42`** (95% CI diff vs Current Ridge `[-1.08, -0.03]`), `ridge_eng_logdelta` `12.17`, `hgb_eng_logdelta` `12.03`, `mlp_eng_logdelta` `14.06`.
  - Flare-Active MAE: Persistence `33.93`, Current Ridge `31.20`, `ridge_log1p` **`30.44`** (beats both!), `ridge_eng_logdelta` `33.85`, `hgb_eng_logdelta` `33.09`.
  - Onset MAE: Persistence `139.06`, Current Ridge `130.33`, `ridge_eng_logdelta` `127.51` (`R2 0.3465`), `mlp_eng_logdelta` **`126.13`**.
- **Paired FITS Test (`84,221` overall / `69,313` quiet / `14,908` flare_active / `110` onset):**
  - Overall MAE: Persistence `8.65`, Current Ridge `10.85`, `ridge_log1p` **`7.75`** (`-3.10` vs Current Ridge), `hgb_eng_logdelta` `8.04`, `ridge_eng_logdelta` `9.99`, `mlp_eng_logdelta` `23.66`.
  - Flare-Active MAE: Persistence **`26.15`**, Current Ridge `43.17`, `ridge_log1p` `26.57` (`+0.42` vs Persistence; `-16.60` vs Current Ridge), `hgb_eng_logdelta` `28.30`, `ridge_eng_logdelta` `39.26`.
  - Onset MAE (`110` windows): Persistence `39.18`, Current Ridge `32.98`, `hgb_eng_logdelta` **`26.61`** (`R2 0.4473`).

### Gate A Decision: **FAILED (`passed = false`)**
- Neither the validation-selected winner (`ridge_eng_logdelta`) nor any individual v2 variant beat BOTH Persistence and Current Ridge on flare-active windows in BOTH test sets (`ridge_log1p` came within `0.42 counts/s` of Persistence on Paired FITS flare-active, `26.57` vs `26.15`).
- Per Gate A protocol: **v2 was NOT wired into `/api/forecast/prediction` or `ForecastPanel.jsx`**. Default demo behavior remains untouched; results saved strictly under `models/forecast_v2/` and `results/experiments/`.

---

## Phase 2 — Flare-ONSET Probabilistic Forecast (`results/experiments/onset_forecast.json`) & Gate B

### Exact Pre-Registered Event Rule (Training Days Only)
- Trailing quiet baseline: `quiet_bg(s) = max(1.0, q20_900s(COUNTS))` causal `[s-899..s]` (`min_periods=600`).
- Threshold: `thr(s) = max(3.0 * quiet_bg(s), train_quiet_p95)`, where `train_quiet_p95 = 70.0 counts/s` is the 95th percentile of training quiet rows (`< 120.0`).
- Binary target `y_bin(t)`: `1` iff `COUNTS >= thr(s)` for at least `30` consecutive seconds entirely inside `(t, t+120s]`.
- Persistence-rule baseline (`flare now implies flare soon`): `y_pers(t) = 1` iff `[t-29..t]` were all above `thr`.
- Climatology baseline: constant `pi_train = 0.008333` (`10,936 / 1,312,403` windows; `39` training episodes; `7` validation episodes).

### Models & Validation-Only Calibration / Thresholding
- `logreg_balanced` (`StandardScaler + LogisticRegression(class_weight="balanced", C=0.1)`, Bayes prior-adjusted to `pi_train`, threshold `tau = 0.011224` maximizing val TSS `0.9399`).
- `hgb_classifier` (unweighted `HistGradientBoostingClassifier`, `max_iter=200, max_leaf_nodes=63, lr=0.05, min_samples_leaf=50, l2=5.0`, threshold `tau = 0.000583` maximizing val TSS `0.9476`).
- Saved to `models/forecast_v2/onset_logreg_balanced.pkl` and `models/forecast_v2/onset_hgb_classifier.pkl`.

### Test Results
- **Parquet Test (`2025-09-30`..`2025-10-03`, `20` episodes, `8,248` positive windows, `2,203` pure quiet-to-onset windows):**
  - `all_windows`:
    - `persistence_rule`: `TSS 0.7314` (`[0.6033, 0.7831]`), `HSS 0.8139`, `POD 0.7329`, `POFD 0.0015`, `FAR 0.0747`.
    - `logreg_balanced`: **`TSS 0.9202` (`[0.8479, 0.9604]`)**, diff vs Persistence **`+0.1887` (`[+0.1638, +0.2413]`)**, `HSS 0.5529`, `POD 0.9554`, `POFD 0.0352`, `FAR 0.5956`, `BSS +0.5567` (`[0.4192, 0.6778]`).
    - `hgb_classifier`: **`TSS 0.8924` (`[0.8223, 0.9527]`)**, diff vs Persistence **`+0.1609` (`[+0.0687, +0.2921]`)**, `HSS 0.5627`, `POD 0.9243`, `POFD 0.0320`, `FAR 0.5802`, **`BSS +0.6379` (`[0.5026, 0.7530]`)**.
  - `quiet_now_only` (where `persistence_rule` `TSS = 0`, `POD = 0`): `logreg_balanced` achieves `TSS 0.8064` (`[0.6613, 0.9447]`, `POD 0.8402`, `FAR 0.8575`, `BSS -0.4275`); `hgb_classifier` achieves `TSS 0.7866` (`[0.6682, 0.9075]`, `POD 0.8175`, `FAR 0.8495`, `BSS +0.1571 [0.0660, 0.2748]`).
- **Paired FITS Test (`2026-07-30`, `2026-08-01`, `84,221` windows):**
  - **`0` positive 30s-sustained events** under the `max(3x bg, 70)` rule (`2026-07-30` M1.9 rose smoothly staying `< 3x` trailing 900s q20; `2026-08-01` C1.0/C1.9/C2.5 stayed below `70.0` sustained for 30s unsmoothed). `TSS/POD/HSS` are undefined (`0` positives), while `POFD = 2.77%` (`2,335` FPs) for LogReg and `2.07%` (`1,745` FPs) for HGB, highlighting rule sensitivity and negative `BSS` under distribution shift.

### Gate B Decision: **PASSED (`passed = true`)**
- Both `logreg_balanced` and `hgb_classifier` have matched day-block bootstrap 95% CI lower bounds well above the Persistence-rule baseline on Parquet Test (`+0.1638` and `+0.0687 > 0`), qualifying Phase 2 results for the Research UI view.
- Explicit caveats: `20` Parquet Test episodes is small; optimizing TSS places threshold very low (`0.00058` / `0.0112`), causing `~58–60%` False Alarm Ratio (`FAR`); single-channel SoLEXS fails to detect slow gradual rises (`2026-07-30`) via ratio thresholding alone.

---

## Phase 3 — Deterministic Causal Nowcaster Evaluation (`results/experiments/nowcast_event_eval.json`)

### Official 2025 Ground Truth Obtained (Phase 3b Unlocked)
- Downloaded `sci_xrsf-l2-flrpt_geo_y2025_v1-0-1.csv` from NOAA NCEI (`https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes/multi/l2/data/xrsf-l2-flrpt_science/csv/sci_xrsf-l2-flrpt_geo_y2025_v1-0-1.csv`) to `data/official/noaa_ncei_goes_flare_report_2025.csv` (`626,822` bytes, SHA256 `055903293d624c73fd26f3f078f3fb2691b9612fb8bb08117ae3bda20ca770ac`, retrieved `2026-11-27T13:05:42Z`), documented in `data/official/README.md`.
- Contains `237` events in `2025-09-01`..`2025-10-03` (`210` C, `24` M, `3` B, `0` X). Missing official `end_time` fell back to `peak_time`.

### Results (ZERO Threshold Changes — `phase-a-1.0` Unchanged)
- **3a. Paired FITS (`2026-07-30` & `2026-08-01` — NOT INDEPENDENT):**
  - `1,440` observed minute bins (`224` official C/M/X +/-300s bins), `5` covered official events (`4 C`, `1 M`, `0 X`, including `C2.0` at `20:02` UTC whose `end_time` was missing in NCEI).
  - `SoLEXS`: `34 TP / 0 FP / 190 FN / 1216 TN` (`POD 0.1518`, `FAR 0.0000`, `Precision 1.000`, `TSS 0.1518`, `HSS 0.2321`, `4/5` event hits — hits all `4` C, misses `M1.9`).
  - `HEL1OS`: `33 TP / 205 FP / 191 FN / 1011 TN` (`POD 0.1473`, `FAR 0.8613`, `POFD 0.1686`, `TSS -0.0213`, `HSS -0.0207`, `1/5` event hits — hits `M1.9` via 4 triggers, plus `9` unmatched triggers).
  - `Either`: `67 TP / 205 FP / 157 FN / 1011 TN` (`POD 0.2991`, `FAR 0.7537`, `TSS 0.1305`, `HSS 0.1200`, `5/5` event hits).
- **3b. 25-Day SoLEXS Parquet (`2025-09-01`..`2025-10-03` — INDEPENDENT / DATE-DISJOINT):**
  - Unchanged `ml.nowcasting.detect_instrument(..., SOLEXS_PARAMETERS)` produced `82` detected events across `34,564` observed minute bins (`3,951` official C/M/X +/-300s bins).
  - Per-minute: `TP=954, FP=15, FN=2997, TN=30598`; `POD = 0.2415` (`[0.2076, 0.2810]`), `Precision = 0.9845` (`FAR = 0.0155 [0.0049, 0.0300]`), `POFD = 0.0005`, `TSS = 0.2410` (`[0.2073, 0.2808]`), `HSS = 0.3589` (`[0.3145, 0.4106]`).
  - Event recall (139 covered official events, 95 unobserved gaps skipped): **`83/139` (`59.7%`)**, including **`13/13` (`100.0%`) of M-class** and **`70/126` (`55.6%`) of C-class** flares; median peak lag `+6.0s`, median trigger lag `+451.0s` (from NOAA official start).
- **3c. Unmatched HEL1OS Audit:**
  - `9` unmatched HEL1OS triggers on `2026-07-30` (`HEL-005..013`, `2,936s` total, `1,170` anomaly samples), all with baseline clamped at `1.0 counts/s`. Documented strictly as candidate unverified hypotheses (sub-GOES HXR microflares, `1.0` floor sensitivity, or unmodeled particle/background elevation).

---

## Phase 4 (PRELIMINARY) — SoLEXS-to-GOES Flux & Class Calibration (`results/experiments/solexs_goes_calibration.json`)

- **Matched Dataset (`N = 147` official peak-covered events):** `142` from 25-day 2025 Parquet + `5` from 2026 Paired FITS (`3 B_or_below, 130 C, 14 M, 0 X`). Observed SoLEXS peak range: `1.0..1772.0 counts/s`; GOES peak range: `7.73e-07..2.72e-05 W/m^2` (`M2.7`).
- **Chronological Split (`<= 2025-09-23` train `n=101` -> `>= 2025-09-25`..`2026-08-01` test `n=46`):**
  - OLS fit (`n=101`: `3 B, 93 C, 5 M`): `slope = 0.6088` (`t`-CI95 `[0.5447, 0.6730]`; day-block CI95 `[0.3756, 0.8026]`), `intercept = -6.8063`, `R2_fit = 0.7816`. Holdout test (`37 C, 9 M`): `MAE_log10 = 0.0705` (`1.18x` factor), `R2 = 0.9107`, class accuracy `0.8696` (`37/37` C, `3/9` M).
  - Huber fit (`n=101`): `slope = 0.7799`, `intercept = -7.1612`. Holdout test: `MAE_log10 = 0.0296` (`1.07x` factor), `R2 = 0.9878`, class accuracy `1.000` (`37/37` C, `9/9` M).
- **LOOCV (`n=147`):** OLS `MAE_log10 = 0.0573` (`1.14x`), `R2 = 0.8226`, class accuracy `0.9592` (`141/147`); Huber `MAE_log10 = 0.0421` (`1.10x`), `R2 = 0.8412`, class accuracy `0.9660` (`142/147`).
- **Strict Disclaimers:** Labeled `PRELIMINARY — experimental only`; zero X-class events observed (`n_X = 0`, no X-class claims or extrapolation beyond `M2.7` / `1772 counts/s`); `B_or_below` (`n=3`) and train `M` (`n=5`) have `n < 8` (flagged not statistically meaningful). Not wired into default API classifier.

---

## Phase 5 — Read-Only Research View (`frontend/` + `/api/experiments/summary`)

- Added read-only endpoint `GET /api/experiments/summary` in `ml/main.py` serving `results/experiments/*.json` cleanly with graceful missing-file fallback (`available: false` + reason) and zero modification to existing demo routes.
- Added `frontend/src/components/ResearchPanel.jsx` and wired tab `Research` into `frontend/src/App.jsx` (`Overview` remains default; existing pages untouched).
- Includes prominent `EXPERIMENTAL · SMALL-SAMPLE · NOT PRODUCTION` banner, Phase 1 Current vs v2 tables + Gate A failure disclosure, Phase 2 onset TSS/HSS/Brier table + reliability plot + Gate B status, Phase 3 paired (`NOT INDEPENDENT`) vs 25-day (`INDEPENDENT`) nowcaster metrics + 3c hypotheses, and Phase 4 PRELIMINARY SoLEXS-to-GOES scatter plot with extrapolation warnings.
- Added `GET /api/experiments/summary` route and updated `frontend/src/components/ResearchPanel.jsx` to read Phase 1 narrative metrics dynamically from JSON instead of hardcoded strings.

---

## Phase 6 — Current-vs-After Comparison & Honesty Docs

- Created `scripts/build_comparison.py` generating `results/experiments/comparison_current_vs_after.md` and `.json` (18 metric rows across Forecasting, Flare Onset, Nowcasting, and Preliminary Flux-to-GOES Calibration, each labeled with source, dataset, sample count, 95% day-block CI, independence flag, and honest verdict).
- Updated `MODEL_EVALUATION.md`, `docs/MODEL_PROVENANCE.md`, `docs/VIVA_QA.md`, and `docs/ONE_PAGE_SUMMARY.md` with exact numbers from `results/experiments/*.json` and explicit honesty caveats (`NOT INDEPENDENT` on paired dev days, Gate A failure, zero `X`-class events, preliminary calibration).
- Created `docs/ROADMAP.md` detailing prioritized engineering and scientific next steps.
- Created `scripts/verify_numbers.py` cross-checking documentation decimals against `results/` + `results/experiments/` JSONs and verifying dynamic `ResearchPanel.jsx` bindings; patched ISO-timestamp stripping and preflight-value allowlist so `verify_numbers.py` exits `0` across all 7 docs.

---

## Phase 7 — Tests, Preflight, `.gitignore`, and Artifact Backup

- Added `tests/test_exp_common.py` (testing `chronological_day_split`, `audit_date_leakage`, `iter_contiguous_1s_runs`, `build_600s_120s_windows`, strict causality of `extract_causal_features_from_run`, `regression_metrics`, `contingency_metrics`, and `day_block_bootstrap_ci`).
- Added `tests/test_experiments_api.py` (testing live `/api/experiments/summary`, graceful handling of missing/malformed JSON files, and confirming `/api/forecast/status` remains unchanged).
- Extended `scripts/preflight_check.py` to check `results/experiments/*.json`, `results/experiments/comparison_current_vs_after.md`, and `GET /api/experiments/summary` alongside all existing demo checks.
- Updated `.gitignore` with `!results/experiments/` and `!results/experiments/*` so experiment evaluation artifacts are inspectable while `models/`, `data/raw/`, and `data/processed/` remain ignored.
- Generated `results/experiments/artifact_manifest.json` with byte sizes and SHA256 hashes for all new `models/forecast_v2/`, `results/experiments/`, and `data/official/` artifacts, and copied them into `..\KARN_MODEL_BACKUP_2026-11-27\experiments_2026-11-27\` with SHA256 verification.
- Per user instruction ("do not push anything on Authors Branch or main just do the changes i will do the commit part"), no git commits or pushes were executed; work remains uncommitted on local branch `experiment/max-improvements`.

---

## Final Polish & Freeze Pass (Items A–H)

- **Item A (Overview & Flare Detection):** Removed misleading `Classifier precision 3.92%` KPI card and `Flare (84.98%)` headline from Overview; replaced with independent 25-day 2025 SoLEXS validation (`83/139` NOAA events, `98.45%` precision, M-class `13/13` and C-class `70/126` with dynamic 95% Wilson CIs, TSS `0.2410`, low-minute-recall & `0` X-class caveat, muted archived CNN-LSTM line). Verified latest window (`2026-08-01T23:59:46`, `solexs_flux = 8.0` counts/s, `Quiet`, causal `NORMAL`) via new `causal_detector_at_latest` field on `GET /api/model/prediction` (`ml/main.py`) and added the warning banner next to `P(Flare)` on `Flare Detection` citing JSON-backed precision (`3.92%`) and FP mean probability (`0.836`).
- **Item B (Model Evaluation & Consistency):** Removed stale `"intentionally omitted"` text in `frontend/src/App.jsx`; added `Independent nowcaster validation (SoLEXS, 25 days of 2025, 139 NOAA events)` card with contingency matrix, per-minute CIs, Wilson event CIs, median lag (`+6.0s`), and explicit paired-day in-sample / HEL1OS-only scope warning. Replaced remaining hardcoded backtest/reference literals in `App.jsx` (`7.84`) and `ForecastPanel.jsx` (`4.67`, `5.77`, `3.90`, `4.88`, `25.78`, `28.19`, `26.15`, `43.17`, `0.9753`) with JSON lookups, and synced `README.md`, `PROJECT_ARCHITECTURE.md`, and `docs/DEMO_SCRIPT.md`.
- **Item C (Charts, UX, & Tooltips):** Rebuilt `Official per-second label counts` as a grouped `Quiet` / `C-class` / `M-class` bar chart fixing duplicate `day_20260801` X-axis categories and removing the gray hover cursor (`cursor={false}`). Fixed blank `HEL1OS NOWCAST` chart (`signal="hel1os"` -> `signal="helios"` + UTC `toUtcMs` peak marker alignment), fixed right-edge `"peak"` clipping + added `"SoLEXS did not trigger on the slow 2026-07-30 rise (max ratio 2.98 < 3.0 threshold)"` note, updated live empty state to `"Press JUMP TO REAL FLARE EVENT or START"`, fixed clipped `"t (now)"` label in `ForecastPanel.jsx`, and fixed dark-theme tooltip contrast across all Recharts charts (`frontend/src/App.css` + per-chart tooltip props).
- **Item D (Research & Circularity Audit):** Reworded Gate A header to `"Promotion criteria not met, baseline Ridge retained"`; promoted `Pre-Onset Quiet` (`quiet_now_only`) to headline in the Onset section (with CI, FAR, base rate `0.67%`, `20` episodes) while keeping `all_windows` secondary; added `Always-C` majority baseline (`88.4%` all / `80.4%` holdout) and per-class confusion accuracies in Calibration while preserving `PRELIMINARY`. Audited `ml/exp_onset_forecast.py` & `ml/exp_common.py` and documented shared `trailing_900s_q20` baseline / `1,123` of `2,203` pre-onset ramp overlap in `docs/VIVA_QA.md`.
- **Item E (Methodology):** Condensed Fermi/legacy bullets on `About / Methodology` to `"Data: Aditya-L1 SoLEXS and HEL1OS; labels: NOAA/NCEI GOES flare reports (2025, 2026). Legacy prototypes are archived and not used. Fermi is not used (future work)."` while preserving full history in `docs/MODEL_PROVENANCE.md`.
- **Item F (Docs Sync):** Updated `MODEL_EVALUATION.md`, `docs/ONE_PAGE_SUMMARY.md`, `docs/VIVA_QA.md`, and `docs/ROADMAP.md` with synced numbers and all 8 judge Q&As; extended `scripts/verify_numbers.py` to derive Wilson CIs, `Always-C` baselines, per-class accuracies, legacy FP probability (`0.835741`), and sample Ridge value (`7.905866010881844`) across all 10 checked docs (`0` mismatches).
- **Item G (Demo Runbook & Smoke Test):** Created `docs/DEMO_RUNBOOK.md` and ran a clean cold-start test of `scripts/start_demo.ps1` (`backend 12.791s`, `frontend 0.07s`, `Jump-to-Flare` API sequence `1.571s` triggering at `2026-07-30T16:36:54Z`, Ridge latest forecast `7.905866010881844`). Playwright screenshots skipped because Playwright/Chromium and Chrome DevTools remote debugging are not installed/active locally.
- **Item H (Tests, Backup, Stage Safety):** Added `test_model_prediction_exposes_quiet_causal_state` in `tests/test_experiments_api.py`; refreshed `results/experiments/artifact_manifest.json`, backed up artifacts to `..\KARN_MODEL_BACKUP_2026-11-27\polish_freeze_2026-12-02\` with SHA256 verification, and ran final verification (`pytest -q`, `npm lint`, `npm build`, `verify_numbers.py`, `preflight_check.py`, `>50 MB` & `.env` checks) with zero git commits or pushes.





