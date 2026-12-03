# KARN Scientific & Engineering Roadmap

This roadmap outlines the prioritized work required to advance KARN from a validated causal X-ray prototype (`experiment/max-improvements`) to an operational multi-instrument solar flare forecasting system.

---

## Priority 1 — Expand Paired Aditya-L1 Data Coverage (ISSDC / PRADAN)
- **Gap:** Only `2` paired SoLEXS + HEL1OS days (`2026-07-30`, `2026-08-01`) exist locally (`4–5` usable C/M events, `0` X events). SoLEXS-only Parquet (`25` days in `2025-09-01..10-03`) also contains `0` X events.
- **Action:** Retrieve multi-month paired Level-1 SoLEXS + HEL1OS FITS intervals via PRADAN/ISSDC spanning verified M-class (`>= 30` events) and X-class (`>= 10` events) flares as well as full quiet solar minimum/maximum baseline variability.
- **Unlocks:** Independent paired train/val/test evaluation for HEL1OS (currently in-sample only with `FAR 0.8613` and `9` unmatched triggers on `2026-07-30`), threshold calibration, and X-class dynamic range validation.

## Priority 2 — Nowcaster Background Freeze During Elevated Excursions
- **Gap:** Phase 3a confirmed SoLEXS missed the slow `2026-07-30` M1.9 rise because the trailing 900s 20th-percentile baseline absorbs gradual intensity ramps (`max ratio 2.98 < 3.0`), and Phase 3b measured `POD 0.2415` on 1-minute bins (catching peak cores cleanly at `98.45%` precision while missing slow decay tails).
- **Action:** Freeze/gate trailing background updates while smoothed flux remains above a recovery ratio above pre-flare quiet (after re-validating on unseen multi-month data rather than modifying frozen competition thresholds).
- **Unlocks:** Sensitivity to gradual/long-duration LDE flares without raising false alarms on quiet days.

## Priority 3 — Multi-Year GOES XRS Archival Calibration (`2017–2025`)
- **Gap:** Phase 4 empirical SoLEXS-to-GOES calibration (`147` events, `always-C` baseline `88.4%`) has `n_X = 0`, `n_B = 3 < 8`, and only `n = 5 < 8` M flares in chronological fit (`train`), leaving `OLS` holdout M-class accuracy at `33.3%` (`3/9`) even though `Huber` reached `100.0%` (`9/9`).
- **Action:** Cross-calibrate concurrent GOES-16/18 XRS 1-second archival telemetry (`xrsb-l2-avg1s`) with expanded SoLEXS overlapping flare peaks across Solar Cycle 25, beating the `always-C` baseline significantly per class and testing saturation at `X`-class intensities (`>= 1e-4 W/m²`).
- **Unlocks:** Physically defensible GOES B/C/M/X class estimation without small-sample brittleness or extrapolation.

## Priority 4 — Exogenous Onset Targets & Photospheric Magnetograms (SDO/HMI SHARP)
- **Gap:** Phase 1 & Phase 2 confirm that 10-minute univariate X-ray flux history cannot beat Persistence on sharp FITS flares (`43.17` vs `26.15` MAE) and yields `~60–86%` FAR under rare-event TSS tuning (`0.67%` pre-onset quiet base rate). Furthermore, Phase 2 onset targets and engineered features both depend on the causal `trailing_900s_q20` baseline (`1,123` of `2,203` pre-onset positives are already `>= threshold` for `<30s` at `t`).
- **Action:** Replace endogenous threshold targets with exogenous NOAA GOES onset times (`start_utc` inside `(t, t+120s]`) and ingest SDO/HMI SHARP magnetic parameters (`USFLUX`, helicity, free energy) + EUV pre-flare channels (AIA / SUIT).
- **Unlocks:** Non-circular pre-flare onset prediction and true `6h–24h` flare forecasting.

## Priority 5 — Optional Hard X-Ray & SEP Auxiliary Cross-Check (Fermi GBM / GOES Proton)
- **Gap:** Phase 3c found `9` unmatched HEL1OS triggers on `2026-07-30` (`2,936s`) whose cause cannot be verified without auxiliary telemetry.
- **Action (Optional):** Cross-check unmatched HEL1OS triggers against public Fermi GBM catalogs, GOES energetic particle monitors, and Aditya-L1 Level-0 housekeeping flags. *(Fermi is not used in the current repository — future work only.)*

---

## Explicitly Unvalidated Capabilities Today
- **X-class flare classification, detection recall, or flux calibration** (`0` real X-class flares observed).
- **"Predicts all flare classes"** claims across `B/C/M/X`.
- **Multi-hour / `24h` operational flare forecasting.**
- **Live telemetry streaming** from PRADAN/ISSDC (API explicitly serves `REAL_ADITYA_L1_HISTORICAL_REPLAY`).
