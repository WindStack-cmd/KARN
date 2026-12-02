# Phase 4 (PRELIMINARY): Empirical SoLEXS-to-GOES Flux & Class Calibration

> **PRELIMINARY — EXPERIMENTAL ONLY:** Zero X-class events exist (`n_X = 0`). Calibration is strictly empirical across observed `B/C/M` events and must not be extrapolated or used as an operational classifier.

- **Matched events:** `147` (`142` from 25-day 2025 Parquet + `5` from 2026 Paired FITS).
- **Observed counts by class:** `B_or_below=3`, `C=130`, `M=14`, `X=0`.
- **Observed range:** SoLEXS peak `1.0` .. `1772.0 counts/s`; GOES peak `7.73e-07` .. `2.72e-05 W/m^2` (`M2.7`).

## Chronological Split Fit (`<= 2025-09-23` -> Later Dates)
- **OLS (train n=101):** `log10(F) = 0.6088 * log10(C) + (-6.8063)`, `R2_fit = 0.7816`
  - Slope analytical 95% CI: `[0.5447, 0.6730]`
  - Holdout Test (`n=46`): `MAE_log10 = 0.0705` (typical flux factor `1.18x`), `R2 = 0.9107`, Class accuracy = `0.870`
- **Huber Holdout Test:** `MAE_log10 = 0.0296`, Class accuracy = `1.000`

## Leave-One-Event-Out CV (All Events, `n=147`)
- **OLS LOOCV:** `MAE_log10 = 0.0573` (typical factor `1.14x`), `RMSE_log10 = 0.1318`, `R2 = 0.8226`, Class accuracy = `0.959`
- **Huber LOOCV:** `MAE_log10 = 0.0421`, Class accuracy = `0.966`

### Small-Sample Notices (`n < 8`)
- fit:B_or_below (n=3 < 8, not statistically meaningful)
- fit:M (n=5 < 8, not statistically meaningful)
- fit:X (n=0 < 8, not statistically meaningful)
- test:B_or_below (n=0 < 8, not statistically meaningful)
- test:X (n=0 < 8, not statistically meaningful)
- all:B_or_below (n=3 < 8, not statistically meaningful)
- all:X (n=0 < 8, not statistically meaningful)
