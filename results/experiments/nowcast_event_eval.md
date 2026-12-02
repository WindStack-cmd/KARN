# Phase 3: Deterministic Causal Nowcaster Evaluation

Generated: `2026-11-27T13:08:59.618041+00:00` | Thresholds modified: **NO (`phase-a-1.0` unchanged)**.

## 3a. Paired FITS Days (`2026-07-30` & `2026-08-01` — **NOT INDEPENDENT**)
Thresholds were defined in commit `a61045d` (`2026-08-30`) when these 2 paired days were the repo development data.
Observed minute bins: `1440` (`224` official C/M/X +/-300s bins). Covered official events: `5` (`3 C, 1 M, 0 X`).

| Track | TP / FP / FN / TN | Min POD | Min FAR (ratio) | Min POFD | Min TSS | Min HSS | Event Hits | Med Trigger Lead/Lag (s) |
|---|---|---:|---:|---:|---:|---:|---|---:|
| SoLEXS | 34 / 0 / 190 / 1216 | 0.152 | 0.000 | 0.0000 | 0.152 | 0.232 | 4/5 | 395.5 |
| HEL1OS | 33 / 205 / 191 / 1011 | 0.147 | 0.861 | 0.1686 | -0.021 | -0.021 | 1/5 | 1836.0 |
| Either | 67 / 205 / 157 / 1011 | 0.299 | 0.754 | 0.1686 | 0.131 | 0.120 | 5/5 | 403.0 |

## 3b. 25-Day SoLEXS Parquet (`2025-09-01`..`2025-10-03` — **INDEPENDENT / DATE-DISJOINT**)
Unchanged `SOLEXS_PARAMETERS` produced `82` SoLEXS events across `34564` observed minute bins (`3951` official C/M/X +/-300s bins).

- **Per-minute POD:** `0.241` (95% CI `[0.208, 0.281]`)
- **Per-minute FAR (ratio):** `0.015` (95% CI `[0.005, 0.030]`)
- **Per-minute POFD (rate):** `0.0005` (95% CI `[0.0002, 0.0010]`)
- **Per-minute TSS:** `0.241` (95% CI `[0.207, 0.281]`)
- **Per-minute HSS:** `0.359` (95% CI `[0.315, 0.411]`)
- **Event Recall (C/M/X):** `83/139` (`0.597`, skipped unobserved dropouts: `95`)

## 3c. Unmatched HEL1OS Events (`2026-07-30` — Hypotheses Only)
Of `13` HEL1OS events, `4` matched official `M1.9`, leaving `9` unmatched triggers totaling `2936`s (`1170` flagged anomaly samples; every baseline was clamped at `1.0`). Candidate hypotheses (unverified without auxiliary housekeeping telemetry):

- Hypothesis 1 (Sub-GOES/non-thermal hard X-ray activity): HEL1OS hard X-ray channels can respond impulsively to weak non-thermal microflares or occulted flares whose soft X-ray emission stays below NOAA C-class event thresholds.
- Hypothesis 2 (Baseline floor clamping): In ml/nowcasting.py, all 13 HEL1OS events had baseline_value clamped at 1.0 counts/s (15s smoothing + 900s 20th-percentile quantile floor >= 1.0), making ratio >= 4.0 easy to satisfy whenever raw counts stay near ~16-50 counts/s.
- Hypothesis 3 (Unmodeled instrumental background/drift or particle contamination): HEL-20260730T175028-004 spans 9,482s (2.63 hours, 4,662 MAD-flagged anomaly_samples) across ~17:50..20:28 UTC with zero corresponding GOES or SoLEXS C/M/X flare, consistent with unmodeled particle/background elevation rather than discrete eruptive flares. Auxiliary Level-0 housekeeping or spectral energy histograms are unavailable in this repo to verify which hypothesis caused each unmatched trigger.
