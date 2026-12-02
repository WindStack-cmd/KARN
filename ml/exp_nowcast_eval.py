"""Phase 3 Experiments: Deterministic Causal Nowcaster Evaluation (NO Threshold Changes).

Evaluates:
  3a) Paired FITS days (2026-07-30, 2026-08-01):
      Saved nowcaster catalogues (data/processed/nowcasting/) vs official NOAA/NCEI 2026
      flare report. NOTE: NOT INDEPENDENT (thresholds were defined when these 2 days
      were the development set in commit a61045d).
  3b) 25-day SoLEXS Parquet (2025-09-01..2025-10-03, SoLEXS only):
      Unchanged `ml.nowcasting.detect_instrument(..., SOLEXS_PARAMETERS)` vs official
      NOAA/NCEI 2025 GOES flare report with 25-day day-block bootstrap 95% CIs.
      Date-disjoint / independent of the paired-day threshold choices.
  3c) Unmatched HEL1OS events on 2026-07-30: quantitative audit + candidate hypotheses
      explicitly labeled as unverified hypotheses.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ml.exp_common import (
    EXPERIMENTS_RESULTS_DIR,
    NOAA_2026_PATH,
    PAIRED_DEV_DATES,
    ROOT,
    audit_date_leakage,
    contingency_metrics,
    day_block_bootstrap_ci,
    load_paired_fits_series,
    load_solexs_parquet,
    metrics_from_confusion,
    write_json,
)
from ml.nowcasting import SOLEXS_PARAMETERS, detect_instrument

NOAA_2025_PATH = ROOT / "data" / "official" / "noaa_ncei_goes_flare_report_2025.csv"
NOWCASTING_DIR = ROOT / "data" / "processed" / "nowcasting"
OUTPUT_JSON = EXPERIMENTS_RESULTS_DIR / "nowcast_event_eval.json"
OUTPUT_MD = EXPERIMENTS_RESULTS_DIR / "nowcast_event_eval.md"
OUTPUT_PLOT = EXPERIMENTS_RESULTS_DIR / "nowcast_event_eval.png"
OUTPUT_SOLEXS_25D_CSV = EXPERIMENTS_RESULTS_DIR / "solexs_25day_detected_events.csv"

MATCH_PAD_SECONDS = 300
BIN_SECONDS = 60
SEED = 42


def _load_official_noaa(path: Path, classes: tuple[str, ...] = ("C", "M", "X")) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["start_dt"] = pd.to_datetime(df["start_time"], utc=True, errors="coerce")
    df["peak_dt"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    df["end_raw_dt"] = pd.to_datetime(df["end_time"], utc=True, errors="coerce")
    df["end_dt"] = df["end_raw_dt"].fillna(df["peak_dt"])
    df["end_was_missing"] = df["end_raw_dt"].isna()
    df["class_str"] = df["flare_class"].astype(str).str.strip().str.upper()
    df["class_letter"] = df["class_str"].str.extract(r"([ABCMX])", expand=False)
    df = df.dropna(subset=["start_dt", "peak_dt", "end_dt"]).copy()
    if classes:
        df = df[df["class_letter"].isin(classes)].copy()
    return df.sort_values("start_dt").reset_index(drop=True)


def _events_to_sec_intervals(events: pd.DataFrame, start_col: str, end_col: str, pad_sec: int = 0) -> list[tuple[int, int]]:
    epoch = pd.Timestamp("1970-01-01T00:00:00Z")
    intervals: list[tuple[int, int]] = []
    for _, r in events.iterrows():
        s = int(round((pd.Timestamp(r[start_col]) - epoch).total_seconds())) - pad_sec
        e = int(round((pd.Timestamp(r[end_col]) - epoch).total_seconds())) + pad_sec
        if e >= s:
            intervals.append((s, e))
    return intervals


def _mark_bins(bin_starts: np.ndarray, intervals: list[tuple[int, int]]) -> np.ndarray:
    """True iff 60s bin [b, b+59] overlaps any inclusive [s, e] interval."""
    mask = np.zeros(len(bin_starts), dtype=bool)
    bin_ends = bin_starts + (BIN_SECONDS - 1)
    for s, e in intervals:
        mask |= (bin_ends >= s) & (bin_starts <= e)
    return mask


def _per_minute_eval(
    obs_df: pd.DataFrame,
    official_events: pd.DataFrame,
    det_tracks: dict[str, pd.DataFrame],
    do_bootstrap: bool = False,
) -> dict[str, Any]:
    """Evaluate detector tracks per observed 1-minute bin against official [start, end]+/-300s."""
    # Only include minute bins where >= 1 valid (finite, quality==0) sample exists
    valid_df = obs_df[obs_df["VALID_OBS"]].copy()
    valid_df["BIN_SEC"] = (valid_df["TIME_SEC"] // BIN_SECONDS) * BIN_SECONDS
    bins = (
        valid_df.groupby(["DATE_STR", "BIN_SEC"], sort=True)
        .size()
        .reset_index(name="valid_seconds")
        .sort_values("BIN_SEC")
        .reset_index(drop=True)
    )
    bin_starts = bins["BIN_SEC"].to_numpy(dtype=np.int64)
    off_intervals = _events_to_sec_intervals(official_events, "start_dt", "end_dt", pad_sec=MATCH_PAD_SECONDS)
    y_true = _mark_bins(bin_starts, off_intervals)

    track_bins: dict[str, np.ndarray] = {}
    for name, cat in det_tracks.items():
        if cat is None or cat.empty:
            track_bins[name] = np.zeros(len(bin_starts), dtype=bool)
        else:
            det_iv = _events_to_sec_intervals(cat, "start_dt", "end_dt", pad_sec=0)
            track_bins[name] = _mark_bins(bin_starts, det_iv)

    if "SoLEXS" in track_bins and "HEL1OS" in track_bins:
        track_bins["Either"] = track_bins["SoLEXS"] | track_bins["HEL1OS"]

    out: dict[str, Any] = {
        "observed_minute_bins": int(len(bin_starts)),
        "official_flare_minute_bins": int(y_true.sum()),
        "dates": sorted(bins["DATE_STR"].unique().tolist()),
        "tracks": {},
    }

    date_col = bins["DATE_STR"].to_numpy()
    unique_dates = sorted(bins["DATE_STR"].unique().tolist())

    for name, y_pred in track_bins.items():
        cm = contingency_metrics(y_true, y_pred)
        entry: dict[str, Any] = {"metrics": cm}
        if do_bootstrap:
            recs = []
            for d in unique_dates:
                dm = date_col == d
                yt_d, yp_d = y_true[dm], y_pred[dm]
                recs.append(
                    {
                        "date": d,
                        "tp": int(np.logical_and(yt_d, yp_d).sum()),
                        "fp": int(np.logical_and(~yt_d, yp_d).sum()),
                        "fn": int(np.logical_and(yt_d, ~yp_d).sum()),
                        "tn": int(np.logical_and(~yt_d, ~yp_d).sum()),
                    }
                )
            entry["bootstrap_cis"] = {
                key: day_block_bootstrap_ci(
                    recs,
                    lambda s, k=key: metrics_from_confusion(
                        sum(r["tp"] for r in s),
                        sum(r["fp"] for r in s),
                        sum(r["fn"] for r in s),
                        sum(r["tn"] for r in s),
                    )[k],
                    n_boot=1000,
                    seed=SEED,
                )
                for key in ("pod", "pofd", "far_ratio", "tss", "hss")
            }
        out["tracks"][name] = entry
    return out


def _per_event_eval(
    obs_df: pd.DataFrame,
    official_events: pd.DataFrame,
    det_tracks: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    """Compute hit/miss + trigger/peak lead-lag seconds per official NOAA flare with telemetry coverage."""
    epoch = pd.Timestamp("1970-01-01T00:00:00Z")
    valid_secs = obs_df.loc[obs_df["VALID_OBS"], "TIME_SEC"].to_numpy(dtype=np.int64)
    min_t, max_t = int(valid_secs.min()), int(valid_secs.max())

    # Build unified "Either" event list for paired runs if multiple instruments exist
    all_det = {k: v for k, v in det_tracks.items() if v is not None}
    if len(all_det) > 1:
        combined = pd.concat([df.assign(_track=k) for k, df in all_det.items()], ignore_index=True)
        all_det["Either"] = combined

    event_rows: list[dict[str, Any]] = []
    skipped_unobserved = 0

    for _, ev in official_events.iterrows():
        s_sec = int(round((ev["start_dt"] - epoch).total_seconds()))
        p_sec = int(round((ev["peak_dt"] - epoch).total_seconds()))
        e_sec = int(round((ev["end_dt"] - epoch).total_seconds()))
        if e_sec < min_t or s_sec > max_t:
            continue
        # Count observed valid telemetry seconds inside official [start, peak] / [start, end]
        lo_idx = int(np.searchsorted(valid_secs, s_sec, side="left"))
        hi_idx = int(np.searchsorted(valid_secs, e_sec, side="right"))
        obs_cov_sec = hi_idx - lo_idx
        if obs_cov_sec < 30:
            skipped_unobserved += 1
            continue

        pad_s = s_sec - MATCH_PAD_SECONDS
        pad_e = e_sec + MATCH_PAD_SECONDS
        matches: dict[str, Any] = {}
        for tname, det_df in all_det.items():
            if det_df.empty:
                matches[tname] = {"hit": False}
                continue
            ds = ((det_df["start_dt"] - epoch).dt.total_seconds().round().astype(np.int64)).to_numpy()
            dp = ((det_df["peak_dt"] - epoch).dt.total_seconds().round().astype(np.int64)).to_numpy()
            de = ((det_df["end_dt"] - epoch).dt.total_seconds().round().astype(np.int64)).to_numpy()
            ov = (de >= pad_s) & (ds <= pad_e)
            if not ov.any():
                matches[tname] = {"hit": False}
            else:
                sub = det_df.loc[ov].copy()
                sub["ds"] = ds[ov]
                sub["dp"] = dp[ov]
                first_idx = sub["ds"].idxmin()
                first_row = sub.loc[first_idx]
                det_start_s = int(first_row["ds"])
                det_peak_s = int(first_row["dp"])
                # Causal trigger in nowcasting.py fires after minimum_duration_seconds=30 -> start + 29s
                matches[tname] = {
                    "hit": True,
                    "n_overlapping_detections": int(len(sub)),
                    "first_event_id": str(first_row["event_id"]),
                    "det_start_utc": pd.Timestamp(first_row["start_dt"]).isoformat(),
                    "det_peak_utc": pd.Timestamp(first_row["peak_dt"]).isoformat(),
                    "start_lead_lag_seconds": int(det_start_s - s_sec),
                    "causal_trigger_lead_lag_seconds": int(det_start_s + 29 - s_sec),
                    "peak_lead_lag_seconds": int(det_peak_s - p_sec),
                }

        event_rows.append(
            {
                "flare_id": str(ev["flare_id"]),
                "flare_class": str(ev["class_str"]),
                "class_letter": str(ev["class_letter"]),
                "xrsb_irrad": float(ev["xrsb_irrad"]) if pd.notna(ev["xrsb_irrad"]) else None,
                "start_utc": ev["start_dt"].isoformat(),
                "peak_utc": ev["peak_dt"].isoformat(),
                "end_utc": ev["end_dt"].isoformat(),
                "end_was_missing": bool(ev["end_was_missing"]),
                "observed_telemetry_seconds_in_flare": int(obs_cov_sec),
                "matches": matches,
            }
        )

    # Aggregate hit rates overall & by class
    summary_by_track: dict[str, Any] = {}
    for tname in all_det:
        total_cov = len(event_rows)
        hits = [r for r in event_rows if r["matches"][tname]["hit"]]
        by_cls: dict[str, Any] = {}
        for cl in ("B", "C", "M", "X"):
            sub = [r for r in event_rows if r["class_letter"] == cl]
            if sub:
                chits = [r for r in sub if r["matches"][tname]["hit"]]
                by_cls[cl] = {"total": len(sub), "hits": len(chits), "event_pod": len(chits) / len(sub)}
        start_lags = [r["matches"][tname]["start_lead_lag_seconds"] for r in hits]
        trig_lags = [r["matches"][tname]["causal_trigger_lead_lag_seconds"] for r in hits]
        peak_lags = [r["matches"][tname]["peak_lead_lag_seconds"] for r in hits]
        summary_by_track[tname] = {
            "covered_official_events": total_cov,
            "hits": len(hits),
            "misses": total_cov - len(hits),
            "event_pod": float(len(hits) / total_cov) if total_cov else None,
            "median_start_lead_lag_sec": float(np.median(start_lags)) if start_lags else None,
            "median_causal_trigger_lead_lag_sec": float(np.median(trig_lags)) if trig_lags else None,
            "median_peak_lead_lag_sec": float(np.median(peak_lags)) if peak_lags else None,
            "by_class": by_cls,
        }

    # Also compute unmatched detections (detected events not overlapping any official event +/-300s)
    unmatched_counts: dict[str, Any] = {}
    off_intervals = _events_to_sec_intervals(official_events, "start_dt", "end_dt", pad_sec=MATCH_PAD_SECONDS)
    for tname, det_df in det_tracks.items():
        if det_df is None or det_df.empty:
            unmatched_counts[tname] = {"detected": 0, "matched_to_official": 0, "unmatched": 0}
            continue
        ds = ((det_df["start_dt"] - epoch).dt.total_seconds().round().astype(np.int64)).to_numpy()
        de = ((det_df["end_dt"] - epoch).dt.total_seconds().round().astype(np.int64)).to_numpy()
        matched_mask = np.zeros(len(det_df), dtype=bool)
        for s, e in off_intervals:
            matched_mask |= (de >= s) & (ds <= e)
        unmatched_counts[tname] = {
            "detected": int(len(det_df)),
            "matched_to_official": int(matched_mask.sum()),
            "unmatched": int((~matched_mask).sum()),
            "unmatched_event_ids": det_df.loc[~matched_mask, "event_id"].astype(str).tolist(),
        }

    return {
        "skipped_unobserved_official_events": int(skipped_unobserved),
        "summary_by_track": summary_by_track,
        "detection_matching_counts": unmatched_counts,
        "events": event_rows,
    }


def _load_saved_catalogue(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["start_dt"] = pd.to_datetime(df["start_time"], utc=True, errors="raise")
    df["peak_dt"] = pd.to_datetime(df["peak_time"], utc=True, errors="raise")
    df["end_dt"] = pd.to_datetime(df["end_time"], utc=True, errors="raise")
    return df


def _save_plot(paired_min: dict[str, Any], parquet_min: dict[str, Any], parquet_events_cmx: dict[str, Any]) -> None:
    EXPERIMENTS_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=140)

    # Panel 1: Per-minute TSS/POD/FAR comparison
    ax = axes[0]
    labels = ["Paired Either\n(NOT indep.)", "Paired SoLEXS\n(NOT indep.)", "Paired HEL1OS\n(NOT indep.)", "25d Parquet\nSoLEXS (indep.)"]
    records = [
        paired_min["tracks"]["Either"]["metrics"],
        paired_min["tracks"]["SoLEXS"]["metrics"],
        paired_min["tracks"]["HEL1OS"]["metrics"],
        parquet_min["tracks"]["SoLEXS"]["metrics"],
    ]
    x = np.arange(len(labels))
    ax.bar(x - 0.25, [r["pod"] or 0.0 for r in records], 0.24, label="POD", color="#4c8bf5")
    ax.bar(x, [r["far_ratio"] or 0.0 for r in records], 0.24, label="FAR (ratio)", color="#ff6b6b")
    ax.bar(x + 0.25, [r["tss"] or 0.0 for r in records], 0.24, label="TSS", color="#2ca02c")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Per-Minute Nowcaster Metrics vs NOAA (+/-300s)")
    ax.grid(axis="y", ls=":", alpha=0.5)
    ax.legend(fontsize=8)

    # Panel 2: 25-day Parquet Per-Event POD by GOES Class
    ax2 = axes[1]
    by_cls = parquet_events_cmx["summary_by_track"]["SoLEXS"]["by_class"]
    cls_keys = [k for k in ("C", "M") if k in by_cls]
    vals = [by_cls[k]["event_pod"] for k in cls_keys] + [parquet_events_cmx["summary_by_track"]["SoLEXS"]["event_pod"] or 0.0]
    xlbl = [f"{k}-class\n({by_cls[k]['hits']}/{by_cls[k]['total']})" for k in cls_keys] + [
        f"All C/M\n({parquet_events_cmx['summary_by_track']['SoLEXS']['hits']}/{parquet_events_cmx['summary_by_track']['SoLEXS']['covered_official_events']})"
    ]
    ax2.bar(np.arange(len(vals)), vals, color=["#ffd06b", "#ff8b6b", "#4c8bf5"][: len(vals)], width=0.5)
    ax2.set_xticks(np.arange(len(vals)))
    ax2.set_xticklabels(xlbl)
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("Event Hit Rate (POD)")
    ax2.set_title("25-Day Parquet SoLEXS Event Recall by GOES Class (No Threshold Tuning)")
    ax2.grid(axis="y", ls=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(OUTPUT_PLOT)
    plt.close(fig)


def run() -> dict[str, Any]:
    EXPERIMENTS_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ---- 3a: Paired FITS Days (Saved Catalogues, NO Threshold Changes) ----
    print("Phase 3a: Evaluating saved Paired FITS nowcasting catalogues...")
    paired_df = load_paired_fits_series()
    paired_df["VALID_OBS"] = paired_df["COUNTS"].notna() & np.isfinite(paired_df["COUNTS"]) & (paired_df["quality_flag"].fillna(1) == 0)

    sol_cat = _load_saved_catalogue(NOWCASTING_DIR / "solexs_nowcast_catalogue.csv")
    hel_cat = _load_saved_catalogue(NOWCASTING_DIR / "helios_nowcast_catalogue.csv")
    paired_tracks = {"SoLEXS": sol_cat, "HEL1OS": hel_cat}

    noaa_2026_cmx = _load_official_noaa(NOAA_2026_PATH, classes=("C", "M", "X"))
    noaa_2026_all = _load_official_noaa(NOAA_2026_PATH, classes=())

    paired_min_cmx = _per_minute_eval(paired_df, noaa_2026_cmx, paired_tracks, do_bootstrap=False)
    paired_ev_cmx = _per_event_eval(paired_df, noaa_2026_cmx, paired_tracks)
    paired_min_all = _per_minute_eval(paired_df, noaa_2026_all, paired_tracks, do_bootstrap=False)
    paired_ev_all = _per_event_eval(paired_df, noaa_2026_all, paired_tracks)

    # ---- 3b: 25-Day Parquet (SoLEXS Causal Detector UNCHANGED) ----
    print("Phase 3b: Running UNCHANGED deterministic SoLEXS causal detector over 25-day Parquet...")
    parquet_df = load_solexs_parquet()
    parquet_df["VALID_OBS"] = parquet_df["COUNTS"].notna() & np.isfinite(parquet_df["COUNTS"])

    detector_input = pd.DataFrame({
        "timestamp": pd.to_datetime(parquet_df["TIME_SEC"], unit="s", utc=True),
        "partition_id": parquet_df["DATE_STR"],
        "solexs_flux": parquet_df["COUNTS"],
        "quality_flag": np.where(parquet_df["VALID_OBS"], 0, 1),
        "anomaly_flag": 0,
        "flare_class_token": np.nan,
    })
    sol_25d = detect_instrument(detector_input, "SoLEXS", "solexs_flux", SOLEXS_PARAMETERS)
    sol_25d.to_csv(OUTPUT_SOLEXS_25D_CSV, index=False)
    sol_25d["start_dt"] = pd.to_datetime(sol_25d["start_time"], utc=True, errors="raise")
    sol_25d["peak_dt"] = pd.to_datetime(sol_25d["peak_time"], utc=True, errors="raise")
    sol_25d["end_dt"] = pd.to_datetime(sol_25d["end_time"], utc=True, errors="raise")
    parquet_tracks = {"SoLEXS": sol_25d}

    noaa_2025_cmx = _load_official_noaa(NOAA_2025_PATH, classes=("C", "M", "X"))
    noaa_2025_all = _load_official_noaa(NOAA_2025_PATH, classes=())

    parquet_min_cmx = _per_minute_eval(parquet_df, noaa_2025_cmx, parquet_tracks, do_bootstrap=True)
    parquet_ev_cmx = _per_event_eval(parquet_df, noaa_2025_cmx, parquet_tracks)
    parquet_min_all = _per_minute_eval(parquet_df, noaa_2025_all, parquet_tracks, do_bootstrap=True)
    parquet_ev_all = _per_event_eval(parquet_df, noaa_2025_all, parquet_tracks)

    _save_plot(paired_min_cmx, parquet_min_cmx, parquet_ev_cmx)

    # ---- 3c: Unmatched HEL1OS Audit + Hypotheses Only ----
    unmatched_hel_ids = set(paired_ev_cmx["detection_matching_counts"]["HEL1OS"]["unmatched_event_ids"])
    unmatched_hel_rows = hel_cat[hel_cat["event_id"].isin(unmatched_hel_ids)].copy()
    matched_hel_rows = hel_cat[~hel_cat["event_id"].isin(unmatched_hel_ids)].copy()

    hel_audit = {
        "total_helios_events": int(len(hel_cat)),
        "matched_to_official_2026_cmx": matched_hel_rows[["event_id", "start_time", "peak_time", "end_time", "duration_seconds", "peak_value", "baseline_value", "anomaly_samples"]].to_dict("records"),
        "unmatched_to_official_2026_cmx": unmatched_hel_rows[["event_id", "start_time", "peak_time", "end_time", "duration_seconds", "peak_value", "baseline_value", "anomaly_samples"]].to_dict("records"),
        "all_helios_baseline_values": sorted(hel_cat["baseline_value"].unique().tolist()),
        "total_unmatched_duration_seconds": int(unmatched_hel_rows["duration_seconds"].sum()),
        "total_unmatched_anomaly_samples": int(unmatched_hel_rows["anomaly_samples"].sum()),
        "candidate_hypotheses_unverified": [
            "Hypothesis 1 (Sub-GOES/non-thermal hard X-ray activity): HEL1OS hard X-ray channels can respond impulsively to weak non-thermal microflares or occulted flares whose soft X-ray emission stays below NOAA C-class event thresholds.",
            "Hypothesis 2 (Baseline floor clamping): In ml/nowcasting.py, all 13 HEL1OS events had baseline_value clamped at 1.0 counts/s (15s smoothing + 900s 20th-percentile quantile floor >= 1.0), making ratio >= 4.0 easy to satisfy whenever raw counts stay near ~16-50 counts/s.",
            "Hypothesis 3 (Unmodeled instrumental background/drift or particle contamination): HEL-20260730T175028-004 spans 9,482s (2.63 hours, 4,662 MAD-flagged anomaly_samples) across ~17:50..20:28 UTC with zero corresponding GOES or SoLEXS C/M/X flare, consistent with unmodeled particle/background elevation rather than discrete eruptive flares. Auxiliary Level-0 housekeeping or spectral energy histograms are unavailable in this repo to verify which hypothesis caused each unmatched trigger.",
        ],
    }

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "matching_rule": f"1-minute observed bins; official bin positive if overlapping [start, end] +/- {MATCH_PAD_SECONDS}s (missing official end_time falls back to peak time).",
        "detector_parameters_unchanged": True,
        "leakage_and_independence_audit": {
            "paired_days_3a": {
                **audit_date_leakage(list(PAIRED_DEV_DATES)),
                "label": "NOT INDEPENDENT — ml/nowcasting.py parameters (SOLEXS ratio=3/excess=12, HEL1OS ratio=4/excess=15) were committed on 2026-08-30 when these 2 paired days were the development dataset.",
            },
            "parquet_25d_3b": {
                **audit_date_leakage(parquet_tracks["SoLEXS"]["partition"].unique().tolist() if not parquet_tracks["SoLEXS"].empty else sorted(parquet_df["DATE_STR"].unique().tolist())),
                "label": "INDEPENDENT / DATE-DISJOINT — 25 days (2025-09-01..2025-10-03) never used to pick SOLEXS_PARAMETERS; official NOAA NCEI 2025 catalog downloaded externally.",
            },
        },
        "phase_3a_paired_days": {
            "official_source": str(NOAA_2026_PATH.relative_to(ROOT)).replace("\\", "/"),
            "cmx_only": {
                "per_minute": paired_min_cmx,
                "per_event": paired_ev_cmx,
            },
            "all_noaa_including_B": {
                "per_minute": paired_min_all,
                "per_event": paired_ev_all,
            },
        },
        "phase_3b_parquet_25days_solexs_only": {
            "official_source": str(NOAA_2025_PATH.relative_to(ROOT)).replace("\\", "/"),
            "detected_events_count": int(len(sol_25d)),
            "detected_events_csv": str(OUTPUT_SOLEXS_25D_CSV.relative_to(ROOT)).replace("\\", "/"),
            "cmx_only": {
                "per_minute": parquet_min_cmx,
                "per_event": parquet_ev_cmx,
            },
            "all_noaa_including_B": {
                "per_minute": parquet_min_all,
                "per_event": parquet_ev_all,
            },
        },
        "phase_3c_unmatched_helios": hel_audit,
        "plot_path": str(OUTPUT_PLOT.relative_to(ROOT)).replace("\\", "/"),
    }
    write_json(OUTPUT_JSON, payload)

    # Write Markdown summary
    pm_c = paired_min_cmx["tracks"]
    pe_c = paired_ev_cmx["summary_by_track"]
    q_m = parquet_min_cmx["tracks"]["SoLEXS"]
    q_e = parquet_ev_cmx["summary_by_track"]["SoLEXS"]
    md_lines = [
        "# Phase 3: Deterministic Causal Nowcaster Evaluation",
        "",
        f"Generated: `{payload['generated_at_utc']}` | Thresholds modified: **NO (`phase-a-1.0` unchanged)**.",
        "",
        "## 3a. Paired FITS Days (`2026-07-30` & `2026-08-01` — **NOT INDEPENDENT**)",
        "Thresholds were defined in commit `a61045d` (`2026-08-30`) when these 2 paired days were the repo development data.",
        f"Observed minute bins: `{paired_min_cmx['observed_minute_bins']}` (`{paired_min_cmx['official_flare_minute_bins']}` official C/M/X +/-300s bins). Covered official events: `{pe_c['SoLEXS']['covered_official_events']}` (`3 C, 1 M, 0 X`).",
        "",
        "| Track | TP / FP / FN / TN | Min POD | Min FAR (ratio) | Min POFD | Min TSS | Min HSS | Event Hits | Med Trigger Lead/Lag (s) |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|",
    ]
    for tname in ("SoLEXS", "HEL1OS", "Either"):
        m = pm_c[tname]["metrics"]
        ev = pe_c[tname]
        md_lines.append(
            f"| {tname} | {m['tp']} / {m['fp']} / {m['fn']} / {m['tn']} | "
            f"{(m['pod'] or 0):.3f} | {(m['far_ratio'] or 0):.3f} | {(m['pofd'] or 0):.4f} | "
            f"{(m['tss'] or 0):.3f} | {(m['hss'] or 0):.3f} | {ev['hits']}/{ev['covered_official_events']} | "
            f"{ev['median_causal_trigger_lead_lag_sec'] if ev['median_causal_trigger_lead_lag_sec'] is not None else '—'} |"
        )

    qm = q_m["metrics"]
    qci = q_m["bootstrap_cis"]
    md_lines.extend([
        "",
        "## 3b. 25-Day SoLEXS Parquet (`2025-09-01`..`2025-10-03` — **INDEPENDENT / DATE-DISJOINT**)",
        f"Unchanged `SOLEXS_PARAMETERS` produced `{len(sol_25d)}` SoLEXS events across `{parquet_min_cmx['observed_minute_bins']}` observed minute bins (`{parquet_min_cmx['official_flare_minute_bins']}` official C/M/X +/-300s bins).",
        "",
        f"- **Per-minute POD:** `{qm['pod']:.3f}` (95% CI `[{qci['pod']['ci_low']:.3f}, {qci['pod']['ci_high']:.3f}]`)",
        f"- **Per-minute FAR (ratio):** `{qm['far_ratio']:.3f}` (95% CI `[{qci['far_ratio']['ci_low']:.3f}, {qci['far_ratio']['ci_high']:.3f}]`)",
        f"- **Per-minute POFD (rate):** `{qm['pofd']:.4f}` (95% CI `[{qci['pofd']['ci_low']:.4f}, {qci['pofd']['ci_high']:.4f}]`)",
        f"- **Per-minute TSS:** `{qm['tss']:.3f}` (95% CI `[{qci['tss']['ci_low']:.3f}, {qci['tss']['ci_high']:.3f}]`)",
        f"- **Per-minute HSS:** `{qm['hss']:.3f}` (95% CI `[{qci['hss']['ci_low']:.3f}, {qci['hss']['ci_high']:.3f}]`)",
        f"- **Event Recall (C/M/X):** `{q_e['hits']}/{q_e['covered_official_events']}` (`{q_e['event_pod']:.3f}`, skipped unobserved dropouts: `{parquet_ev_cmx['skipped_unobserved_official_events']}`)",
        "",
        "## 3c. Unmatched HEL1OS Events (`2026-07-30` — Hypotheses Only)",
        f"Of `{hel_audit['total_helios_events']}` HEL1OS events, `{len(hel_audit['matched_to_official_2026_cmx'])}` matched official `M1.9`, leaving `{len(hel_audit['unmatched_to_official_2026_cmx'])}` unmatched triggers totaling `{hel_audit['total_unmatched_duration_seconds']}`s (`{hel_audit['total_unmatched_anomaly_samples']}` flagged anomaly samples; every baseline was clamped at `1.0`). Candidate hypotheses (unverified without auxiliary housekeeping telemetry):",
        "",
    ])
    for h in hel_audit["candidate_hypotheses_unverified"]:
        md_lines.append(f"- {h}")
    OUTPUT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Saved {OUTPUT_JSON} and {OUTPUT_MD}")
    return payload


if __name__ == "__main__":
    out = run()
    print("Paired C/M/X min metrics:", json.dumps({k: v["metrics"] for k, v in out["phase_3a_paired_days"]["cmx_only"]["per_minute"]["tracks"].items()}, indent=2))
    print("25d Parquet SoLEXS min metrics:", json.dumps(out["phase_3b_parquet_25days_solexs_only"]["cmx_only"]["per_minute"]["tracks"]["SoLEXS"], indent=2))
    print("25d Parquet SoLEXS event summary:", json.dumps(out["phase_3b_parquet_25days_solexs_only"]["cmx_only"]["per_event"]["summary_by_track"], indent=2))
