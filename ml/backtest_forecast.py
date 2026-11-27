"""Local chronological sanity backtest for the 120s-ahead Ridge forecaster.

Evaluates Persistence (y_hat(t+120) = y(t)) vs the frozen Colab Ridge model
(`models/forecast/ridge_model.pkl`) on real local SoLEXS COUNTS telemetry:
  1. `data/raw/solexs_explorer/SoLEXS_dataset.parquet` (25 days, 2025-09-01..2025-10-03)
  2. `data/processed/aditya_features.csv` (2 paired FITS days, 2026-07-30 & 2026-08-01)

Because the original Colab training dataset (2026-05-08..10) and training code
are not in this repository, overlap with Colab training cannot be independently
ruled out; this script therefore labels all outputs clearly as a
"local sanity backtest", not an independent test.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
PARQUET_PATH = ROOT / "data" / "raw" / "solexs_explorer" / "SoLEXS_dataset.parquet"
PAIRED_PATH = ROOT / "data" / "processed" / "aditya_features.csv"
MODEL_PATH = ROOT / "models" / "forecast" / "ridge_model.pkl"
OUTPUT_JSON = ROOT / "results" / "forecast_backtest.json"
OUTPUT_PLOT = ROOT / "results" / "forecast_backtest_flare.png"

WINDOW_SIZE = 600
HORIZON_SECONDS = 120
FLARE_ACTIVE_THRESHOLD_COUNTS = 120.0  # >= 95th percentile (~5x median 23 counts/s)


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    if len(y_true) == 0:
        return {"count": 0, "mae": None, "rmse": None, "r2": None}
    return {
        "count": int(len(y_true)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)) if np.var(y_true) > 0 else None,
    }


def _evaluate_contiguous_series(
    times_sec: np.ndarray,
    counts: np.ndarray,
    model: Any,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact 1s-cadence sliding 600s->t+120s windows across finite runs."""
    valid = np.isfinite(times_sec) & np.isfinite(counts)
    t_all: list[np.ndarray] = []
    y_true_all: list[np.ndarray] = []
    y_pers_all: list[np.ndarray] = []
    y_ridge_all: list[np.ndarray] = []
    active_all: list[np.ndarray] = []

    span = WINDOW_SIZE + HORIZON_SECONDS
    n = len(counts)
    i = 0
    while i < n:
        if not valid[i]:
            i += 1
            continue
        j = i + 1
        while j < n and valid[j] and (times_sec[j] - times_sec[j - 1] == 1):
            j += 1
        run_len = j - i
        if run_len >= span:
            run_c = counts[i:j].astype(np.float32, copy=False)
            run_t = times_sec[i:j]
            # windows[k] is [k .. k+599], target is index k+719 (= t + 120s)
            win = sliding_window_view(run_c[:-HORIZON_SECONDS], WINDOW_SIZE)[::stride]
            y_true = run_c[span - 1:][::stride]
            y_pers = win[:, -1]
            target_times = run_t[span - 1:][::stride]
            is_active = (win.max(axis=1) >= FLARE_ACTIVE_THRESHOLD_COUNTS) | (y_true >= FLARE_ACTIVE_THRESHOLD_COUNTS)

            preds = np.empty(len(win), dtype=np.float64)
            batch_size = 50000
            for start in range(0, len(win), batch_size):
                preds[start:start + batch_size] = model.predict(win[start:start + batch_size])

            t_all.append(target_times)
            y_true_all.append(y_true.astype(np.float64))
            y_pers_all.append(y_pers.astype(np.float64))
            y_ridge_all.append(preds)
            active_all.append(is_active)
        i = j

    if not y_true_all:
        empty_f = np.array([], dtype=np.float64)
        return np.array([], dtype=np.int64), empty_f, empty_f, empty_f, np.array([], dtype=bool)
    return (
        np.concatenate(t_all),
        np.concatenate(y_true_all),
        np.concatenate(y_pers_all),
        np.concatenate(y_ridge_all),
        np.concatenate(active_all),
    )


def _summarize_split(y_true: np.ndarray, y_pers: np.ndarray, y_ridge: np.ndarray, is_active: np.ndarray) -> dict[str, Any]:
    quiet_mask = ~is_active
    active_mask = is_active
    return {
        "overall": {
            "persistence": _regression_metrics(y_true, y_pers),
            "ridge": _regression_metrics(y_true, y_ridge),
        },
        "quiet_windows": {
            "persistence": _regression_metrics(y_true[quiet_mask], y_pers[quiet_mask]),
            "ridge": _regression_metrics(y_true[quiet_mask], y_ridge[quiet_mask]),
        },
        "flare_active_windows": {
            "persistence": _regression_metrics(y_true[active_mask], y_pers[active_mask]),
            "ridge": _regression_metrics(y_true[active_mask], y_ridge[active_mask]),
        },
    }


def _plot_flare_window(
    times_sec: np.ndarray,
    y_true: np.ndarray,
    y_pers: np.ndarray,
    y_ridge: np.ndarray,
    output_plot: Path,
) -> dict[str, Any]:
    """Plot actual vs Persistence vs Ridge around the strongest flare peak."""
    peak_idx = int(np.argmax(y_true))
    peak_time = int(times_sec[peak_idx])
    lo_time = peak_time - 900
    hi_time = peak_time + 900
    mask = (times_sec >= lo_time) & (times_sec <= hi_time)

    ts = pd.to_datetime(times_sec[mask], unit="s", utc=True)
    yt = y_true[mask]
    yp = y_pers[mask]
    yr = y_ridge[mask]

    fig, ax = plt.subplots(figsize=(11, 5), dpi=150)
    ax.plot(ts, yt, label="Actual SoLEXS COUNTS (t + 120s)", color="#1f77b4", linewidth=1.8)
    ax.plot(ts, yr, label="Ridge 120s Forecast", color="#d62728", linewidth=1.6)
    ax.plot(ts, yp, label="Persistence Baseline (y(t))", color="#7f7f7f", linestyle="--", linewidth=1.2, alpha=0.85)
    ax.set_title("Local Sanity Backtest — SoLEXS 120s-Ahead Forecast During Real Flare Window")
    ax.set_xlabel("UTC Time")
    ax.set_ylabel("SoLEXS Count Rate (counts/s)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper right")
    fig.autofmt_xdate()
    fig.tight_layout()
    output_plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_plot)
    plt.close(fig)

    return {
        "plot_path": str(output_plot.relative_to(ROOT)).replace("\\", "/"),
        "peak_timestamp_utc": pd.to_datetime(peak_time, unit="s", utc=True).isoformat(),
        "peak_actual_counts": float(y_true[peak_idx]),
        "peak_ridge_prediction": float(y_ridge[peak_idx]),
        "peak_persistence_prediction": float(y_pers[peak_idx]),
        "window_start_utc": ts.min().isoformat(),
        "window_end_utc": ts.max().isoformat(),
        "window_points": int(mask.sum()),
    }


def run_backtest() -> dict[str, Any]:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Ridge artifact missing: {MODEL_PATH}")
    if not PARQUET_PATH.exists():
        raise FileNotFoundError(f"SoLEXS parquet missing: {PARQUET_PATH}")

    model = joblib.load(MODEL_PATH)

    # 1. Load 25-day SoLEXS parquet chronologically
    parquet_df = pd.read_parquet(PARQUET_PATH, columns=["DATE", "TIME", "COUNTS"])
    parquet_df = parquet_df.sort_values("TIME").reset_index(drop=True)
    parquet_df["DATE_STR"] = pd.to_datetime(parquet_df["DATE"]).dt.strftime("%Y-%m-%d")

    unique_dates = sorted(parquet_df["DATE_STR"].unique().tolist())
    split_idx = int(0.8 * len(unique_dates))
    early_dates = set(unique_dates[:split_idx])
    late_dates = set(unique_dates[split_idx:])

    t_parts, yt_parts, yp_parts, yr_parts, act_parts, is_late_parts = [], [], [], [], [], []
    for date_str, group in parquet_df.groupby("DATE_STR", sort=True):
        times_sec = pd.to_numeric(group["TIME"], errors="coerce").to_numpy(dtype=np.float64)
        counts = pd.to_numeric(group["COUNTS"], errors="coerce").to_numpy(dtype=np.float64)
        # Keep only integer seconds cleanly
        t_out, yt, yp, yr, act = _evaluate_contiguous_series(times_sec.astype(np.int64, copy=False), counts, model, stride=1)
        if len(yt):
            t_parts.append(t_out)
            yt_parts.append(yt)
            yp_parts.append(yp)
            yr_parts.append(yr)
            act_parts.append(act)
            is_late_parts.append(np.full(len(yt), date_str in late_dates, dtype=bool))

    t_all = np.concatenate(t_parts)
    yt_all = np.concatenate(yt_parts)
    yp_all = np.concatenate(yp_parts)
    yr_all = np.concatenate(yr_parts)
    act_all = np.concatenate(act_parts)
    late_mask = np.concatenate(is_late_parts)
    early_mask = ~late_mask

    flare_plot_info = _plot_flare_window(t_all, yt_all, yp_all, yr_all, OUTPUT_PLOT)

    # 2. Also evaluate the two paired FITS partitions in aditya_features.csv
    paired_summary: dict[str, Any] = {}
    if PAIRED_PATH.exists():
        paired_df = pd.read_csv(PAIRED_PATH, usecols=["timestamp", "solexs_flux"]).copy()
        paired_df["ts"] = pd.to_datetime(paired_df["timestamp"], utc=True)
        paired_df = paired_df.sort_values("ts").reset_index(drop=True)
        times_sec = (paired_df["ts"] - paired_df["ts"].iloc[0]).dt.total_seconds().round().to_numpy(dtype=np.int64)
        counts = pd.to_numeric(paired_df["solexs_flux"], errors="coerce").to_numpy(dtype=np.float64)
        _, pyt, pyp, pyr, pact = _evaluate_contiguous_series(times_sec, counts, model, stride=1)
        paired_summary = _summarize_split(pyt, pyp, pyr, pact)

    result = {
        "evaluation_label": "local sanity backtest (NOT an independent test; Colab training script/data are absent so training overlap cannot be completely ruled out)",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_path": str(MODEL_PATH.relative_to(ROOT)).replace("\\", "/"),
        "feature": "solexs_flux (COUNTS)",
        "units": "counts/s",
        "window_size_seconds": WINDOW_SIZE,
        "horizon_seconds": HORIZON_SECONDS,
        "flare_active_definition": f"max(600s window) >= {FLARE_ACTIVE_THRESHOLD_COUNTS} or target >= {FLARE_ACTIVE_THRESHOLD_COUNTS} counts/s (>=95th percentile of SoLEXS_dataset.parquet)",
        "solexs_parquet": {
            "source": str(PARQUET_PATH.relative_to(ROOT)).replace("\\", "/"),
            "dates_total": len(unique_dates),
            "date_range": [unique_dates[0], unique_dates[-1]],
            "chronological_split": {
                "early_dates": sorted(early_dates),
                "late_dates": sorted(late_dates),
            },
            "all_dates": _summarize_split(yt_all, yp_all, yr_all, act_all),
            "early_chronological_slice": _summarize_split(yt_all[early_mask], yp_all[early_mask], yr_all[early_mask], act_all[early_mask]),
            "late_chronological_slice": _summarize_split(yt_all[late_mask], yp_all[late_mask], yr_all[late_mask], act_all[late_mask]),
        },
        "paired_fits_days": paired_summary,
        "flare_window_plot": flare_plot_info,
    }

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    summary = run_backtest()
    print(json.dumps(summary["solexs_parquet"]["all_dates"], indent=2))
    print("Late slice:", json.dumps(summary["solexs_parquet"]["late_chronological_slice"]["overall"], indent=2))
    print("Paired days:", json.dumps(summary["paired_fits_days"]["overall"], indent=2))
    print(f"Saved JSON: {OUTPUT_JSON}")
    print(f"Saved Plot: {OUTPUT_PLOT}")
