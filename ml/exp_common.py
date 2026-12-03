"""Shared chronological, windowing, metric, bootstrap, and audit helpers for KARN experiments."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
PARQUET_PATH = ROOT / "data" / "raw" / "solexs_explorer" / "SoLEXS_dataset.parquet"
PAIRED_FEATURES_PATH = ROOT / "data" / "processed" / "aditya_features.csv"
PAIRED_TIMELINE_PATH = ROOT / "data" / "processed" / "aditya_synced_timeline.csv"
PAIRED_LABELS_PATH = ROOT / "data" / "processed" / "aditya_labels.csv"
NOAA_2026_PATH = ROOT / "data" / "official" / "noaa_ncei_goes_flare_report_2026.csv"
RIDGE_MODEL_PATH = ROOT / "models" / "forecast" / "ridge_model.pkl"
NOWCASTING_SUMMARY_PATH = ROOT / "data" / "processed" / "nowcasting" / "nowcasting_summary.json"
EXPERIMENTS_RESULTS_DIR = ROOT / "results" / "experiments"

WINDOW_SIZE = 600
HORIZON_SECONDS = 120
FLARE_ACTIVE_THRESHOLD_COUNTS = 120.0  # >=95th percentile used in results/forecast_backtest.json
COLAB_RIDGE_TRAIN_DATES = ("2026-05-08", "2026-05-09")
COLAB_RIDGE_TEST_DATES = ("2026-05-10",)
PAIRED_DEV_DATES = ("2026-07-30", "2026-08-01")


def chronological_day_split(
    unique_dates: Sequence[str],
    n_val: int = 4,
    n_test: int = 4,
) -> dict[str, list[str]]:
    """Split sorted ISO date strings chronologically with zero overlap or leakage."""
    ordered = sorted(set(str(d) for d in unique_dates))
    if n_val < 1 or n_test < 1:
        raise ValueError("n_val and n_test must both be >= 1")
    if len(ordered) < n_val + n_test + 1:
        raise ValueError(
            f"Need at least {n_val + n_test + 1} unique dates, got {len(ordered)}"
        )
    n_train = len(ordered) - n_val - n_test
    train = ordered[:n_train]
    val = ordered[n_train : n_train + n_val]
    test = ordered[n_train + n_val :]

    assert not (set(train) & set(val))
    assert not (set(train) & set(test))
    assert not (set(val) & set(test))
    assert max(train) < min(val) < min(test) or (max(train) < min(val) and max(val) < min(test))
    return {"train": train, "val": val, "test": test}


def audit_date_leakage(
    eval_dates: Sequence[str],
    model_train_dates: Sequence[str] | None = None,
    nowcaster_tuned_dates: Sequence[str] = PAIRED_DEV_DATES,
) -> dict[str, Any]:
    """Audit chronological disjointness against training and historical dev dates."""
    eval_set = sorted(set(str(d) for d in eval_dates))
    train_set = sorted(set(str(d) for d in (model_train_dates or [])))
    colab_overlap = sorted(set(eval_set) & set(COLAB_RIDGE_TRAIN_DATES))
    model_overlap = sorted(set(eval_set) & set(train_set))
    nowcaster_overlap = sorted(set(eval_set) & set(nowcaster_tuned_dates))
    return {
        "eval_date_range": [eval_set[0], eval_set[-1]] if eval_set else [],
        "eval_dates": eval_set,
        "overlap_with_model_train": model_overlap,
        "overlap_with_colab_ridge_train": colab_overlap,
        "overlap_with_paired_dev_dates": nowcaster_overlap,
        "disjoint_from_model_train": len(model_overlap) == 0,
        "disjoint_from_colab_ridge_train": len(colab_overlap) == 0,
        "independent_of_paired_dev_dates": len(nowcaster_overlap) == 0,
    }


def load_solexs_parquet(path: Path = PARQUET_PATH) -> pd.DataFrame:
    """Load the 25-day SoLEXS parquet sorted by integer UTC timestamp."""
    if not path.exists():
        raise FileNotFoundError(f"SoLEXS parquet not found: {path}")
    df = pd.read_parquet(path, columns=["DATE", "TIME", "COUNTS"]).copy()
    df["TIME_SEC"] = pd.to_numeric(df["TIME"], errors="coerce").round().astype(np.int64)
    df["DATE_STR"] = pd.to_datetime(df["TIME_SEC"], unit="s", utc=True).dt.strftime("%Y-%m-%d")
    df["COUNTS"] = pd.to_numeric(df["COUNTS"], errors="coerce").astype(np.float64)
    return df.sort_values("TIME_SEC").reset_index(drop=True)


def load_paired_fits_series(
    features_path: Path = PAIRED_FEATURES_PATH,
    timeline_path: Path = PAIRED_TIMELINE_PATH,
) -> pd.DataFrame:
    """Load paired FITS synchronized telemetry indexed by UTC date and timestamp."""
    if not features_path.exists():
        raise FileNotFoundError(f"Paired features missing: {features_path}")
    feat = pd.read_csv(
        features_path,
        usecols=["timestamp", "solexs_flux", "hel1os_flux", "quality_flag", "anomaly_flag"],
    )
    feat["timestamp"] = pd.to_datetime(feat["timestamp"], utc=True, errors="raise")
    if timeline_path.exists():
        tl = pd.read_csv(timeline_path, usecols=["timestamp", "partition_id"])
        tl["timestamp"] = pd.to_datetime(tl["timestamp"], utc=True, errors="raise")
        feat = feat.merge(tl, on="timestamp", how="left")
    else:
        feat["partition_id"] = feat["timestamp"].dt.strftime("day_%Y%m%d")
    feat["DATE_STR"] = feat["timestamp"].dt.strftime("%Y-%m-%d")
    epoch = pd.Timestamp("1970-01-01T00:00:00Z")
    feat["TIME_SEC"] = (feat["timestamp"] - epoch).dt.total_seconds().round().astype(np.int64)
    feat["COUNTS"] = pd.to_numeric(feat["solexs_flux"], errors="coerce").astype(np.float64)
    return feat.sort_values("TIME_SEC").reset_index(drop=True)


def iter_contiguous_1s_runs(
    times_sec: np.ndarray,
    counts: np.ndarray,
    min_length: int = 1,
) -> Iterator[tuple[int, int, np.ndarray, np.ndarray]]:
    """Yield (start_idx, end_idx_exclusive, run_times, run_counts) for finite 1s runs."""
    t_arr = np.asarray(times_sec, dtype=np.int64)
    c_arr = np.asarray(counts, dtype=np.float64)
    valid = np.isfinite(c_arr)
    n = len(c_arr)
    i = 0
    while i < n:
        if not valid[i]:
            i += 1
            continue
        j = i + 1
        while j < n and valid[j] and (t_arr[j] - t_arr[j - 1] == 1):
            j += 1
        if j - i >= min_length:
            yield i, j, t_arr[i:j], c_arr[i:j]
        i = j


def build_600s_120s_windows(
    times_sec: np.ndarray,
    counts: np.ndarray,
    window_size: int = WINDOW_SIZE,
    horizon: int = HORIZON_SECONDS,
    stride: int = 1,
) -> dict[str, np.ndarray]:
    """Build contiguous causal 600s->t+120s regression and horizon arrays."""
    span = window_size + horizon
    w_list: list[np.ndarray] = []
    yt_list: list[np.ndarray] = []
    yc_list: list[np.ndarray] = []
    t_now_list: list[np.ndarray] = []
    t_target_list: list[np.ndarray] = []
    run_idx_list: list[np.ndarray] = []
    end_pos_list: list[np.ndarray] = []

    run_id = 0
    for _, _, run_t, run_c in iter_contiguous_1s_runs(times_sec, counts, min_length=span):
        win = sliding_window_view(run_c[:-horizon], window_size)[::stride]
        # Index of last element t inside run_c is window_size - 1 + k*stride
        k_indices = np.arange(window_size - 1, len(run_c) - horizon, stride, dtype=np.int64)
        y_true = run_c[k_indices + horizon]
        y_curr = win[:, -1]
        t_now = run_t[k_indices]
        t_target = run_t[k_indices + horizon]

        w_list.append(win.astype(np.float32, copy=False))
        yt_list.append(y_true.astype(np.float64))
        yc_list.append(y_curr.astype(np.float64))
        t_now_list.append(t_now)
        t_target_list.append(t_target)
        run_idx_list.append(np.full(len(win), run_id, dtype=np.int32))
        end_pos_list.append(k_indices)
        run_id += 1

    if not w_list:
        return {
            "windows": np.empty((0, window_size), dtype=np.float32),
            "y_true": np.empty((0,), dtype=np.float64),
            "y_current": np.empty((0,), dtype=np.float64),
            "t_now": np.empty((0,), dtype=np.int64),
            "t_target": np.empty((0,), dtype=np.int64),
        }
    return {
        "windows": np.concatenate(w_list, axis=0),
        "y_true": np.concatenate(yt_list),
        "y_current": np.concatenate(yc_list),
        "t_now": np.concatenate(t_now_list),
        "t_target": np.concatenate(t_target_list),
    }


FEATURE_SCALES = (10, 30, 60, 120, 300, 600)
QUIET_BASELINE_SECONDS = 900
QUIET_BASELINE_QUANTILE = 0.20


def engineered_feature_names() -> list[str]:
    """Return ordered feature names produced by `extract_causal_features_from_run`."""
    names = ["last_val", "log_last"]
    for w in FEATURE_SCALES:
        names.extend([f"mean_{w}", f"max_{w}", f"std_{w}", f"min_{w}"])
    for w in FEATURE_SCALES:
        names.extend([f"slope_{w}", f"log_slope_{w}"])
    names.extend(
        [
            "log_ratio_10_60",
            "log_ratio_30_120",
            "log_ratio_30_300",
            "log_ratio_60_600",
            "log_ratio_last_600",
            "log_peak_to_mean_600",
            "time_since_max_600",
            "drawdown_ratio_600",
            "quiet_baseline_900",
            "log_ratio_last_baseline",
            "log_ratio_mean30_baseline",
            "excess_over_baseline",
        ]
    )
    return names


def extract_causal_features_from_run(
    run_counts: np.ndarray,
    window_size: int = WINDOW_SIZE,
    horizon: int = HORIZON_SECONDS,
    stride: int = 1,
    include_target: bool = True,
) -> dict[str, np.ndarray]:
    """Vectorized strictly causal Phase 1b/2 features along one contiguous 1s run.

    Every feature at index `t` uses only samples <= `t`. When `include_target=True`,
    rows stop at `len(run_counts) - horizon - 1` so `y_true = run_counts[t + horizon]`
    and `future_block = run_counts[t + 1 .. t + horizon]` are fully observed.
    """
    c = np.asarray(run_counts, dtype=np.float64)
    n = len(c)
    min_needed = window_size + (horizon if include_target else 0)
    if n < min_needed:
        n_feat = len(engineered_feature_names())
        return {
            "X": np.empty((0, n_feat), dtype=np.float32),
            "y_current": np.empty((0,), dtype=np.float64),
            "y_true": np.empty((0,), dtype=np.float64),
            "quiet_baseline": np.empty((0,), dtype=np.float64),
            "win_max_600": np.empty((0,), dtype=np.float64),
            "idx_now": np.empty((0,), dtype=np.int64),
        }

    end_exclusive = n - horizon if include_target else n
    idx_now = np.arange(window_size - 1, end_exclusive, stride, dtype=np.int64)
    s = pd.Series(c[:end_exclusive])
    log_c = np.log1p(np.clip(c[:end_exclusive], 0.0, None))

    cols: list[np.ndarray] = [
        c[idx_now],
        log_c[idx_now],
    ]

    scale_means: dict[int, np.ndarray] = {}
    scale_maxs: dict[int, np.ndarray] = {}
    for w in FEATURE_SCALES:
        roll = s.rolling(w, min_periods=w)
        r_mean = roll.mean().to_numpy(dtype=np.float64)[idx_now]
        r_max = roll.max().to_numpy(dtype=np.float64)[idx_now]
        r_std = roll.std(ddof=0).to_numpy(dtype=np.float64)[idx_now]
        r_min = roll.min().to_numpy(dtype=np.float64)[idx_now]
        scale_means[w] = r_mean
        scale_maxs[w] = r_max
        cols.extend([r_mean, r_max, r_std, r_min])

    for w in FEATURE_SCALES:
        prev_idx = idx_now - (w - 1)
        slope = (c[idx_now] - c[prev_idx]) / float(w - 1)
        log_slope = (log_c[idx_now] - log_c[prev_idx]) / float(w - 1)
        cols.extend([slope, log_slope])

    log_m10 = np.log1p(np.clip(scale_means[10], 0.0, None))
    log_m30 = np.log1p(np.clip(scale_means[30], 0.0, None))
    log_m60 = np.log1p(np.clip(scale_means[60], 0.0, None))
    log_m120 = np.log1p(np.clip(scale_means[120], 0.0, None))
    log_m300 = np.log1p(np.clip(scale_means[300], 0.0, None))
    log_m600 = np.log1p(np.clip(scale_means[600], 0.0, None))
    log_max600 = np.log1p(np.clip(scale_maxs[600], 0.0, None))
    log_last = log_c[idx_now]

    # Time since most recent max over the trailing 600s window (0..599s)
    win600 = sliding_window_view(c[:end_exclusive], window_size)[::stride]
    time_since_max = np.argmax(win600[:, ::-1], axis=1).astype(np.float64)
    drawdown = c[idx_now] / np.maximum(scale_maxs[600], 1.0)

    # Causal trailing 900s 20th percentile baseline (falls back cleanly to >=600s at start)
    quiet_bg = (
        s.rolling(QUIET_BASELINE_SECONDS, min_periods=window_size)
        .quantile(QUIET_BASELINE_QUANTILE)
        .clip(lower=1.0)
        .to_numpy(dtype=np.float64)[idx_now]
    )
    log_bg = np.log1p(np.clip(quiet_bg, 0.0, None))

    cols.extend(
        [
            log_m10 - log_m60,
            log_m30 - log_m120,
            log_m30 - log_m300,
            log_m60 - log_m600,
            log_last - log_m600,
            log_max600 - log_m600,
            time_since_max,
            drawdown,
            quiet_bg,
            log_last - log_bg,
            log_m30 - log_bg,
            c[idx_now] - quiet_bg,
        ]
    )

    X = np.column_stack(cols).astype(np.float32)
    y_true = c[idx_now + horizon] if include_target else np.empty((0,), dtype=np.float64)
    return {
        "X": X,
        "y_current": c[idx_now],
        "y_true": y_true,
        "quiet_baseline": quiet_bg,
        "win_max_600": scale_maxs[600],
        "idx_now": idx_now,
    }


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Compute count, MAE, RMSE, and R2 for a regression prediction vector."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if len(yt) == 0:
        return {"count": 0, "mae": None, "rmse": None, "r2": None}
    var = float(np.var(yt))
    return {
        "count": int(len(yt)),
        "mae": float(mean_absolute_error(yt, yp)),
        "rmse": float(root_mean_squared_error(yt, yp)),
        "r2": float(r2_score(yt, yp)) if var > 0 else None,
    }


def metrics_from_confusion(
    tp: int,
    fp: int,
    fn: int,
    tn: int,
    brier_sum: float | None = None,
    base_rate: float | None = None,
) -> dict[str, Any]:
    """Compute contingency table metrics: POD, POFD, FAR, Precision, CSI, TSS, HSS, Brier."""
    tp_i, fp_i, fn_i, tn_i = int(tp), int(fp), int(fn), int(tn)
    total = tp_i + fp_i + fn_i + tn_i
    positives = tp_i + fn_i
    negatives = fp_i + tn_i
    pred_pos = tp_i + fp_i

    pod = float(tp_i / positives) if positives > 0 else None
    pofd = float(fp_i / negatives) if negatives > 0 else None
    far_ratio = float(fp_i / pred_pos) if pred_pos > 0 else 0.0
    precision = float(tp_i / pred_pos) if pred_pos > 0 else None
    f1 = (
        float(2 * tp_i / (2 * tp_i + fp_i + fn_i))
        if (2 * tp_i + fp_i + fn_i) > 0
        else None
    )
    csi = float(tp_i / (tp_i + fp_i + fn_i)) if (tp_i + fp_i + fn_i) > 0 else None
    tss = float(pod - pofd) if (pod is not None and pofd is not None) else None

    hss_denom = (tp_i + fn_i) * (fn_i + tn_i) + (tp_i + fp_i) * (fp_i + tn_i)
    hss = float(2.0 * (tp_i * tn_i - fp_i * fn_i) / hss_denom) if hss_denom > 0 else None

    out: dict[str, Any] = {
        "total": total,
        "positives": positives,
        "negatives": negatives,
        "predicted_positives": pred_pos,
        "tp": tp_i,
        "fp": fp_i,
        "fn": fn_i,
        "tn": tn_i,
        "pod": pod,
        "pofd": pofd,
        "far_ratio": far_ratio,
        "precision": precision,
        "f1": f1,
        "csi": csi,
        "tss": tss,
        "hss": hss,
        "observed_rate": float(positives / total) if total > 0 else None,
        "predicted_rate": float(pred_pos / total) if total > 0 else None,
    }
    if brier_sum is not None and total > 0:
        brier = float(brier_sum / total)
        out["brier"] = brier
        ref_p = float(base_rate) if base_rate is not None else float(positives / total)
        # Climatological reference Brier score evaluated on actual outcomes
        # sum((ref_p - y)^2) / N = (positives*(1-ref_p)^2 + negatives*(ref_p^2)) / total
        brier_clim = float(
            (positives * ((1.0 - ref_p) ** 2) + negatives * (ref_p ** 2)) / total
        )
        out["brier_climatology"] = brier_clim
        out["bss"] = float(1.0 - brier / brier_clim) if brier_clim > 0 else None
    else:
        out["brier"] = None
        out["brier_climatology"] = None
        out["bss"] = None
    return out


def reliability_table(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 5,
) -> list[dict[str, Any]]:
    """Compute probability calibration / reliability curve bins."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_prob, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == n_bins - 1:
            mask = (yp >= lo) & (yp <= hi)
        else:
            mask = (yp >= lo) & (yp < hi)
        cnt = int(mask.sum())
        bins.append(
            {
                "bin_low": lo,
                "bin_high": hi,
                "count": cnt,
                "positives": int(yt[mask].sum()) if cnt > 0 else 0,
                "mean_pred_prob": float(yp[mask].mean()) if cnt > 0 else None,
                "observed_freq": float(yt[mask].mean()) if cnt > 0 else None,
            }
        )
    return bins


def contingency_metrics(
    y_true_bin: np.ndarray,
    y_pred_bin: np.ndarray,
    y_prob: np.ndarray | None = None,
    base_rate: float | None = None,
) -> dict[str, Any]:
    """Compute binary contingency table and skill metrics from arrays."""
    yt = np.asarray(y_true_bin, dtype=bool)
    yp = np.asarray(y_pred_bin, dtype=bool)
    if len(yt) != len(yp):
        raise ValueError("y_true_bin and y_pred_bin must have equal length")
    tp = int(np.logical_and(yt, yp).sum())
    fp = int(np.logical_and(~yt, yp).sum())
    fn = int(np.logical_and(yt, ~yp).sum())
    tn = int(np.logical_and(~yt, ~yp).sum())
    brier_sum = None
    if y_prob is not None:
        probs = np.asarray(y_prob, dtype=np.float64)
        brier_sum = float(np.sum((probs - yt.astype(np.float64)) ** 2))
    res = metrics_from_confusion(tp, fp, fn, tn, brier_sum=brier_sum, base_rate=base_rate)
    if y_prob is not None:
        res["reliability_bins"] = reliability_table(yt.astype(np.float64), np.asarray(y_prob, dtype=np.float64))
    return res


def day_block_bootstrap_ci(
    day_records: Sequence[dict[str, Any]],
    stat_fn: Callable[[Sequence[dict[str, Any]]], float | None],
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute percentile bootstrap CI by resampling whole days with replacement."""
    records = list(day_records)
    point = stat_fn(records)
    n_days = len(records)
    if n_days == 0 or point is None or not np.isfinite(point):
        return {
            "point": None if point is None or not np.isfinite(point) else float(point),
            "ci_low": None,
            "ci_high": None,
            "n_days": n_days,
            "n_boot": n_boot,
            "valid_replicates": 0,
            "seed": seed,
        }
    if n_days == 1:
        return {
            "point": float(point),
            "ci_low": float(point),
            "ci_high": float(point),
            "n_days": 1,
            "n_boot": n_boot,
            "valid_replicates": n_boot,
            "seed": seed,
            "note": "Single day cannot produce non-degenerate day-block variance",
        }

    rng = np.random.default_rng(seed)
    boot_vals: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n_days, size=n_days)
        sample = [records[int(k)] for k in idx]
        val = stat_fn(sample)
        if val is not None and np.isfinite(val):
            boot_vals.append(float(val))

    if len(boot_vals) < max(10, int(0.05 * n_boot)):
        return {
            "point": float(point),
            "ci_low": None,
            "ci_high": None,
            "n_days": n_days,
            "n_boot": n_boot,
            "valid_replicates": len(boot_vals),
            "seed": seed,
            "note": "Insufficient valid bootstrap replicates (degenerate samples)",
        }

    arr = np.asarray(boot_vals, dtype=np.float64)
    return {
        "point": float(point),
        "ci_low": float(np.quantile(arr, alpha / 2.0)),
        "ci_high": float(np.quantile(arr, 1.0 - alpha / 2.0)),
        "n_days": n_days,
        "n_boot": n_boot,
        "valid_replicates": int(len(arr)),
        "seed": seed,
    }


def write_json(path: Path, payload: Any) -> Path:
    """Write deterministic JSON output, creating parent directories if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path
