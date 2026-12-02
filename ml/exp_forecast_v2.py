"""Phase 1 Experiments: 120s-Ahead SoLEXS Count-Rate Forecast v2.

Evaluates:
  - Persistence baseline: y_hat(t+120) = y(t)
  - Current Ridge baseline: frozen Colab Ridge (models/forecast/ridge_model.pkl)
  - v2a: Ridge on log1p(600s counts) -> predict log1p(y(t+120)), convert via expm1
  - v2b-ridge: Ridge on 50 causal multi-scale engineered features -> predict log-delta
  - v2b-hgb: HistGradientBoostingRegressor on 50 causal features -> predict log-delta
  - v2c (stretch): PyTorch MLP (seeded, early stopping on val) -> predict log-delta

Splits:
  - Parquet (2025-09-01..2025-10-03, 25 days): chronological 17 train / 4 val / 4 test
  - Paired FITS (2026-07-30, 2026-08-01): held-out out-of-time test set (never trained on)
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.exp_common import (
    EXPERIMENTS_RESULTS_DIR,
    FLARE_ACTIVE_THRESHOLD_COUNTS,
    HORIZON_SECONDS,
    RIDGE_MODEL_PATH,
    ROOT,
    WINDOW_SIZE,
    audit_date_leakage,
    chronological_day_split,
    day_block_bootstrap_ci,
    engineered_feature_names,
    extract_causal_features_from_run,
    iter_contiguous_1s_runs,
    load_paired_fits_series,
    load_solexs_parquet,
    regression_metrics,
    write_json,
)

MODELS_V2_DIR = ROOT / "models" / "forecast_v2"
OUTPUT_JSON = EXPERIMENTS_RESULTS_DIR / "forecast_v2.json"
PLOT_COMPARISON = EXPERIMENTS_RESULTS_DIR / "forecast_v2_comparison.png"
PLOT_TRACE = EXPERIMENTS_RESULTS_DIR / "forecast_v2_flare_trace.png"
SEED = 42


def _build_split_arrays(
    df: pd.DataFrame,
    dates: list[str],
    include_raw_windows: bool = True,
) -> dict[str, Any]:
    """Extract contiguous 1s 600s->t+120s targets and causal features per day."""
    sub = df[df["DATE_STR"].isin(dates)]
    x_eng_parts: list[np.ndarray] = []
    win_parts: list[np.ndarray] = []
    yc_parts: list[np.ndarray] = []
    yt_parts: list[np.ndarray] = []
    tmax_parts: list[np.ndarray] = []
    wmax_parts: list[np.ndarray] = []
    day_labels: list[str] = []
    day_slices: list[tuple[str, int, int]] = []
    cursor = 0

    for date_str in sorted(dates):
        g = sub[sub["DATE_STR"] == date_str].sort_values("TIME_SEC")
        if g.empty:
            continue
        t_arr = g["TIME_SEC"].to_numpy(dtype=np.int64)
        c_arr = g["COUNTS"].to_numpy(dtype=np.float64)
        day_start = cursor
        for _, _, run_t, run_c in iter_contiguous_1s_runs(t_arr, c_arr, min_length=WINDOW_SIZE + HORIZON_SECONDS):
            feats = extract_causal_features_from_run(
                run_c, window_size=WINDOW_SIZE, horizon=HORIZON_SECONDS, stride=1, include_target=True
            )
            n_win = len(feats["y_true"])
            if n_win == 0:
                continue
            x_eng_parts.append(feats["X"])
            yc_parts.append(feats["y_current"])
            yt_parts.append(feats["y_true"])
            wmax_parts.append(feats["win_max_600"])
            tmax_parts.append(run_t[feats["idx_now"] + HORIZON_SECONDS])
            if include_raw_windows:
                win = sliding_window_view(run_c[:-HORIZON_SECONDS], WINDOW_SIZE).astype(np.float32, copy=False)
                win_parts.append(win)
            cursor += n_win
        if cursor > day_start:
            day_slices.append((date_str, day_start, cursor))
            day_labels.append(date_str)

    return {
        "X_eng": np.concatenate(x_eng_parts, axis=0),
        "windows": np.concatenate(win_parts, axis=0) if (include_raw_windows and win_parts) else None,
        "y_curr": np.concatenate(yc_parts),
        "y_true": np.concatenate(yt_parts),
        "t_target": np.concatenate(tmax_parts),
        "win_max_600": np.concatenate(wmax_parts),
        "day_slices": day_slices,
        "dates_present": day_labels,
    }


def _fit_ridge_log1p_streaming(
    df: pd.DataFrame,
    train_dates: list[str],
    alphas: tuple[float, ...] = (1.0, 10.0, 100.0, 1000.0, 10000.0),
) -> dict[float, Ridge]:
    """Fit exact L2 Ridge models on log1p(600s counts) via float64 sufficient statistics."""
    sub = df[df["DATE_STR"].isin(train_dates)]
    d = WINDOW_SIZE
    sum_x = np.zeros(d, dtype=np.float64)
    sum_y = 0.0
    xtx = np.zeros((d, d), dtype=np.float64)
    xty = np.zeros(d, dtype=np.float64)
    n_tot = 0

    for date_str in sorted(train_dates):
        g = sub[sub["DATE_STR"] == date_str].sort_values("TIME_SEC")
        t_arr = g["TIME_SEC"].to_numpy(dtype=np.int64)
        c_arr = g["COUNTS"].to_numpy(dtype=np.float64)
        for _, _, _, run_c in iter_contiguous_1s_runs(t_arr, c_arr, min_length=WINDOW_SIZE + HORIZON_SECONDS):
            log_r = np.log1p(np.clip(run_c, 0.0, None))
            win = sliding_window_view(log_r[:-HORIZON_SECONDS], WINDOW_SIZE)
            y_log = log_r[WINDOW_SIZE + HORIZON_SECONDS - 1 :]
            bs = 40000
            for start in range(0, len(win), bs):
                xb = np.asarray(win[start : start + bs], dtype=np.float64)
                yb = np.asarray(y_log[start : start + bs], dtype=np.float64)
                sum_x += xb.sum(axis=0)
                sum_y += float(yb.sum())
                xtx += xb.T @ xb
                xty += xb.T @ yb
                n_tot += len(xb)

    mean_x = sum_x / n_tot
    mean_y = sum_y / n_tot
    cov_x = xtx - n_tot * np.outer(mean_x, mean_x)
    cov_xy = xty - n_tot * mean_x * mean_y

    models: dict[float, Ridge] = {}
    eye = np.eye(d, dtype=np.float64)
    for alpha in alphas:
        w = np.linalg.solve(cov_x + float(alpha) * eye, cov_xy)
        b = float(mean_y - mean_x @ w)
        est = Ridge(alpha=float(alpha))
        est.coef_ = w
        est.intercept_ = b
        est.n_features_in_ = d
        models[float(alpha)] = est
    return models


def _predict_ridge_log1p(model: Ridge, windows: np.ndarray, batch_size: int = 50000) -> np.ndarray:
    preds = np.empty(len(windows), dtype=np.float64)
    for s in range(0, len(windows), batch_size):
        xb = np.log1p(np.clip(windows[s : s + batch_size].astype(np.float64), 0.0, None))
        log_pred = model.predict(xb)
        preds[s : s + batch_size] = np.expm1(np.clip(log_pred, 0.0, 20.0))
    return np.clip(preds, 0.0, None)


def _predict_raw_ridge(model: Any, windows: np.ndarray, batch_size: int = 50000) -> np.ndarray:
    preds = np.empty(len(windows), dtype=np.float64)
    for s in range(0, len(windows), batch_size):
        preds[s : s + batch_size] = model.predict(windows[s : s + batch_size])
    return preds


def _delta_to_counts(y_curr: np.ndarray, pred_delta_log: np.ndarray) -> np.ndarray:
    base = np.log1p(np.clip(y_curr, 0.0, None))
    return np.clip(np.expm1(np.clip(base + pred_delta_log, 0.0, 20.0)), 0.0, None)


class LogDeltaMLP(nn.Module):
    """Compact deterministic residual MLP for 120s log-delta forecasting."""

    def __init__(self, in_dim: int, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _train_mlp_stretch(
    X_train: np.ndarray,
    y_train_delta: np.ndarray,
    X_val: np.ndarray,
    y_val_delta: np.ndarray,
    y_val_curr: np.ndarray,
    y_val_true: np.ndarray,
) -> tuple[LogDeltaMLP, StandardScaler, dict[str, Any]]:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(X_train).astype(np.float32)
    Xva_s = scaler.transform(X_val).astype(np.float32)
    ytr = y_train_delta.astype(np.float32)

    model = LogDeltaMLP(Xtr_s.shape[1], hidden=64)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss(beta=0.25)

    n = len(Xtr_s)
    bs = 8192
    rng = np.random.default_rng(SEED)
    best_state = None
    best_val_mae = float("inf")
    best_epoch = 0
    patience = 4
    stale = 0

    Xva_t = torch.from_numpy(Xva_s)
    for epoch in range(1, 21):
        model.train()
        perm = rng.permutation(n)
        for s in range(0, n, bs):
            idx = perm[s : s + bs]
            xb = torch.from_numpy(Xtr_s[idx])
            yb = torch.from_numpy(ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_delta = []
            for s in range(0, len(Xva_t), 32768):
                val_delta.append(model(Xva_t[s : s + 32768]).numpy())
            val_delta_arr = np.concatenate(val_delta)
        val_pred = _delta_to_counts(y_val_curr, val_delta_arr)
        val_mae = float(np.mean(np.abs(y_val_true - val_pred)))
        if val_mae < best_val_mae - 1e-5:
            best_val_mae = val_mae
            best_epoch = epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, scaler, {"best_epoch": best_epoch, "best_val_overall_mae": best_val_mae}


def _predict_mlp(model: LogDeltaMLP, scaler: StandardScaler, X: np.ndarray, y_curr: np.ndarray) -> np.ndarray:
    Xs = scaler.transform(X).astype(np.float32)
    preds = []
    model.eval()
    with torch.no_grad():
        for s in range(0, len(Xs), 32768):
            preds.append(model(torch.from_numpy(Xs[s : s + 32768])).numpy())
    return _delta_to_counts(y_curr, np.concatenate(preds))


def _segment_masks(data: dict[str, Any], onset_quiet_p95: float) -> dict[str, np.ndarray]:
    yt = data["y_true"]
    yc = data["y_curr"]
    wmax = data["win_max_600"]
    flare_active = (wmax >= FLARE_ACTIVE_THRESHOLD_COUNTS) | (yt >= FLARE_ACTIVE_THRESHOLD_COUNTS)
    onset = ((yt / np.maximum(yc, 1.0)) >= 1.5) & (yt > onset_quiet_p95)
    return {
        "overall": np.ones(len(yt), dtype=bool),
        "quiet": ~flare_active,
        "flare_active": flare_active,
        "onset": onset,
    }


def _day_mae_diff_ci(
    data: dict[str, Any],
    mask: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    seed: int = SEED,
) -> dict[str, Any]:
    """Day-block bootstrap 95% CI for MAE(pred_a) - MAE(pred_b)."""
    err_a = np.abs(data["y_true"] - pred_a)
    err_b = np.abs(data["y_true"] - pred_b)
    day_records: list[dict[str, Any]] = []
    for d, s, e in data["day_slices"]:
        m = mask[s:e]
        cnt = int(m.sum())
        if cnt == 0:
            day_records.append({"date": d, "cnt": 0, "sum_a": 0.0, "sum_b": 0.0})
        else:
            day_records.append(
                {
                    "date": d,
                    "cnt": cnt,
                    "sum_a": float(err_a[s:e][m].sum()),
                    "sum_b": float(err_b[s:e][m].sum()),
                }
            )

    def _diff_stat(recs: list[dict[str, Any]]) -> float | None:
        tot = sum(r["cnt"] for r in recs)
        if tot == 0:
            return None
        mae_a = sum(r["sum_a"] for r in recs) / tot
        mae_b = sum(r["sum_b"] for r in recs) / tot
        return float(mae_a - mae_b)

    return day_block_bootstrap_ci(day_records, _diff_stat, n_boot=1000, seed=seed)


def _evaluate_predictions(
    data: dict[str, Any],
    preds_map: dict[str, np.ndarray],
    onset_quiet_p95: float,
    compare_names: list[str],
) -> dict[str, Any]:
    masks = _segment_masks(data, onset_quiet_p95)
    yt = data["y_true"]
    out: dict[str, Any] = {}
    for seg_name, mask in masks.items():
        seg_metrics = {
            model_name: regression_metrics(yt[mask], pred[mask])
            for model_name, pred in preds_map.items()
        }
        diffs: dict[str, Any] = {}
        for mname in compare_names:
            diffs[f"{mname}_minus_persistence"] = _day_mae_diff_ci(
                data, mask, preds_map[mname], preds_map["persistence"]
            )
            diffs[f"{mname}_minus_ridge_baseline"] = _day_mae_diff_ci(
                data, mask, preds_map[mname], preds_map["ridge_baseline"]
            )
        out[seg_name] = {
            "count": int(mask.sum()),
            "metrics": seg_metrics,
            "mae_diff_ci_vs_baselines": diffs,
        }
    return out


def _save_plots(
    parquet_eval: dict[str, Any],
    paired_eval: dict[str, Any],
    best_v2_name: str,
    parquet_test: dict[str, Any],
    parquet_preds: dict[str, np.ndarray],
    paired_data: dict[str, Any],
    paired_preds: dict[str, np.ndarray],
) -> None:
    EXPERIMENTS_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Comparison Bar Chart
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=140)
    models = ["persistence", "ridge_baseline", "ridge_log1p", "ridge_eng_logdelta", "hgb_eng_logdelta", "mlp_eng_logdelta"]
    labels = ["Persistence", "Ridge (curr)", "Ridge log1p", "Ridge+Eng", "HGB+Eng", "MLP+Eng"]
    segs = ["overall", "quiet", "flare_active", "onset"]
    seg_titles = ["Overall", "Quiet", "Flare-Active", "Onset"]

    for ax, ev, title in (
        (axes[0], parquet_eval, "Parquet Test (2025-09-30..10-03)"),
        (axes[1], paired_eval, "Paired FITS Test (2026-07-30, 08-01)"),
    ):
        x = np.arange(len(segs))
        width = 0.13
        for idx, (m, lbl) in enumerate(zip(models, labels)):
            vals = [ev[s]["metrics"][m]["mae"] or 0.0 for s in segs]
            ax.bar(x + (idx - 2.5) * width, vals, width, label=lbl)
        ax.set_xticks(x)
        ax.set_xticklabels(seg_titles)
        ax.set_ylabel("MAE (counts/s)")
        ax.set_title(title)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.legend(fontsize=8)
    fig.suptitle(f"Forecast v2 MAE by Segment (Best v2 on val: {best_v2_name})")
    fig.tight_layout()
    fig.savefig(PLOT_COMPARISON)
    plt.close(fig)

    # 2. Trace plots around max flare on both test sets
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=140)
    for ax, data, preds, title in (
        (axes[0], parquet_test, parquet_preds, "Parquet Test Peak (2025-09-30)"),
        (axes[1], paired_data, paired_preds, "Paired FITS Peak (2026-07-30)"),
    ):
        yt = data["y_true"]
        t = data["t_target"]
        pidx = int(np.argmax(yt))
        pt = t[pidx]
        m = (t >= pt - 600) & (t <= pt + 600)
        ts = pd.to_datetime(t[m], unit="s", utc=True)
        ax.plot(ts, yt[m], label="Actual y(t+120s)", color="#1f77b4", lw=1.7)
        ax.plot(ts, preds["persistence"][m], label="Persistence y(t)", color="#7f7f7f", ls="--", lw=1.1)
        ax.plot(ts, preds["ridge_baseline"][m], label="Current Ridge", color="#d62728", lw=1.2, alpha=0.8)
        ax.plot(ts, preds[best_v2_name][m], label=f"Best v2 ({best_v2_name})", color="#2ca02c", lw=1.5)
        ax.set_title(title)
        ax.set_ylabel("SoLEXS COUNTS (counts/s)")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(PLOT_TRACE)
    plt.close(fig)


def run() -> dict[str, Any]:
    MODELS_V2_DIR.mkdir(parents=True, exist_ok=True)
    EXPERIMENTS_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    parquet_df = load_solexs_parquet()
    split = chronological_day_split(parquet_df["DATE_STR"].unique().tolist(), n_val=4, n_test=4)
    train_dates, val_dates, test_dates = split["train"], split["val"], split["test"]

    # Training-only 95th percentile of quiet levels (< 120 counts/s) for ONSET definition
    train_counts = parquet_df.loc[parquet_df["DATE_STR"].isin(train_dates), "COUNTS"].dropna().to_numpy()
    onset_quiet_p95 = float(np.quantile(train_counts[train_counts < FLARE_ACTIVE_THRESHOLD_COUNTS], 0.95))

    print(f"Split -> train:{len(train_dates)}d, val:{len(val_dates)}d, test:{len(test_dates)}d; onset_quiet_p95={onset_quiet_p95:.2f}")
    ridge_baseline = joblib.load(RIDGE_MODEL_PATH)

    # Extract split datasets
    train_data = _build_split_arrays(parquet_df, train_dates, include_raw_windows=False)
    val_data = _build_split_arrays(parquet_df, val_dates, include_raw_windows=True)

    # Targets in log-delta space for 1b / 1c
    y_train_delta = np.log1p(np.clip(train_data["y_true"], 0.0, None)) - np.log1p(np.clip(train_data["y_curr"], 0.0, None))

    # Validation baseline predictions
    val_pers = val_data["y_curr"]
    val_ridge_base = _predict_raw_ridge(ridge_baseline, val_data["windows"])
    val_masks = _segment_masks(val_data, onset_quiet_p95)
    val_pers_overall_mae = float(np.mean(np.abs(val_data["y_true"] - val_pers)))
    val_pers_flare_mae = float(np.mean(np.abs(val_data["y_true"][val_masks["flare_active"]] - val_pers[val_masks["flare_active"]])))

    def _val_criterion(pred: np.ndarray) -> tuple[float, float, float]:
        ov = float(np.mean(np.abs(val_data["y_true"] - pred)))
        fl = float(np.mean(np.abs(val_data["y_true"][val_masks["flare_active"]] - pred[val_masks["flare_active"]])))
        score = 0.5 * (ov / val_pers_overall_mae) + 0.5 * (fl / val_pers_flare_mae)
        return score, ov, fl

    # ---- Model 1a: Ridge on log1p(counts) ----
    print("Training v2a (Ridge on log1p counts, streaming sufficient stats)...")
    log1p_models = _fit_ridge_log1p_streaming(parquet_df, train_dates)
    val_1a_trials = []
    best_1a_alpha = None
    best_1a_score = float("inf")
    for alpha, est in log1p_models.items():
        vp = _predict_ridge_log1p(est, val_data["windows"])
        sc, ov, fl = _val_criterion(vp)
        val_1a_trials.append({"alpha": alpha, "val_score": sc, "val_overall_mae": ov, "val_flare_mae": fl})
        if sc < best_1a_score:
            best_1a_score = sc
            best_1a_alpha = alpha
    model_1a = log1p_models[best_1a_alpha]
    joblib.dump(model_1a, MODELS_V2_DIR / "ridge_log1p.pkl")

    # ---- Model 1b-Ridge: Ridge on causal engineered features -> log-delta ----
    print("Training v2b (Ridge on causal engineered features -> log-delta)...")
    val_1b_ridge_trials = []
    best_1b_ridge = None
    best_1b_ridge_score = float("inf")
    best_1b_ridge_alpha = None
    for alpha in (1.0, 10.0, 100.0, 1000.0, 10000.0):
        pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=alpha))])
        pipe.fit(train_data["X_eng"].astype(np.float64), y_train_delta)
        vp_delta = pipe.predict(val_data["X_eng"].astype(np.float64))
        vp = _delta_to_counts(val_data["y_curr"], vp_delta)
        sc, ov, fl = _val_criterion(vp)
        val_1b_ridge_trials.append({"alpha": alpha, "val_score": sc, "val_overall_mae": ov, "val_flare_mae": fl})
        if sc < best_1b_ridge_score:
            best_1b_ridge_score = sc
            best_1b_ridge = pipe
            best_1b_ridge_alpha = alpha
    joblib.dump(best_1b_ridge, MODELS_V2_DIR / "ridge_eng_logdelta.pkl")

    # ---- Model 1b-HGB: HistGradientBoostingRegressor on causal features -> log-delta ----
    print("Training v2b (HistGradientBoostingRegressor on causal features -> log-delta)...")
    hgb_configs = [
        {"loss": "absolute_error", "max_iter": 150, "max_leaf_nodes": 31, "learning_rate": 0.05, "min_samples_leaf": 100, "l2_regularization": 1.0},
        {"loss": "absolute_error", "max_iter": 200, "max_leaf_nodes": 63, "learning_rate": 0.05, "min_samples_leaf": 100, "l2_regularization": 5.0},
        {"loss": "squared_error", "max_iter": 150, "max_leaf_nodes": 31, "learning_rate": 0.05, "min_samples_leaf": 100, "l2_regularization": 1.0},
        {"loss": "squared_error", "max_iter": 200, "max_leaf_nodes": 63, "learning_rate": 0.05, "min_samples_leaf": 100, "l2_regularization": 5.0},
    ]
    val_hgb_trials = []
    best_hgb = None
    best_hgb_cfg = None
    best_hgb_score = float("inf")
    for cfg in hgb_configs:
        est = HistGradientBoostingRegressor(**cfg, early_stopping=False, random_state=SEED)
        est.fit(train_data["X_eng"], y_train_delta)
        vp = _delta_to_counts(val_data["y_curr"], est.predict(val_data["X_eng"]))
        sc, ov, fl = _val_criterion(vp)
        val_hgb_trials.append({**cfg, "val_score": sc, "val_overall_mae": ov, "val_flare_mae": fl})
        if sc < best_hgb_score:
            best_hgb_score = sc
            best_hgb = est
            best_hgb_cfg = cfg
    joblib.dump(best_hgb, MODELS_V2_DIR / "hgb_eng_logdelta.pkl")

    # ---- Model 1c (Stretch): Torch MLP on causal features -> log-delta ----
    print("Training v2c stretch (PyTorch MLP on causal features -> log-delta)...")
    mlp_model, mlp_scaler, mlp_info = _train_mlp_stretch(
        train_data["X_eng"],
        y_train_delta,
        val_data["X_eng"],
        np.log1p(np.clip(val_data["y_true"], 0.0, None)) - np.log1p(np.clip(val_data["y_curr"], 0.0, None)),
        val_data["y_curr"],
        val_data["y_true"],
    )
    torch.save(
        {
            "state_dict": mlp_model.state_dict(),
            "in_dim": len(engineered_feature_names()),
            "scaler_mean": mlp_scaler.mean_.tolist(),
            "scaler_scale": mlp_scaler.scale_.tolist(),
            "feature_names": engineered_feature_names(),
            "seed": SEED,
        },
        MODELS_V2_DIR / "mlp_eng_logdelta.pt",
    )

    # Pick single best v2 model strictly on VALIDATION
    val_preds = {
        "persistence": val_pers,
        "ridge_baseline": val_ridge_base,
        "ridge_log1p": _predict_ridge_log1p(model_1a, val_data["windows"]),
        "ridge_eng_logdelta": _delta_to_counts(val_data["y_curr"], best_1b_ridge.predict(val_data["X_eng"].astype(np.float64))),
        "hgb_eng_logdelta": _delta_to_counts(val_data["y_curr"], best_hgb.predict(val_data["X_eng"])),
        "mlp_eng_logdelta": _predict_mlp(mlp_model, mlp_scaler, val_data["X_eng"], val_data["y_curr"]),
    }
    v2_names = ["ridge_log1p", "ridge_eng_logdelta", "hgb_eng_logdelta", "mlp_eng_logdelta"]
    val_scores = {m: _val_criterion(val_preds[m])[0] for m in v2_names}
    best_v2_name = min(v2_names, key=lambda m: val_scores[m])
    print(f"Validation winner among v2 models: {best_v2_name} (scores={val_scores})")

    val_eval = _evaluate_predictions(val_data, val_preds, onset_quiet_p95, v2_names)

    # Free train arrays before loading test sets
    del train_data, val_data, y_train_delta

    # ---- Touch TEST SET 1 (Parquet Test) ONCE ----
    print("Evaluating ONCE on Parquet Test (2025-09-30..2025-10-03)...")
    parquet_test = _build_split_arrays(parquet_df, test_dates, include_raw_windows=True)
    parquet_preds = {
        "persistence": parquet_test["y_curr"],
        "ridge_baseline": _predict_raw_ridge(ridge_baseline, parquet_test["windows"]),
        "ridge_log1p": _predict_ridge_log1p(model_1a, parquet_test["windows"]),
        "ridge_eng_logdelta": _delta_to_counts(parquet_test["y_curr"], best_1b_ridge.predict(parquet_test["X_eng"].astype(np.float64))),
        "hgb_eng_logdelta": _delta_to_counts(parquet_test["y_curr"], best_hgb.predict(parquet_test["X_eng"])),
        "mlp_eng_logdelta": _predict_mlp(mlp_model, mlp_scaler, parquet_test["X_eng"], parquet_test["y_curr"]),
    }
    parquet_eval = _evaluate_predictions(parquet_test, parquet_preds, onset_quiet_p95, v2_names)

    # ---- Touch TEST SET 2 (Paired FITS Days) ONCE ----
    print("Evaluating ONCE on Paired FITS Test (2026-07-30, 2026-08-01)...")
    paired_df = load_paired_fits_series()
    paired_dates = sorted(paired_df["DATE_STR"].unique().tolist())
    paired_data = _build_split_arrays(paired_df, paired_dates, include_raw_windows=True)
    paired_preds = {
        "persistence": paired_data["y_curr"],
        "ridge_baseline": _predict_raw_ridge(ridge_baseline, paired_data["windows"]),
        "ridge_log1p": _predict_ridge_log1p(model_1a, paired_data["windows"]),
        "ridge_eng_logdelta": _delta_to_counts(paired_data["y_curr"], best_1b_ridge.predict(paired_data["X_eng"].astype(np.float64))),
        "hgb_eng_logdelta": _delta_to_counts(paired_data["y_curr"], best_hgb.predict(paired_data["X_eng"])),
        "mlp_eng_logdelta": _predict_mlp(mlp_model, mlp_scaler, paired_data["X_eng"], paired_data["y_curr"]),
    }
    paired_eval = _evaluate_predictions(paired_data, paired_preds, onset_quiet_p95, v2_names)

    _save_plots(parquet_eval, paired_eval, best_v2_name, parquet_test, parquet_preds, paired_data, paired_preds)

    # ---- Gate A Check ----
    # Best v2 model has lower MAE than BOTH Persistence and current Ridge on flare-active windows
    # in BOTH test sets AND overall MAE no worse than current Ridge by more than 2%.
    def _gate_a_for(m: str) -> dict[str, Any]:
        p_fl_m = parquet_eval["flare_active"]["metrics"][m]["mae"]
        p_fl_pers = parquet_eval["flare_active"]["metrics"]["persistence"]["mae"]
        p_fl_r = parquet_eval["flare_active"]["metrics"]["ridge_baseline"]["mae"]
        p_ov_m = parquet_eval["overall"]["metrics"][m]["mae"]
        p_ov_r = parquet_eval["overall"]["metrics"]["ridge_baseline"]["mae"]

        f_fl_m = paired_eval["flare_active"]["metrics"][m]["mae"]
        f_fl_pers = paired_eval["flare_active"]["metrics"]["persistence"]["mae"]
        f_fl_r = paired_eval["flare_active"]["metrics"]["ridge_baseline"]["mae"]
        f_ov_m = paired_eval["overall"]["metrics"][m]["mae"]
        f_ov_r = paired_eval["overall"]["metrics"]["ridge_baseline"]["mae"]

        cond_p_fl = p_fl_m < min(p_fl_pers, p_fl_r)
        cond_f_fl = f_fl_m < min(f_fl_pers, f_fl_r)
        cond_p_ov = p_ov_m <= p_ov_r * 1.02
        cond_f_ov = f_ov_m <= f_ov_r * 1.02
        return {
            "passed": bool(cond_p_fl and cond_f_fl and cond_p_ov and cond_f_ov),
            "parquet_flare_active_beats_both": bool(cond_p_fl),
            "paired_flare_active_beats_both": bool(cond_f_fl),
            "parquet_overall_within_2pct_of_ridge": bool(cond_p_ov),
            "paired_overall_within_2pct_of_ridge": bool(cond_f_ov),
            "values": {
                "parquet_flare_mae": p_fl_m,
                "parquet_flare_pers": p_fl_pers,
                "parquet_flare_ridge": p_fl_r,
                "paired_flare_mae": f_fl_m,
                "paired_flare_pers": f_fl_pers,
                "paired_flare_ridge": f_fl_r,
                "parquet_overall_mae": p_ov_m,
                "parquet_overall_ridge": p_ov_r,
                "paired_overall_mae": f_ov_m,
                "paired_overall_ridge": f_ov_r,
            },
        }

    gate_a_best = _gate_a_for(best_v2_name)
    gate_a_all = {m: _gate_a_for(m) for m in v2_names}

    v2_artifact_map = {
        "ridge_log1p": "models/forecast_v2/ridge_log1p.pkl",
        "ridge_eng_logdelta": "models/forecast_v2/ridge_eng_logdelta.pkl",
        "hgb_eng_logdelta": "models/forecast_v2/hgb_eng_logdelta.pkl",
        "mlp_eng_logdelta": "models/forecast_v2/mlp_eng_logdelta.pt",
    }

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "window_size_seconds": WINDOW_SIZE,
        "horizon_seconds": HORIZON_SECONDS,
        "flare_active_definition": f"max(600s window) >= {FLARE_ACTIVE_THRESHOLD_COUNTS} or y(t+120) >= {FLARE_ACTIVE_THRESHOLD_COUNTS} counts/s",
        "onset_definition": f"y(t+120)/max(y(t),1) >= 1.5 AND y(t+120) > {onset_quiet_p95:.2f} (95th percentile of training quiet rows < 120 counts/s)",
        "onset_quiet_p95_train": onset_quiet_p95,
        "splits": {
            "parquet_chronological": split,
            "paired_fits_out_of_time": paired_dates,
        },
        "leakage_audit": {
            "parquet_test": audit_date_leakage(test_dates, model_train_dates=train_dates + val_dates),
            "paired_fits_test": audit_date_leakage(paired_dates, model_train_dates=train_dates + val_dates),
        },
        "feature_count_v2b_c": len(engineered_feature_names()),
        "feature_names_v2b_c": engineered_feature_names(),
        "hyperparameter_selection_val_only": {
            "ridge_log1p_trials": val_1a_trials,
            "best_ridge_log1p_alpha": best_1a_alpha,
            "ridge_eng_logdelta_trials": val_1b_ridge_trials,
            "best_ridge_eng_logdelta_alpha": best_1b_ridge_alpha,
            "hgb_eng_logdelta_trials": val_hgb_trials,
            "best_hgb_eng_logdelta_config": best_hgb_cfg,
            "mlp_eng_logdelta_info": mlp_info,
            "val_scores": val_scores,
            "best_v2_selected_on_val": best_v2_name,
            "best_v2_artifact": v2_artifact_map[best_v2_name],
        },
        "validation_evaluation": val_eval,
        "parquet_test_evaluation": parquet_eval,
        "paired_fits_test_evaluation": paired_eval,
        "gate_a": {
            "best_v2_model": best_v2_name,
            **gate_a_best,
            "all_v2_models": gate_a_all,
        },
        "bootstrap_note": "Day-block bootstrap (B=1000, seed=42). Parquet Test has 4 days; Paired FITS has only 2 days (only 3 distinct day-resampling pairs), so Paired FITS CIs are coarse.",
        "plots": {
            "comparison": str(PLOT_COMPARISON.relative_to(ROOT)).replace("\\", "/"),
            "flare_trace": str(PLOT_TRACE.relative_to(ROOT)).replace("\\", "/"),
        },
    }
    write_json(OUTPUT_JSON, payload)
    write_json(
        MODELS_V2_DIR / "v2_metadata.json",
        {
            "best_v2_model": best_v2_name,
            "best_v2_artifact": v2_artifact_map[best_v2_name],
            "gate_a_passed": gate_a_best["passed"],
            "feature_names": engineered_feature_names(),
            "generated_at_utc": payload["generated_at_utc"],
        },
    )
    print(f"Saved {OUTPUT_JSON}. Gate A ({best_v2_name}) passed = {gate_a_best['passed']}")
    return payload


if __name__ == "__main__":
    res = run()
    print(json.dumps(res["gate_a"], indent=2))
