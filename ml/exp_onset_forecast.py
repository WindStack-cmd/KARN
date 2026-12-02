"""Phase 2 Experiments: Probabilistic 120s Flare-ONSET Forecasting.

Event rule (derived from TRAINING days only, strictly causal):
  At second s along a contiguous 1s run:
    quiet_bg(s) = causal trailing 900s 20th-percentile of COUNTS (min_periods=600, clipped >= 1.0)
    thr(s)      = max(3.0 * quiet_bg(s), train_quiet_p95)
                  where train_quiet_p95 is the 95th percentile of training COUNTS < 120 counts/s.
    active(s)   = (COUNTS[s] >= thr(s))
    sustained(u)= all(active[u-29 .. u])  # 30 consecutive seconds above threshold ending at u
  Target at forecast time t (predicting window (t, t+120s]):
    y_bin(t)    = 1 if any 30s sustained run occurs entirely within (t, t+120s]
                    (equivalently any sustained(u) == True for u in [t+30 .. t+120])
                  else 0.
  Persistence-rule baseline ("flare now implies flare soon"):
    y_pers(t)   = 1 if sustained(t) else 0.
  Climatology baseline:
    p_clim(t)   = pi_train (training positive window rate).
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.exp_common import (
    EXPERIMENTS_RESULTS_DIR,
    FLARE_ACTIVE_THRESHOLD_COUNTS,
    HORIZON_SECONDS,
    ROOT,
    WINDOW_SIZE,
    audit_date_leakage,
    chronological_day_split,
    contingency_metrics,
    day_block_bootstrap_ci,
    engineered_feature_names,
    extract_causal_features_from_run,
    iter_contiguous_1s_runs,
    load_paired_fits_series,
    load_solexs_parquet,
    metrics_from_confusion,
    write_json,
)

MODELS_V2_DIR = ROOT / "models" / "forecast_v2"
OUTPUT_JSON = EXPERIMENTS_RESULTS_DIR / "onset_forecast.json"
OUTPUT_PLOT = EXPERIMENTS_RESULTS_DIR / "onset_forecast_skill.png"
SUSTAINED_SECONDS = 30
SEED = 42


def _bayes_prior_correct(probs_balanced: np.ndarray, pi_true: float) -> np.ndarray:
    """Map class_weight='balanced' (0.5 prior) probabilities to prior `pi_true`."""
    p = np.clip(np.asarray(probs_balanced, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    odds_bal = p / (1.0 - p)
    prior_ratio = pi_true / max(1.0 - pi_true, 1e-7)
    odds_cal = odds_bal * prior_ratio
    return np.clip(odds_cal / (1.0 + odds_cal), 0.0, 1.0)


def _extract_onset_split(
    df: pd.DataFrame,
    dates: list[str],
    train_quiet_p95: float,
) -> dict[str, Any]:
    sub = df[df["DATE_STR"].isin(dates)]
    x_parts: list[np.ndarray] = []
    yb_parts: list[np.ndarray] = []
    yp_parts: list[np.ndarray] = []
    yc_parts: list[np.ndarray] = []
    tn_parts: list[np.ndarray] = []
    day_slices: list[tuple[str, int, int]] = []
    dates_present: list[str] = []
    total_episodes = 0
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
            idx_now = feats["idx_now"]
            if len(idx_now) == 0:
                continue

            # Causal quiet baseline along the full contiguous run
            bg_full = (
                pd.Series(run_c)
                .rolling(900, min_periods=WINDOW_SIZE)
                .quantile(0.20)
                .clip(lower=1.0)
                .to_numpy(dtype=np.float64)
            )
            thr_full = np.maximum(3.0 * bg_full, train_quiet_p95)
            above = (run_c >= thr_full) & np.isfinite(bg_full)
            sust_end = (
                pd.Series(above.astype(np.int32))
                .rolling(SUSTAINED_SECONDS, min_periods=SUSTAINED_SECONDS)
                .min()
                .fillna(0)
                .to_numpy(dtype=np.int32)
                == 1
            )

            # Future window (t, t+120s] has sustained 30s run completely inside it iff
            # sust_end[u] is True for some u in [t + 30 .. t + 120] (width = 91)
            fut_width = HORIZON_SECONDS - SUSTAINED_SECONDS + 1
            fut_windows = sliding_window_view(sust_end[WINDOW_SIZE - 1 + SUSTAINED_SECONDS :], fut_width)
            y_bin = fut_windows.max(axis=1).astype(bool)
            y_pers = sust_end[idx_now].astype(bool)

            assert len(y_bin) == len(idx_now) == len(y_pers)
            # Count distinct episodes over valid forecast span
            valid_span = sust_end[WINDOW_SIZE - 1 :]
            if len(valid_span) > 0:
                total_episodes += int(valid_span[0]) + int((valid_span[1:] & ~valid_span[:-1]).sum())

            x_parts.append(feats["X"])
            yb_parts.append(y_bin)
            yp_parts.append(y_pers)
            yc_parts.append(feats["y_current"])
            tn_parts.append(run_t[idx_now])
            cursor += len(idx_now)

        if cursor > day_start:
            day_slices.append((date_str, day_start, cursor))
            dates_present.append(date_str)

    return {
        "X": np.concatenate(x_parts, axis=0),
        "y_bin": np.concatenate(yb_parts),
        "y_pers": np.concatenate(yp_parts),
        "y_curr": np.concatenate(yc_parts),
        "t_now": np.concatenate(tn_parts),
        "day_slices": day_slices,
        "dates_present": dates_present,
        "episodes": int(total_episodes),
    }


def _find_best_tss_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    """Select probability threshold strictly on validation by maximizing TSS."""
    yt = np.asarray(y_true, dtype=bool)
    yp = np.asarray(y_prob, dtype=np.float64)
    # Candidate thresholds across sorted quantiles + fine grid around positive probability mass
    q_grid = np.quantile(yp, np.linspace(0.50, 0.999, 250))
    u_grid = np.linspace(0.005, 0.95, 190)
    cands = np.unique(np.clip(np.concatenate([q_grid, u_grid]), 1e-4, 1.0 - 1e-4))
    best_thr = 0.5
    best_tss = -2.0
    pos = int(yt.sum())
    neg = int((~yt).sum())
    if pos == 0 or neg == 0:
        return 0.5, 0.0
    for thr in cands:
        pred = yp >= thr
        tp = int(np.logical_and(yt, pred).sum())
        fp = int(np.logical_and(~yt, pred).sum())
        tss = (tp / pos) - (fp / neg)
        if tss > best_tss:
            best_tss = float(tss)
            best_thr = float(thr)
    return best_thr, best_tss


def _bootstrap_metric_and_diff(
    data: dict[str, Any],
    mask: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None,
    y_pers: np.ndarray,
    pi_train: float,
) -> dict[str, Any]:
    yt = data["y_bin"]
    recs = []
    for d, s, e in data["day_slices"]:
        m = mask[s:e]
        yt_d = yt[s:e][m]
        yp_d = y_pred[s:e][m]
        yr_d = y_pers[s:e][m]
        tp = int(np.logical_and(yt_d, yp_d).sum())
        fp = int(np.logical_and(~yt_d, yp_d).sum())
        fn = int(np.logical_and(yt_d, ~yp_d).sum())
        tn = int(np.logical_and(~yt_d, ~yp_d).sum())
        ptp = int(np.logical_and(yt_d, yr_d).sum())
        pfp = int(np.logical_and(~yt_d, yr_d).sum())
        pfn = int(np.logical_and(yt_d, ~yr_d).sum())
        ptn = int(np.logical_and(~yt_d, ~yr_d).sum())
        bsum = float(np.sum((y_prob[s:e][m] - yt_d.astype(np.float64)) ** 2)) if y_prob is not None else None
        recs.append(
            {
                "date": d,
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "ptp": ptp, "pfp": pfp, "pfn": pfn, "ptn": ptn,
                "bsum": bsum,
            }
        )

    def _agg_model(sample: list[dict[str, Any]], key: str) -> float | None:
        tp = sum(r["tp"] for r in sample)
        fp = sum(r["fp"] for r in sample)
        fn = sum(r["fn"] for r in sample)
        tn = sum(r["tn"] for r in sample)
        bs = sum(r["bsum"] for r in sample) if sample[0]["bsum"] is not None else None
        return metrics_from_confusion(tp, fp, fn, tn, brier_sum=bs, base_rate=pi_train)[key]

    def _agg_diff_tss(sample: list[dict[str, Any]]) -> float | None:
        tp = sum(r["tp"] for r in sample); fp = sum(r["fp"] for r in sample)
        fn = sum(r["fn"] for r in sample); tn = sum(r["tn"] for r in sample)
        ptp = sum(r["ptp"] for r in sample); pfp = sum(r["pfp"] for r in sample)
        pfn = sum(r["pfn"] for r in sample); ptn = sum(r["ptn"] for r in sample)
        m_tss = metrics_from_confusion(tp, fp, fn, tn)["tss"]
        p_tss = metrics_from_confusion(ptp, pfp, pfn, ptn)["tss"]
        if m_tss is None or p_tss is None:
            return None
        return float(m_tss - p_tss)

    out = {
        "tss_ci": day_block_bootstrap_ci(recs, lambda s: _agg_model(s, "tss"), n_boot=1000, seed=SEED),
        "hss_ci": day_block_bootstrap_ci(recs, lambda s: _agg_model(s, "hss"), n_boot=1000, seed=SEED),
        "pod_ci": day_block_bootstrap_ci(recs, lambda s: _agg_model(s, "pod"), n_boot=1000, seed=SEED),
        "pofd_ci": day_block_bootstrap_ci(recs, lambda s: _agg_model(s, "pofd"), n_boot=1000, seed=SEED),
        "tss_diff_vs_persistence_ci": day_block_bootstrap_ci(recs, _agg_diff_tss, n_boot=1000, seed=SEED),
    }
    if y_prob is not None:
        out["bss_ci"] = day_block_bootstrap_ci(recs, lambda s: _agg_model(s, "bss"), n_boot=1000, seed=SEED)
    return out


def _evaluate_split(
    data: dict[str, Any],
    models_preds: dict[str, tuple[np.ndarray, np.ndarray | None]],
    pi_train: float,
) -> dict[str, Any]:
    all_mask = np.ones(len(data["y_bin"]), dtype=bool)
    quiet_mask = ~data["y_pers"]  # pre-flare quiet windows where persistence == 0
    results: dict[str, Any] = {
        "episodes": data["episodes"],
        "total_windows": int(len(data["y_bin"])),
        "positive_windows": int(data["y_bin"].sum()),
        "persistence_positive_windows": int(data["y_pers"].sum()),
        "pure_onset_windows_from_quiet": int(data["y_bin"][quiet_mask].sum()),
        "slices": {},
    }
    for slice_name, mask in (("all_windows", all_mask), ("quiet_now_only", quiet_mask)):
        slice_res: dict[str, Any] = {}
        yt = data["y_bin"][mask]
        for name, (pred_bin, probs) in models_preds.items():
            pb = pred_bin[mask]
            pr = probs[mask] if probs is not None else None
            cm = contingency_metrics(yt, pb, y_prob=pr, base_rate=pi_train)
            cis = _bootstrap_metric_and_diff(
                data, mask, pred_bin, probs, data["y_pers"], pi_train
            )
            slice_res[name] = {"metrics": cm, "bootstrap_cis": cis}
        results["slices"][slice_name] = slice_res
    return results


def _save_plot(parquet_eval: dict[str, Any], paired_eval: dict[str, Any]) -> None:
    EXPERIMENTS_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=140)

    # Panel 1 & 2: TSS & HSS on Parquet Test and Paired FITS Test
    models = ["persistence_rule", "logreg_balanced", "hgb_classifier"]
    labels = ["Persistence Rule", "LogReg (bal)", "HGB Classifier"]
    for ax, ev, title in (
        (axes[0], parquet_eval["slices"]["all_windows"], "Parquet Test (4d)"),
        (axes[1], paired_eval["slices"]["all_windows"], "Paired FITS (2d)"),
    ):
        x = np.arange(len(models))
        tss = [ev[m]["metrics"]["tss"] or 0.0 for m in models]
        hss = [ev[m]["metrics"]["hss"] or 0.0 for m in models]
        tss_lo = [(ev[m]["metrics"]["tss"] or 0.0) - (ev[m]["bootstrap_cis"]["tss_ci"]["ci_low"] or ev[m]["metrics"]["tss"] or 0.0) for m in models]
        tss_hi = [(ev[m]["bootstrap_cis"]["tss_ci"]["ci_high"] or ev[m]["metrics"]["tss"] or 0.0) - (ev[m]["metrics"]["tss"] or 0.0) for m in models]
        ax.bar(x - 0.18, tss, 0.34, yerr=[tss_lo, tss_hi], capsize=4, label="TSS (95% CI)", color="#4c8bf5")
        ax.bar(x + 0.18, hss, 0.34, label="HSS", color="#ff9f43")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=12)
        ax.set_ylim(-0.1, 1.05)
        ax.axhline(0.0, color="#666", lw=0.8)
        ax.set_title(title)
        ax.grid(axis="y", ls=":", alpha=0.5)
        ax.legend(fontsize=8)

    # Panel 3: Reliability curve on Parquet Test
    ax3 = axes[2]
    for m, lbl, col in (
        ("logreg_balanced", "LogReg (prior-cal)", "#2ca02c"),
        ("hgb_classifier", "HGB", "#d62728"),
    ):
        bins = parquet_eval["slices"]["all_windows"][m]["metrics"]["reliability_bins"]
        xs = [b["mean_pred_prob"] for b in bins if b["mean_pred_prob"] is not None]
        ys = [b["observed_freq"] for b in bins if b["observed_freq"] is not None]
        if xs:
            ax3.plot(xs, ys, marker="o", label=lbl, color=col)
    ax3.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6, label="Perfect")
    ax3.set_title("Reliability Curve (Parquet Test)")
    ax3.set_xlabel("Predicted Probability")
    ax3.set_ylabel("Observed Frequency")
    ax3.grid(True, ls=":", alpha=0.5)
    ax3.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT_PLOT)
    plt.close(fig)


def run() -> dict[str, Any]:
    MODELS_V2_DIR.mkdir(parents=True, exist_ok=True)
    EXPERIMENTS_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    parquet_df = load_solexs_parquet()
    split = chronological_day_split(parquet_df["DATE_STR"].unique().tolist(), n_val=4, n_test=4)
    train_dates, val_dates, test_dates = split["train"], split["val"], split["test"]

    train_counts = parquet_df.loc[parquet_df["DATE_STR"].isin(train_dates), "COUNTS"].dropna().to_numpy()
    train_quiet_p95 = float(np.quantile(train_counts[train_counts < FLARE_ACTIVE_THRESHOLD_COUNTS], 0.95))

    train_d = _extract_onset_split(parquet_df, train_dates, train_quiet_p95)
    val_d = _extract_onset_split(parquet_df, val_dates, train_quiet_p95)
    pi_train = float(train_d["y_bin"].mean())
    print(f"Phase 2 train episodes={train_d['episodes']} pos={train_d['y_bin'].sum()}/{len(train_d['y_bin'])} ({pi_train*100:.3f}%), val episodes={val_d['episodes']} pos={val_d['y_bin'].sum()}")

    # 1. Tune LogisticRegression (class_weight="balanced") C & threshold strictly on Validation
    lr_trials = []
    best_lr = None
    best_lr_thr = 0.5
    best_lr_val_tss = -2.0
    best_lr_c = 1.0
    for c_val in (0.01, 0.1, 1.0, 10.0):
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", C=c_val, max_iter=1000, random_state=SEED)),
        ])
        pipe.fit(train_d["X"].astype(np.float64), train_d["y_bin"].astype(np.int32))
        val_p_bal = pipe.predict_proba(val_d["X"].astype(np.float64))[:, 1]
        val_p_cal = _bayes_prior_correct(val_p_bal, pi_train)
        thr, val_tss = _find_best_tss_threshold(val_d["y_bin"], val_p_cal)
        val_brier = float(np.mean((val_p_cal - val_d["y_bin"].astype(np.float64)) ** 2))
        lr_trials.append({"C": c_val, "val_thr_cal": thr, "val_tss": val_tss, "val_brier": val_brier})
        if val_tss > best_lr_val_tss:
            best_lr_val_tss = val_tss
            best_lr = pipe
            best_lr_thr = thr
            best_lr_c = c_val
    joblib.dump(best_lr, MODELS_V2_DIR / "onset_logreg_balanced.pkl")

    # 2. Tune HistGradientBoostingClassifier strictly on Validation (compare unweighted vs balanced+prior-shift)
    pos_cnt = max(int(train_d["y_bin"].sum()), 1)
    neg_cnt = max(int((~train_d["y_bin"]).sum()), 1)
    w_pos = len(train_d["y_bin"]) / (2.0 * pos_cnt)
    w_neg = len(train_d["y_bin"]) / (2.0 * neg_cnt)
    sample_weights_bal = np.where(train_d["y_bin"], w_pos, w_neg)

    hgb_configs = [
        {"weighted": False, "max_iter": 150, "max_leaf_nodes": 31, "learning_rate": 0.05, "min_samples_leaf": 100, "l2_regularization": 5.0},
        {"weighted": False, "max_iter": 200, "max_leaf_nodes": 63, "learning_rate": 0.05, "min_samples_leaf": 50, "l2_regularization": 5.0},
        {"weighted": True, "max_iter": 150, "max_leaf_nodes": 31, "learning_rate": 0.05, "min_samples_leaf": 100, "l2_regularization": 5.0},
        {"weighted": True, "max_iter": 200, "max_leaf_nodes": 63, "learning_rate": 0.05, "min_samples_leaf": 50, "l2_regularization": 10.0},
    ]
    hgb_trials = []
    best_hgb = None
    best_hgb_thr = 0.5
    best_hgb_val_tss = -2.0
    best_hgb_cfg = None
    for cfg in hgb_configs:
        use_w = cfg["weighted"]
        params = {k: v for k, v in cfg.items() if k != "weighted"}
        clf = HistGradientBoostingClassifier(**params, early_stopping=False, random_state=SEED)
        if use_w:
            clf.fit(train_d["X"], train_d["y_bin"].astype(np.int32), sample_weight=sample_weights_bal)
            val_p_raw = clf.predict_proba(val_d["X"])[:, 1]
            val_p_cal = _bayes_prior_correct(val_p_raw, pi_train)
        else:
            clf.fit(train_d["X"], train_d["y_bin"].astype(np.int32))
            val_p_cal = clf.predict_proba(val_d["X"])[:, 1]
        thr, val_tss = _find_best_tss_threshold(val_d["y_bin"], val_p_cal)
        val_brier = float(np.mean((val_p_cal - val_d["y_bin"].astype(np.float64)) ** 2))
        hgb_trials.append({**cfg, "val_thr_cal": thr, "val_tss": val_tss, "val_brier": val_brier})
        if val_tss > best_hgb_val_tss:
            best_hgb_val_tss = val_tss
            best_hgb = clf
            best_hgb_thr = thr
            best_hgb_cfg = cfg
    joblib.dump(best_hgb, MODELS_V2_DIR / "onset_hgb_classifier.pkl")

    def _predict_models(d: dict[str, Any]) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:
        lr_p_cal = _bayes_prior_correct(best_lr.predict_proba(d["X"].astype(np.float64))[:, 1], pi_train)
        lr_bin = lr_p_cal >= best_lr_thr

        hgb_raw = best_hgb.predict_proba(d["X"])[:, 1]
        hgb_p_cal = _bayes_prior_correct(hgb_raw, pi_train) if best_hgb_cfg["weighted"] else hgb_raw
        hgb_bin = hgb_p_cal >= best_hgb_thr

        clim_prob = np.full(len(d["y_bin"]), pi_train, dtype=np.float64)
        clim_bin = np.zeros(len(d["y_bin"]), dtype=bool)
        pers_bin = d["y_pers"]
        return {
            "persistence_rule": (pers_bin, None),
            "climatology": (clim_bin, clim_prob),
            "logreg_balanced": (lr_bin, lr_p_cal),
            "hgb_classifier": (hgb_bin, hgb_p_cal),
        }

    val_eval = _evaluate_split(val_d, _predict_models(val_d), pi_train)
    del train_d, val_d

    print("Evaluating Phase 2 ONCE on Parquet Test and Paired FITS Test...")
    parquet_test = _extract_onset_split(parquet_df, test_dates, train_quiet_p95)
    parquet_eval = _evaluate_split(parquet_test, _predict_models(parquet_test), pi_train)

    paired_df = load_paired_fits_series()
    paired_dates = sorted(paired_df["DATE_STR"].unique().tolist())
    paired_test = _extract_onset_split(paired_df, paired_dates, train_quiet_p95)
    paired_eval = _evaluate_split(paired_test, _predict_models(paired_test), pi_train)

    _save_plot(parquet_eval, paired_eval)

    # Gate B: TSS CI lower bound above the Persistence-rule baseline on parquet test set
    all_slice = parquet_eval["slices"]["all_windows"]
    pers_tss_point = all_slice["persistence_rule"]["metrics"]["tss"]
    gate_b_details: dict[str, Any] = {}
    for m in ("logreg_balanced", "hgb_classifier"):
        m_ci = all_slice[m]["bootstrap_cis"]["tss_ci"]
        diff_ci = all_slice[m]["bootstrap_cis"]["tss_diff_vs_persistence_ci"]
        passed_standalone = bool(m_ci["ci_low"] is not None and pers_tss_point is not None and m_ci["ci_low"] > pers_tss_point)
        passed_paired_diff = bool(diff_ci["ci_low"] is not None and diff_ci["ci_low"] > 0.0)
        gate_b_details[m] = {
            "tss_point": m_ci["point"],
            "tss_ci_low": m_ci["ci_low"],
            "tss_ci_high": m_ci["ci_high"],
            "persistence_tss_point": pers_tss_point,
            "tss_diff_vs_pers_ci": diff_ci,
            "passed_standalone_ci_gt_pers": passed_standalone,
            "passed_paired_diff_ci_gt_0": passed_paired_diff,
            "passed": bool(passed_paired_diff),
        }
    gate_b_passed = any(v["passed"] for v in gate_b_details.values())

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "event_rule": {
            "description": (
                f"Sustained {SUSTAINED_SECONDS}s exceedance of max(3.0 * trailing_900s_q20_baseline, train_quiet_p95) "
                f"occurring inside (t, t+{HORIZON_SECONDS}s], where train_quiet_p95={train_quiet_p95:.2f} counts/s is the "
                "95th percentile of training quiet samples (<120 counts/s)."
            ),
            "train_quiet_p95_counts": train_quiet_p95,
            "sustained_seconds": SUSTAINED_SECONDS,
            "horizon_seconds": HORIZON_SECONDS,
            "training_base_rate": pi_train,
        },
        "splits": {"parquet_chronological": split, "paired_fits_out_of_time": paired_dates},
        "leakage_audit": {
            "parquet_test": audit_date_leakage(test_dates, model_train_dates=train_dates + val_dates),
            "paired_fits_test": audit_date_leakage(paired_dates, model_train_dates=train_dates + val_dates),
        },
        "feature_count": len(engineered_feature_names()),
        "tuning_val_only": {
            "logreg_trials": lr_trials,
            "best_logreg_C": best_lr_c,
            "best_logreg_threshold_prior_cal": best_lr_thr,
            "hgb_trials": hgb_trials,
            "best_hgb_config": best_hgb_cfg,
            "best_hgb_threshold_prior_cal": best_hgb_thr,
            "calibration_note": "class_weight/sample_weight outputs are Bayes-prior adjusted back to training base rate (zero extra val fit parameters) before computing threshold and Brier/BSS.",
        },
        "validation_evaluation": val_eval,
        "parquet_test_evaluation": parquet_eval,
        "paired_fits_test_evaluation": paired_eval,
        "gate_b": {
            "passed": gate_b_passed,
            "criterion": "Matched day-block bootstrap 95% CI lower bound of (TSS_model - TSS_persistence) > 0 on Parquet Test all_windows (B=1000, seed=42)",
            "models": gate_b_details,
        },
        "limitations": [
            f"Positive event count is small across all splits (val episodes={val_eval['episodes']}, parquet_test episodes={parquet_eval['episodes']}, paired_fits episodes={paired_eval['episodes']}).",
            "On quiet_now_only (pre-event onset windows where persistence rule predicts 0), positive rate is <1%; single-channel SoLEXS soft X-rays alone rarely show strong minutes-ahead precursors prior to rise.",
            "Paired FITS test has only 2 days, so day-block bootstrap has only 3 distinct draws and wide/coarse uncertainty.",
        ],
        "plot_path": str(OUTPUT_PLOT.relative_to(ROOT)).replace("\\", "/"),
    }
    write_json(OUTPUT_JSON, payload)
    print(f"Saved {OUTPUT_JSON}. Gate B passed = {gate_b_passed}")
    return payload


if __name__ == "__main__":
    res = run()
    print(json.dumps(res["gate_b"], indent=2))
