"""Phase 4 Experiments (PRELIMINARY): Empirical SoLEXS-to-GOES Flux & Class Calibration.

Strictly PRELIMINARY research calibration matching official NOAA/NCEI GOES flares
with observed SoLEXS peak COUNTS (counts/s) inside each flare window across:
  - 25-day SoLEXS Parquet (2025-09-01..2025-10-03)
  - 2 paired FITS days (2026-07-30, 2026-08-01)

Fits y = log10(GOES XRSB peak flux [W/m^2]) vs x = log10(SoLEXS peak COUNTS [counts/s]):
  - Simple OLS linear regression (primary, with analytical t-CI and day-block bootstrap CI)
  - HuberRegressor robust regression (comparison)
Evaluates chronologically (earlier days fit -> later days holdout test) AND via
Leave-One-Event-Out Cross-Validation (LOOCV).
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
from scipy import stats
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import accuracy_score, confusion_matrix, mean_absolute_error, r2_score, root_mean_squared_error

from ml.exp_common import (
    EXPERIMENTS_RESULTS_DIR,
    NOAA_2026_PATH,
    ROOT,
    day_block_bootstrap_ci,
    load_paired_fits_series,
    load_solexs_parquet,
    write_json,
)

NOAA_2025_PATH = ROOT / "data" / "official" / "noaa_ncei_goes_flare_report_2025.csv"
OUTPUT_JSON = EXPERIMENTS_RESULTS_DIR / "solexs_goes_calibration.json"
OUTPUT_MD = EXPERIMENTS_RESULTS_DIR / "solexs_goes_calibration.md"
OUTPUT_PLOT = EXPERIMENTS_RESULTS_DIR / "solexs_goes_calibration.png"

SEED = 42
CLASS_ORDER = ["B_or_below", "C", "M", "X"]


def flux_to_goes_class(flux_wm2: float) -> str:
    if flux_wm2 >= 1e-4:
        return "X"
    if flux_wm2 >= 1e-5:
        return "M"
    if flux_wm2 >= 1e-6:
        return "C"
    return "B_or_below"


def _load_official(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["start_dt"] = pd.to_datetime(df["start_time"], utc=True, errors="coerce")
    df["peak_dt"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    df["end_dt"] = pd.to_datetime(df["end_time"], utc=True, errors="coerce").fillna(df["peak_dt"])
    df["xrsb_irrad"] = pd.to_numeric(df["xrsb_irrad"], errors="coerce")
    df["flare_class_str"] = df["flare_class"].astype(str).str.strip().str.upper()
    df["class_letter"] = df["flare_class_str"].str.extract(r"([ABCMX])", expand=False)
    df = df.dropna(subset=["start_dt", "peak_dt", "end_dt", "xrsb_irrad"])
    df = df[df["xrsb_irrad"] > 0].copy()
    return df.sort_values("peak_dt").reset_index(drop=True)


def _match_dataset(
    obs_df: pd.DataFrame,
    official_df: pd.DataFrame,
    dataset_name: str,
) -> tuple[pd.DataFrame, int]:
    """Match each official event having valid peak coverage with SoLEXS peak COUNTS."""
    epoch = pd.Timestamp("1970-01-01T00:00:00Z")
    valid = obs_df[obs_df["COUNTS"].notna() & np.isfinite(obs_df["COUNTS"])].sort_values("TIME_SEC")
    t_arr = valid["TIME_SEC"].to_numpy(dtype=np.int64)
    c_arr = valid["COUNTS"].to_numpy(dtype=np.float64)
    min_t, max_t = int(t_arr[0]), int(t_arr[-1])

    rows: list[dict[str, Any]] = []
    skipped = 0
    for _, ev in official_df.iterrows():
        s_sec = int(round((ev["start_dt"] - epoch).total_seconds()))
        p_sec = int(round((ev["peak_dt"] - epoch).total_seconds()))
        e_sec = int(round((ev["end_dt"] - epoch).total_seconds()))
        if e_sec < min_t or s_sec > max_t:
            continue

        lo = int(np.searchsorted(t_arr, s_sec, side="left"))
        hi = int(np.searchsorted(t_arr, e_sec, side="right"))
        if hi - lo < 30:
            skipped += 1
            continue

        # Require valid telemetry near peak (+/-180s) so dropout edges aren't treated as flare peaks
        p_lo = int(np.searchsorted(t_arr, p_sec - 180, side="left"))
        p_hi = int(np.searchsorted(t_arr, p_sec + 180, side="right"))
        if p_hi - p_lo < 1:
            skipped += 1
            continue

        seg_c = c_arr[lo:hi]
        peak_counts = float(np.max(seg_c))
        if not np.isfinite(peak_counts) or peak_counts <= 0.0:
            skipped += 1
            continue

        true_cls = flux_to_goes_class(float(ev["xrsb_irrad"]))
        rows.append(
            {
                "dataset": dataset_name,
                "date_str": ev["peak_dt"].strftime("%Y-%m-%d"),
                "flare_id": str(ev["flare_id"]),
                "flare_class": str(ev["flare_class_str"]),
                "true_class_group": true_cls,
                "xrsb_irrad": float(ev["xrsb_irrad"]),
                "log10_goes": float(np.log10(ev["xrsb_irrad"])),
                "solexs_peak_counts": peak_counts,
                "log10_solexs": float(np.log10(peak_counts)),
                "observed_seconds_in_window": int(hi - lo),
                "peak_utc": ev["peak_dt"].isoformat(),
                "peak_sec": p_sec,
            }
        )
    return pd.DataFrame(rows), skipped


def _ols_fit_with_ci(x: np.ndarray, y: np.ndarray, dates: list[str] | None = None) -> dict[str, Any]:
    res = stats.linregress(x, y)
    n = len(x)
    dof = max(n - 2, 1)
    t_crit = float(stats.t.ppf(0.975, df=dof))
    slope_se = float(res.stderr)
    intercept_se = float(res.intercept_stderr)
    out: dict[str, Any] = {
        "n": int(n),
        "slope": float(res.slope),
        "intercept": float(res.intercept),
        "r_value": float(res.rvalue),
        "r2_fit": float(res.rvalue ** 2),
        "p_value": float(res.pvalue),
        "slope_t_ci95": [float(res.slope - t_crit * slope_se), float(res.slope + t_crit * slope_se)],
        "intercept_t_ci95": [float(res.intercept - t_crit * intercept_se), float(res.intercept + t_crit * intercept_se)],
    }
    if dates is not None and len(set(dates)) >= 2:
        df_tmp = pd.DataFrame({"date": dates, "x": x, "y": y})
        day_recs = [
            {"date": d, "x": g["x"].to_numpy(), "y": g["y"].to_numpy()}
            for d, g in df_tmp.groupby("date", sort=True)
        ]

        def _boot_slope(sample: list[dict[str, Any]]) -> float | None:
            xs = np.concatenate([r["x"] for r in sample])
            ys = np.concatenate([r["y"] for r in sample])
            if np.var(xs) < 1e-12:
                return None
            return float(stats.linregress(xs, ys).slope)

        def _boot_int(sample: list[dict[str, Any]]) -> float | None:
            xs = np.concatenate([r["x"] for r in sample])
            ys = np.concatenate([r["y"] for r in sample])
            if np.var(xs) < 1e-12:
                return None
            return float(stats.linregress(xs, ys).intercept)

        out["slope_day_bootstrap_ci95"] = day_block_bootstrap_ci(day_recs, _boot_slope, n_boot=1000, seed=SEED)
        out["intercept_day_bootstrap_ci95"] = day_block_bootstrap_ci(day_recs, _boot_int, n_boot=1000, seed=SEED)
    return out


def _eval_predictions(y_true_log: np.ndarray, y_pred_log: np.ndarray, true_classes: list[str]) -> dict[str, Any]:
    pred_flux = np.power(10.0, y_pred_log)
    pred_classes = [flux_to_goes_class(float(f)) for f in pred_flux]
    labels = sorted(set(true_classes) | set(pred_classes), key=lambda k: CLASS_ORDER.index(k))
    cm = confusion_matrix(true_classes, pred_classes, labels=labels)
    mae_log = float(mean_absolute_error(y_true_log, y_pred_log))
    rmse_log = float(root_mean_squared_error(y_true_log, y_pred_log))
    r2_log = float(r2_score(y_true_log, y_pred_log)) if np.var(y_true_log) > 0 else None
    return {
        "n": int(len(y_true_log)),
        "mae_log10_flux": mae_log,
        "median_abs_err_log10_flux": float(np.median(np.abs(y_true_log - y_pred_log))),
        "typical_flux_factor_10_pow_mae": float(10.0 ** mae_log),
        "rmse_log10_flux": rmse_log,
        "r2_log10_flux": r2_log,
        "class_accuracy": float(accuracy_score(true_classes, pred_classes)),
        "confusion_labels": labels,
        "confusion_matrix": cm.tolist(),
    }


def _save_plot(matched: pd.DataFrame, fit_mask: np.ndarray, ols_all: dict[str, Any], huber_all: HuberRegressor) -> None:
    EXPERIMENTS_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 6), dpi=140)

    train_m = matched[fit_mask]
    test_m = matched[~fit_mask]
    ax.scatter(train_m["solexs_peak_counts"], train_m["xrsb_irrad"], alpha=0.75, s=36, color="#1f77b4", label=f"Earlier Fit Set (n={len(train_m)})")
    ax.scatter(test_m["solexs_peak_counts"], test_m["xrsb_irrad"], alpha=0.85, s=46, marker="^", color="#d62728", label=f"Later Chronological Test (n={len(test_m)})")

    xs = np.logspace(np.log10(matched["solexs_peak_counts"].min()), np.log10(matched["solexs_peak_counts"].max()), 200)
    lx = np.log10(xs)
    ys_ols = np.power(10.0, ols_all["slope"] * lx + ols_all["intercept"])
    ys_hub = np.power(10.0, huber_all.predict(lx.reshape(-1, 1)))
    ax.plot(xs, ys_ols, color="#111111", lw=2.0, label=f"OLS (all, slope={ols_all['slope']:.2f}, R2={ols_all['r2_fit']:.2f})")
    ax.plot(xs, ys_hub, color="#2ca02c", lw=1.7, ls="--", label=f"Huber (all, slope={float(huber_all.coef_[0]):.2f})")

    for thr, lbl, col in ((1e-6, "C-class (1e-6)", "#ffd06b"), (1e-5, "M-class (1e-5)", "#ff8b6b"), (1e-4, "X-class (1e-4 — NOT OBSERVED)", "#ff4d6d")):
        ax.axhline(thr, color=col, ls=":", lw=1.2)
        ax.text(matched["solexs_peak_counts"].min() * 1.05, thr * 1.08, lbl, fontsize=8, color="#333333")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("SoLEXS Peak Count Rate in Flare Window (counts/s)")
    ax.set_ylabel("GOES XRSB Peak Flux (W/m^2)")
    ax.set_title("PRELIMINARY SoLEXS-to-GOES Calibration (B/C/M only; 0 X events — Do Not Extrapolate)")
    ax.grid(True, which="both", ls=":", alpha=0.45)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUTPUT_PLOT)
    plt.close(fig)


def run() -> dict[str, Any]:
    EXPERIMENTS_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    parquet_df = load_solexs_parquet()
    noaa_2025 = _load_official(NOAA_2025_PATH)
    m25, skip25 = _match_dataset(parquet_df, noaa_2025, "solexs_parquet_2025")

    paired_df = load_paired_fits_series()
    noaa_2026 = _load_official(NOAA_2026_PATH)
    m26, skip26 = _match_dataset(paired_df, noaa_2026, "paired_fits_2026")

    matched = pd.concat([m25, m26], ignore_index=True).sort_values("peak_sec").reset_index(drop=True)
    x = matched["log10_solexs"].to_numpy(dtype=np.float64)
    y = matched["log10_goes"].to_numpy(dtype=np.float64)
    cls_list = matched["true_class_group"].tolist()

    # Chronological date-disjoint split: earlier ~70% of dates for fit, later ~30% + 2026 for test
    unique_dates = sorted(matched["date_str"].unique().tolist())
    cum_counts = [int((matched["date_str"] <= d).sum()) for d in unique_dates]
    target_n = int(0.70 * len(matched))
    cutoff_idx = min(range(len(unique_dates)), key=lambda i: abs(cum_counts[i] - target_n))
    # Guarantee test set has at least 3 days / paired FITS days
    cutoff_idx = min(cutoff_idx, len(unique_dates) - 4)
    fit_cutoff_date = unique_dates[cutoff_idx]
    fit_mask = (matched["date_str"] <= fit_cutoff_date).to_numpy()
    test_mask = ~fit_mask

    # Fit on chronological train split
    ols_train = _ols_fit_with_ci(x[fit_mask], y[fit_mask], dates=matched.loc[fit_mask, "date_str"].tolist())
    huber_train = HuberRegressor(max_iter=500).fit(x[fit_mask].reshape(-1, 1), y[fit_mask])

    y_pred_test_ols = ols_train["slope"] * x[test_mask] + ols_train["intercept"]
    y_pred_test_hub = huber_train.predict(x[test_mask].reshape(-1, 1))
    test_eval_ols = _eval_predictions(y[test_mask], y_pred_test_ols, [cls_list[i] for i in np.flatnonzero(test_mask)])
    test_eval_hub = _eval_predictions(y[test_mask], y_pred_test_hub, [cls_list[i] for i in np.flatnonzero(test_mask)])

    # Leave-One-Event-Out CV across ALL matched events
    loocv_ols = np.empty_like(y)
    loocv_hub = np.empty_like(y)
    for i in range(len(matched)):
        m = np.ones(len(matched), dtype=bool)
        m[i] = False
        r = stats.linregress(x[m], y[m])
        loocv_ols[i] = r.slope * x[i] + r.intercept
        hr = HuberRegressor(max_iter=500).fit(x[m].reshape(-1, 1), y[m])
        loocv_hub[i] = float(hr.predict(x[i : i + 1].reshape(-1, 1))[0])
    loocv_eval_ols = _eval_predictions(y, loocv_ols, cls_list)
    loocv_eval_hub = _eval_predictions(y, loocv_hub, cls_list)

    # Full-dataset OLS & Huber (strictly labeled PRELIMINARY descriptive parameters)
    ols_all = _ols_fit_with_ci(x, y, dates=matched["date_str"].tolist())
    huber_all = HuberRegressor(max_iter=500).fit(x.reshape(-1, 1), y)

    _save_plot(matched, fit_mask, ols_all, huber_all)

    class_counts_all = matched["true_class_group"].value_counts().to_dict()
    class_counts_fit = matched.loc[fit_mask, "true_class_group"].value_counts().to_dict()
    class_counts_test = matched.loc[test_mask, "true_class_group"].value_counts().to_dict()

    small_groups = [
        f"{split_name}:{grp} (n={cnt} < 8, not statistically meaningful)"
        for split_name, counts in (("fit", class_counts_fit), ("test", class_counts_test), ("all", class_counts_all))
        for grp in ("B_or_below", "C", "M", "X")
        for cnt in [int(counts.get(grp, 0))]
        if cnt < 8
    ]

    payload = {
        "status": "PRELIMINARY — Experimental Empirical Calibration Only (NOT Validated)",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "matching_summary": {
            "total_matched_events": int(len(matched)),
            "from_2025_parquet": int((matched["dataset"] == "solexs_parquet_2025").sum()),
            "from_2026_paired_fits": int((matched["dataset"] == "paired_fits_2026").sum()),
            "skipped_incomplete_coverage": {"parquet_2025": int(skip25), "paired_2026": int(skip26)},
            "counts_by_class_all": {k: int(class_counts_all.get(k, 0)) for k in CLASS_ORDER},
            "counts_by_class_fit": {k: int(class_counts_fit.get(k, 0)) for k in CLASS_ORDER},
            "counts_by_class_test": {k: int(class_counts_test.get(k, 0)) for k in CLASS_ORDER},
            "small_sample_warnings": small_groups,
        },
        "observed_range": {
            "solexs_peak_counts_min": float(matched["solexs_peak_counts"].min()),
            "solexs_peak_counts_max": float(matched["solexs_peak_counts"].max()),
            "goes_xrsb_irrad_min_wm2": float(matched["xrsb_irrad"].min()),
            "goes_xrsb_irrad_max_wm2": float(matched["xrsb_irrad"].max()),
            "max_observed_goes_class": str(matched.loc[matched["xrsb_irrad"].idxmax(), "flare_class"]),
            "x_class_events_observed": 0,
            "extrapolation_warning": "ZERO X-class events (>=1e-4 W/m^2) were observed. Do NOT extrapolate above max observed counts/flux or claim X-class calibration.",
        },
        "chronological_split": {
            "fit_dates_through": fit_cutoff_date,
            "fit_date_range": [matched.loc[fit_mask, "date_str"].min(), matched.loc[fit_mask, "date_str"].max()],
            "test_date_range": [matched.loc[test_mask, "date_str"].min(), matched.loc[test_mask, "date_str"].max()],
            "fit_ols": ols_train,
            "fit_huber": {"slope": float(huber_train.coef_[0]), "intercept": float(huber_train.intercept_)},
            "holdout_test_ols": test_eval_ols,
            "holdout_test_huber": test_eval_hub,
        },
        "loocv_all_events": {
            "ols": loocv_eval_ols,
            "huber": loocv_eval_hub,
        },
        "all_events_descriptive_fit_preliminary": {
            "ols": ols_all,
            "huber": {"slope": float(huber_all.coef_[0]), "intercept": float(huber_all.intercept_)},
        },
        "scatter_points": [
            {
                "flare_id": str(row["flare_id"]),
                "flare_class": str(row["flare_class"]),
                "true_class_group": str(row["true_class_group"]),
                "dataset": str(row["dataset"]),
                "date_str": str(row["date_str"]),
                "split": "fit" if bool(fit_mask[idx]) else "test",
                "solexs_peak_counts": float(row["solexs_peak_counts"]),
                "xrsb_irrad": float(row["xrsb_irrad"]),
                "log10_solexs": float(row["log10_solexs"]),
                "log10_goes": float(row["log10_goes"]),
            }
            for idx, (_, row) in enumerate(matched.iterrows())
        ],
        "class_thresholds_wm2": {"B_or_below": "< 1e-6", "C": "[1e-6, 1e-5)", "M": "[1e-5, 1e-4)", "X": ">= 1e-4"},
        "plot_path": str(OUTPUT_PLOT.relative_to(ROOT)).replace("\\", "/"),
    }
    write_json(OUTPUT_JSON, payload)

    md_lines = [
        "# Phase 4 (PRELIMINARY): Empirical SoLEXS-to-GOES Flux & Class Calibration",
        "",
        "> **PRELIMINARY — EXPERIMENTAL ONLY:** Zero X-class events exist (`n_X = 0`). Calibration is strictly empirical across observed `B/C/M` events and must not be extrapolated or used as an operational classifier.",
        "",
        f"- **Matched events:** `{len(matched)}` (`{payload['matching_summary']['from_2025_parquet']}` from 25-day 2025 Parquet + `{payload['matching_summary']['from_2026_paired_fits']}` from 2026 Paired FITS).",
        f"- **Observed counts by class:** `B_or_below={class_counts_all.get('B_or_below', 0)}`, `C={class_counts_all.get('C', 0)}`, `M={class_counts_all.get('M', 0)}`, `X={class_counts_all.get('X', 0)}`.",
        f"- **Observed range:** SoLEXS peak `{matched['solexs_peak_counts'].min():.1f}` .. `{matched['solexs_peak_counts'].max():.1f} counts/s`; GOES peak `{matched['xrsb_irrad'].min():.2e}` .. `{matched['xrsb_irrad'].max():.2e} W/m^2` (`{payload['observed_range']['max_observed_goes_class']}`).",
        "",
        "## Chronological Split Fit (`<= " + fit_cutoff_date + "` -> Later Dates)",
        f"- **OLS (train n={ols_train['n']}):** `log10(F) = {ols_train['slope']:.4f} * log10(C) + ({ols_train['intercept']:.4f})`, `R2_fit = {ols_train['r2_fit']:.4f}`",
        f"  - Slope analytical 95% CI: `[{ols_train['slope_t_ci95'][0]:.4f}, {ols_train['slope_t_ci95'][1]:.4f}]`",
        f"  - Holdout Test (`n={test_eval_ols['n']}`): `MAE_log10 = {test_eval_ols['mae_log10_flux']:.4f}` (typical flux factor `{test_eval_ols['typical_flux_factor_10_pow_mae']:.2f}x`), `R2 = {test_eval_ols['r2_log10_flux']:.4f}`, Class accuracy = `{test_eval_ols['class_accuracy']:.3f}`",
        f"- **Huber Holdout Test:** `MAE_log10 = {test_eval_hub['mae_log10_flux']:.4f}`, Class accuracy = `{test_eval_hub['class_accuracy']:.3f}`",
        "",
        "## Leave-One-Event-Out CV (All Events, `n=" + str(len(matched)) + "`)",
        f"- **OLS LOOCV:** `MAE_log10 = {loocv_eval_ols['mae_log10_flux']:.4f}` (typical factor `{loocv_eval_ols['typical_flux_factor_10_pow_mae']:.2f}x`), `RMSE_log10 = {loocv_eval_ols['rmse_log10_flux']:.4f}`, `R2 = {loocv_eval_ols['r2_log10_flux']:.4f}`, Class accuracy = `{loocv_eval_ols['class_accuracy']:.3f}`",
        f"- **Huber LOOCV:** `MAE_log10 = {loocv_eval_hub['mae_log10_flux']:.4f}`, Class accuracy = `{loocv_eval_hub['class_accuracy']:.3f}`",
        "",
        "### Small-Sample Notices (`n < 8`)",
    ]
    for w in small_groups:
        md_lines.append(f"- {w}")
    OUTPUT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Saved {OUTPUT_JSON} and {OUTPUT_MD}")
    return payload


if __name__ == "__main__":
    out = run()
    print(json.dumps({
        "matching": out["matching_summary"],
        "chrono_ols_train": out["chronological_split"]["fit_ols"],
        "chrono_ols_test": out["chronological_split"]["holdout_test_ols"],
        "loocv_ols": out["loocv_all_events"]["ols"],
    }, indent=2))
