"""Unit tests for strictly causal splitting, windowing, feature extraction, metrics, and bootstrap CI."""
from __future__ import annotations

import numpy as np
import pytest

from ml.exp_common import (
    audit_date_leakage,
    build_600s_120s_windows,
    chronological_day_split,
    contingency_metrics,
    day_block_bootstrap_ci,
    engineered_feature_names,
    extract_causal_features_from_run,
    iter_contiguous_1s_runs,
    regression_metrics,
)


def test_chronological_day_split_disjoint_and_ordered():
    dates = [f"2025-09-{d:02d}" for d in range(1, 26)]
    split = chronological_day_split(dates, n_val=4, n_test=4)
    assert len(split["train"]) == 17
    assert len(split["val"]) == 4
    assert len(split["test"]) == 4
    assert max(split["train"]) < min(split["val"])
    assert max(split["val"]) < min(split["test"])
    assert set(split["train"]).isdisjoint(split["val"])
    assert set(split["train"]).isdisjoint(split["test"])
    assert set(split["val"]).isdisjoint(split["test"])

    with pytest.raises(ValueError):
        chronological_day_split(["2025-09-01", "2025-09-02"], n_val=4, n_test=4)


def test_audit_date_leakage_flags_dev_and_colab_overlap():
    clean = audit_date_leakage(["2025-09-30", "2025-10-01"], model_train_dates=["2025-09-01"])
    assert clean["disjoint_from_model_train"] is True
    assert clean["disjoint_from_colab_ridge_train"] is True
    assert clean["independent_of_paired_dev_dates"] is True

    overlapping = audit_date_leakage(["2026-07-30", "2026-05-08"], model_train_dates=["2026-07-30"])
    assert overlapping["disjoint_from_model_train"] is False
    assert overlapping["disjoint_from_colab_ridge_train"] is False
    assert overlapping["independent_of_paired_dev_dates"] is False


def test_build_windows_respects_gaps_and_nans():
    # Run A: t=0..749 (750 pts -> 750 - 720 + 1 = 31 windows)
    # Gap of 5 seconds, Run B: t=755..1504 with NaN at 1100 splits into < 720 subruns
    t_a = np.arange(0, 750, dtype=np.int64)
    c_a = np.arange(0, 750, dtype=np.float64) + 10.0

    t_b = np.arange(755, 1505, dtype=np.int64)
    c_b = np.ones_like(t_b, dtype=np.float64) * 50.0
    c_b[345] = np.nan

    t_all = np.concatenate([t_a, t_b])
    c_all = np.concatenate([c_a, c_b])

    runs = list(iter_contiguous_1s_runs(t_all, c_all, min_length=1))
    assert len(runs) == 3

    built = build_600s_120s_windows(t_all, c_all, window_size=600, horizon=120, stride=1)
    assert built["windows"].shape == (31, 600)
    assert np.all(built["t_target"] - built["t_now"] == 120)
    assert np.allclose(built["y_true"] - built["y_current"], 120.0)


def test_extract_causal_features_has_no_future_leakage():
    rng = np.random.default_rng(7)
    base = 20.0 + rng.normal(0.0, 2.0, size=1000)
    perturbed = base.copy()
    perturbed[701:] += 5000.0  # Huge spike strictly after t=700

    res_a = extract_causal_features_from_run(base, window_size=600, horizon=120, include_target=False)
    res_b = extract_causal_features_from_run(perturbed, window_size=600, horizon=120, include_target=False)

    assert res_a["X"].shape[1] == len(engineered_feature_names())
    assert np.all(np.isfinite(res_a["X"]))
    # idx_now starts at 599; index 101 corresponds to t=700
    mask_upto_700 = res_a["idx_now"] <= 700
    assert mask_upto_700.sum() == 102
    assert np.allclose(res_a["X"][mask_upto_700], res_b["X"][mask_upto_700], equal_nan=False)
    assert not np.allclose(res_a["X"][~mask_upto_700], res_b["X"][~mask_upto_700])


def test_metrics_and_day_block_bootstrap():
    reg = regression_metrics(np.array([10.0, 20.0, 30.0]), np.array([12.0, 20.0, 26.0]))
    assert reg["count"] == 3
    assert reg["mae"] == pytest.approx(2.0)

    yt = np.array([1, 1, 0, 0, 0, 0], dtype=bool)
    yp = np.array([1, 0, 1, 0, 0, 0], dtype=bool)
    probs = np.array([0.8, 0.4, 0.7, 0.1, 0.1, 0.1])
    cm = contingency_metrics(yt, yp, y_prob=probs)
    # TP=1, FP=1, FN=1, TN=3 -> POD=0.5, POFD=0.25, TSS=0.25, FAR=0.5
    assert cm["pod"] == pytest.approx(0.5)
    assert cm["pofd"] == pytest.approx(0.25)
    assert cm["tss"] == pytest.approx(0.25)
    assert cm["far_ratio"] == pytest.approx(0.5)
    assert cm["bss"] is not None

    days = [
        {"day": "d1", "n": 100, "err": 1000.0},
        {"day": "d2", "n": 100, "err": 1400.0},
        {"day": "d3", "n": 100, "err": 1200.0},
    ]
    ci = day_block_bootstrap_ci(
        days,
        stat_fn=lambda rows: sum(r["err"] for r in rows) / sum(r["n"] for r in rows),
        n_boot=200,
        seed=42,
    )
    assert ci["point"] == pytest.approx(12.0)
    assert ci["ci_low"] <= ci["point"] <= ci["ci_high"]
    assert ci["valid_replicates"] == 200
