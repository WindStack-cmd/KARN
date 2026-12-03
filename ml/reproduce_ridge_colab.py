"""Attempt to reproduce Colab Ridge handoff metrics from 2026-05-08..10 SoLEXS ZIPs.

Reads the three raw ZIP archives from Downloads (read-only), builds strictly
contiguous finite 600s->t+120s windows, trains a fresh Ridge(alpha=1.0) on
2026-05-08 + 2026-05-09, evaluates on 2026-05-10 alongside Persistence and the
frozen handoff model (read-only), and compares against
colab/KARN_Ridge_Backend_Handoff/metadata.json.

Does NOT overwrite models/forecast/ridge_model.pkl or modify any API route.
"""
from __future__ import annotations

import gzip
import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from astropy.io import fits
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, root_mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
DOWNLOADS = Path(r"C:\Users\DELL\Downloads")
METADATA_PATH = ROOT / "colab" / "KARN_Ridge_Backend_Handoff" / "metadata.json"
FROZEN_MODEL_PATH = ROOT / "models" / "forecast" / "ridge_model.pkl"
OUT_JSON = ROOT / "results" / "ridge_reproduction.json"
OUT_MD = ROOT / "results" / "ridge_reproduction.md"

WINDOW_SIZE = 600
HORIZON_SECONDS = 120


def _load_solexs_zip(day: str) -> tuple[np.ndarray, np.ndarray]:
    zp = DOWNLOADS / f"AL1_SLX_L1_{day}_v1.0.zip"
    if not zp.exists():
        raise FileNotFoundError(f"Missing SoLEXS archive: {zp}")
    with zipfile.ZipFile(zp) as zf:
        lc_names = [n for n in zf.namelist() if n.endswith(".lc.gz")]
        if not lc_names:
            raise FileNotFoundError(f"No .lc.gz inside {zp}")
        raw = gzip.decompress(zf.read(lc_names[0]))
    with fits.open(io.BytesIO(raw)) as hdul:
        data = hdul[1].data
        times = np.rint(np.array(data["TIME"], dtype=np.float64)).astype(np.int64)
        counts = np.array(data["COUNTS"], dtype=np.float64)
    return times, counts


def _build_windows(times: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid = np.isfinite(times) & np.isfinite(counts)
    span = WINDOW_SIZE + HORIZON_SECONDS
    xs, ys = [], []
    n = len(counts)
    i = 0
    while i < n:
        if not valid[i]:
            i += 1
            continue
        j = i + 1
        while j < n and valid[j] and (times[j] - times[j - 1] == 1):
            j += 1
        if j - i >= span:
            c_run = counts[i:j].astype(np.float32, copy=False)
            win = sliding_window_view(c_run[:-HORIZON_SECONDS], WINDOW_SIZE)
            y = c_run[span - 1:]
            xs.append(win)
            ys.append(y)
        i = j
    if not xs:
        return np.empty((0, WINDOW_SIZE), dtype=np.float32), np.empty((0,), dtype=np.float32)
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    return {
        "count": int(len(y_true)),
        "MSE": float(mean_squared_error(y_true, y_pred)),
        "RMSE": float(root_mean_squared_error(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def main() -> None:
    x_tr_parts, y_tr_parts = [], []
    day_counts: dict[str, int] = {}
    for day in ("20260508", "20260509"):
        t, c = _load_solexs_zip(day)
        x, y = _build_windows(t, c)
        day_counts[day] = int(len(y))
        if len(y):
            x_tr_parts.append(x)
            y_tr_parts.append(y)

    x_train = np.concatenate(x_tr_parts, axis=0)
    y_train = np.concatenate(y_tr_parts, axis=0)

    t_test, c_test = _load_solexs_zip("20260510")
    x_test, y_test = _build_windows(t_test, c_test)
    day_counts["20260510"] = int(len(y_test))

    fresh_ridge = Ridge(alpha=1.0)
    fresh_ridge.fit(x_train, y_train)
    pred_fresh = fresh_ridge.predict(x_test)
    pred_pers = x_test[:, -1].astype(np.float64)

    frozen_ridge = joblib.load(FROZEN_MODEL_PATH)
    pred_frozen = frozen_ridge.predict(x_test)

    colab_meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))["metrics"]

    res_pers = _metrics(y_test, pred_pers)
    res_fresh = _metrics(y_test, pred_fresh)
    res_frozen = _metrics(y_test, pred_frozen)

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_archives": [
            r"C:\Users\DELL\Downloads\AL1_SLX_L1_20260508_v1.0.zip",
            r"C:\Users\DELL\Downloads\AL1_SLX_L1_20260509_v1.0.zip",
            r"C:\Users\DELL\Downloads\AL1_SLX_L1_20260510_v1.0.zip",
        ],
        "window_policy": "Strictly finite 1s-contiguous 600s input -> t+120s target (no NaN interpolation)",
        "window_counts": day_counts,
        "train_windows_total": int(len(y_train)),
        "test_windows_total": int(len(y_test)),
        "reproduced_on_2026_05_10": {
            "persistence": res_pers,
            "fresh_ridge_alpha_1": res_fresh,
            "frozen_handoff_ridge": res_frozen,
        },
        "colab_metadata_reported": colab_meta,
        "fresh_ridge_coef_sum": float(np.sum(fresh_ridge.coef_)),
        "fresh_ridge_intercept": float(fresh_ridge.intercept_),
        "frozen_ridge_coef_sum": float(np.sum(frozen_ridge.coef_)),
        "frozen_ridge_intercept": float(frozen_ridge.intercept_),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, indent=2), encoding="utf-8")

    md = f"""# Ridge Colab Reproduction (`2026-05-08..10`)

Evaluated strictly contiguous finite `600s -> t+120s` SoLEXS `COUNTS` windows from `C:\\Users\\DELL\\Downloads\\AL1_SLX_L1_20260508..10_v1.0.zip` (train: `05-08` + `05-09` = `{len(y_train):,}` windows; test: `05-10` = `{len(y_test):,}` windows). `models/forecast/ridge_model.pkl` was **not** modified.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Persistence (reproduced `05-10`) | {res_pers['MAE']:.4f} | {res_pers['RMSE']:.4f} | {res_pers['R2']:.4f} |
| Fresh Ridge (`alpha=1.0`, `05-08..09` -> `05-10`) | {res_fresh['MAE']:.4f} | {res_fresh['RMSE']:.4f} | {res_fresh['R2']:.4f} |
| Frozen Handoff Ridge (`ridge_model.pkl` on `05-10`) | {res_frozen['MAE']:.4f} | {res_frozen['RMSE']:.4f} | {res_frozen['R2']:.4f} |
| Colab `metadata.json` Persistence (inherited) | {colab_meta['persistence']['MAE']:.4f} | {colab_meta['persistence']['RMSE']:.4f} | {colab_meta['persistence']['R2']:.4f} |
| Colab `metadata.json` Ridge (inherited) | {colab_meta['ridge']['MAE']:.4f} | {colab_meta['ridge']['RMSE']:.4f} | {colab_meta['ridge']['R2']:.4f} |

- **Fresh Ridge parameters:** `coef_sum={result['fresh_ridge_coef_sum']:.6f}`, `intercept={result['fresh_ridge_intercept']:.6f}`
- **Frozen Ridge parameters:** `coef_sum={result['frozen_ridge_coef_sum']:.6f}`, `intercept={result['frozen_ridge_intercept']:.6f}`
"""
    OUT_MD.write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
