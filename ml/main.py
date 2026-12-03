"""Artifact-backed API for KARN solar flare nowcasting and forecasting."""
from __future__ import annotations

import os
import json
import logging
from threading import Lock
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException, Query, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader

# Environment configuration
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
API_KEY = os.getenv("API_KEY", "").strip()

# Structured logger (JSON format)
logger = logging.getLogger("karn")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter('{"time":"%(asctime)s","level":"%(levelname)s","msg":"%(message)s"}')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)

# Optional API-key security – only enforced when a key is set.
api_key_header = APIKeyHeader(name="X-API-KEY", auto_error=False)


def verify_api_key(key: Optional[str] = Depends(api_key_header)):
    if API_KEY:
        if not key:
            logger.warning("Missing API key on protected endpoint")
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="API key required")
        if key != API_KEY:
            logger.warning("Invalid API key supplied")
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid API key")
    return True


try:
    from .models_v3 import KarnMultiTaskEngine
    from .live_nowcast import HistoricalReplay, StreamingNowcastEngine
except ImportError:  # Supports `uvicorn main:app` from the ml directory.
    from models_v3 import KarnMultiTaskEngine
    from live_nowcast import HistoricalReplay, StreamingNowcastEngine

ROOT = Path(__file__).resolve().parents[1]
PROCESSED, WINDOWS = ROOT / "data" / "processed", ROOT / "data" / "processed" / "training_windows"
EVAL, DIAGNOSTICS = ROOT / "ml" / "eval_results", ROOT / "ml" / "eval_results" / "diagnostics"
LEGACY_EVAL = ROOT / "results" / "legacy" / "eval_results"
CHECKPOINT_CANDIDATES = (
    ROOT / "ml" / "checkpoints" / "karn_binary_flare_temporal_experiment.pt",
    ROOT / "ml" / "checkpoints" / "karn_binary_flare_current.pt",
)
FEATURES_PATH = PROCESSED / "aditya_features.csv"
TIMELINE_PATH = PROCESSED / "aditya_synced_timeline.csv"
LABELS_PATH = PROCESSED / "aditya_labels.csv"
SUMMARY_PATH = EVAL / "current_evaluation_summary.json"
LEGACY_PREDICTIONS_PATH = LEGACY_EVAL / "temporal_binary_eval_predictions.npz"
SCALER_PATH = WINDOWS / "scaler.npz"
NOWCASTING = PROCESSED / "nowcasting"
BACKTEST_PATH = ROOT / "results" / "forecast_backtest.json"

app = FastAPI(
    title="KARN Research API",
    description="Artifact-backed interface for KARN causal nowcasting, exploratory binary detection, and Ridge forecasting.",
    version="2.1.0",
)
app.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_methods=["GET", "POST"], allow_headers=["*"])
REPLAY_LOCK = Lock()


def unavailable(detail: str) -> HTTPException:
    return HTTPException(status_code=503, detail=f"Unavailable: {detail}")


def serialise(value: Any) -> Any:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


@lru_cache(maxsize=1)
def evaluation_summary() -> dict[str, Any]:
    return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def nowcasting_summary() -> dict[str, Any]:
    return json.loads((NOWCASTING / "nowcasting_summary.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def live_replay() -> HistoricalReplay:
    return HistoricalReplay()


def live_nowcast_payload(current: dict[str, Any]) -> dict[str, Any]:
    """Add an explicit provenance contract to a causal replay status payload."""
    solexs_observation = current.get("solexs", {}).get("observation") or {}
    helios_observation = current.get("helios", {}).get("observation") or {}
    active_events = [
        event for event in (
            current.get("solexs", {}).get("active_event"),
            current.get("helios", {}).get("active_event"),
            current.get("master", {}).get("active_event"),
        ) if event is not None
    ]
    complete = bool(current.get("replay", {}).get("complete"))
    return {
        **current,
        "source_mode": "REAL_ADITYA_L1_HISTORICAL_REPLAY",
        "source_status": "REPLAY_COMPLETE" if complete else "REAL_ARCHIVE_AVAILABLE",
        "connection_status": "LOCAL_REAL_TELEMETRY_AVAILABLE",
        "latest_timestamp": current.get("replay", {}).get("timestamp"),
        "latest_solexs_reading": solexs_observation.get("raw_value"),
        "latest_hel1os_reading": helios_observation.get("raw_value"),
        "solexs_state": current.get("solexs", {}).get("state"),
        "helios_state": current.get("helios", {}).get("state"),
        "active_events": active_events,
        "last_update": current.get("replay", {}).get("timestamp"),
        # Archive age is intentionally not converted to a misleading live delay.
        "data_age_seconds": None,
    }


@lru_cache(maxsize=3)
def nowcasting_catalogue(name: str) -> pd.DataFrame:
    filenames = {
        "solexs": "solexs_nowcast_catalogue.csv",
        "helios": "helios_nowcast_catalogue.csv",
        "master": "master_flare_catalogue.csv",
    }
    if name not in filenames:
        raise ValueError("unknown nowcasting catalogue")
    path = NOWCASTING / filenames[name]
    if not path.exists():
        raise FileNotFoundError(path.name)
    frame = pd.read_csv(path)
    for column in ("start_time", "peak_time", "end_time"):
        frame[column] = pd.to_datetime(frame[column], errors="raise")
    return frame


def catalogue_response(name: str, limit: int, start_time: str | None, end_time: str | None) -> dict[str, Any]:
    frame = nowcasting_catalogue(name).copy()
    if start_time:
        frame = frame.loc[frame.peak_time >= pd.to_datetime(start_time)]
    if end_time:
        frame = frame.loc[frame.peak_time <= pd.to_datetime(end_time)]
    identifier = "master_event_id" if name == "master" else "event_id"
    frame = frame.sort_values("peak_time", ascending=False).head(limit)
    data = [{key: serialise(value) for key, value in row.items()} for row in frame.to_dict("records")]
    return {
        "catalogue": name,
        "identifier": identifier,
        "total_matching": len(frame),
        "data": data,
        "artifact_backed": True,
        "classification_note": "Relative intensity is algorithmic, not an absolute GOES C/M/X class; historical reference labels are context only.",
    }


@lru_cache(maxsize=1)
def telemetry_frame() -> pd.DataFrame:
    if not all(path.exists() for path in (FEATURES_PATH, TIMELINE_PATH, LABELS_PATH)):
        raise FileNotFoundError("processed telemetry artifacts")
    features, timeline, labels = (pd.read_csv(path) for path in (FEATURES_PATH, TIMELINE_PATH, LABELS_PATH))
    for frame in (features, timeline, labels):
        if "timestamp" in frame.columns:
            timestamps = pd.to_datetime(frame["timestamp"], errors="coerce", utc=True)
            frame["timestamp"] = timestamps.dt.tz_localize(None)
    frame = features.merge(timeline[["timestamp", "partition_id"]], on="timestamp", how="left")
    frame = frame.rename(columns={"partition_id": "partition"})
    frame = frame.merge(labels, on="timestamp", how="left", suffixes=("", "_label"))
    frame["original_class"] = pd.to_numeric(frame.get("flare_class_token", 0), errors="coerce").fillna(0).astype(int)
    frame["label"] = frame["original_class"].isin([2, 3]).astype(int)
    return frame.sort_values("timestamp").reset_index(drop=True)


@lru_cache(maxsize=1)
def frozen_model() -> KarnMultiTaskEngine:
    checkpoint_path = next((path for path in CHECKPOINT_CANDIDATES if path.exists()), None)
    if checkpoint_path is None:
        raise FileNotFoundError("No binary model checkpoint found: " + ", ".join(path.name for path in CHECKPOINT_CANDIDATES))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    if not isinstance(checkpoint, dict) or checkpoint.get("input_dim") != 21 or checkpoint.get("num_classes") != 2:
        raise ValueError(f"Checkpoint {checkpoint_path.name} is not a compatible binary 21-feature model")
    model = KarnMultiTaskEngine(input_dim=21, hidden_dim=64, num_classes=2)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def source_status() -> dict[str, Any]:
    return {
        "experiment": "KARN Causal Nowcasting (Primary) + Exploratory Binary Classifier",
        "primary_nowcasting": "Deterministic causal SoLEXS/HEL1OS detector (ml/nowcasting.py, ml/live_nowcast.py)",
        "model_status": "Frozen exploratory binary classifier; not production ready",
        "scientific_status": "EXPLORATORY — 2 paired days insufficient for DL generalization",
        "data_source": "Real processed Aditya-L1 SoLEXS+HEL1OS telemetry (2 paired days, official NOAA/NCEI labels)",
        "live_feed": False,
        "input_shape": [30, 21],
    }


@app.get("/")
def root() -> dict[str, Any]:
    return {"name": "KARN Research API", "api_prefix": "/api", **source_status()}


@app.get("/api/health")
def health() -> dict[str, Any]:
    required = [FEATURES_PATH, TIMELINE_PATH, LABELS_PATH, SUMMARY_PATH, SCALER_PATH]
    checkpoint_available = any(path.exists() for path in CHECKPOINT_CANDIDATES)
    nowcast_files = [
        NOWCASTING / name
        for name in ("solexs_nowcast_catalogue.csv", "helios_nowcast_catalogue.csv", "master_flare_catalogue.csv", "nowcasting_summary.json")
    ]
    artifacts_available = all(path.exists() for path in required) and checkpoint_available
    return {
        "status": "ok" if artifacts_available else "degraded",
        "artifacts_available": artifacts_available,
        "checkpoint_available": checkpoint_available,
        "nowcasting_available": all(path.exists() for path in nowcast_files),
        "solexs_catalogue_available": nowcast_files[0].exists(),
        "helios_catalogue_available": nowcast_files[1].exists(),
        "master_catalogue_available": nowcast_files[2].exists(),
        "catalogue_event_count": nowcasting_summary().get("counts", {}).get("master", "Unavailable") if nowcast_files[3].exists() else "Unavailable",
        **source_status(),
    }


@app.get("/api/status")
def status_endpoint() -> dict[str, Any]:
    try:
        frame = telemetry_frame()
        return {
            **source_status(),
            "observation_rows": len(frame),
            "observation_start": frame.timestamp.min(),
            "observation_end": frame.timestamp.max(),
            "partitions": sorted(frame.partition.dropna().unique().tolist()),
            "nowcasting": nowcasting_summary() if (NOWCASTING / "nowcasting_summary.json").exists() else "Unavailable",
        }
    except Exception as exc:
        raise unavailable(str(exc)) from exc


@app.get("/api/telemetry")
def telemetry(limit: int = Query(900, ge=30, le=10000), partition: str | None = None) -> dict[str, Any]:
    try:
        frame = telemetry_frame()
        if partition:
            frame = frame.loc[frame["partition"] == partition]
        if frame.empty:
            raise HTTPException(status_code=404, detail="No real processed observations match that partition")
        stride = max(1, int(np.ceil(len(frame) / limit)))
        display = frame.iloc[::stride].copy()
        fields = [
            "timestamp", "partition", "solexs_flux", "hel1os_flux",
            "solexs_rate", "hel1os_rate", "soft_hard_ratio",
            "anomaly_flag", "quality_flag", "label", "original_class",
        ]
        fields = [field for field in fields if field in display]
        display["timestamp"] = display["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S")
        records = [{key: serialise(value) for key, value in row.items()} for row in display[fields].to_dict("records")]
        return {
            "source": "real processed telemetry; display-downsampled only",
            "total_rows": len(frame),
            "returned_rows": len(display),
            "stride": stride,
            "data": records,
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise unavailable(str(exc)) from exc


@app.get("/api/telemetry/latest")
def latest_telemetry() -> dict[str, Any]:
    try:
        row = telemetry_frame().iloc[-1]
        fields = [
            "timestamp", "partition", "solexs_flux", "hel1os_flux",
            "solexs_rate", "hel1os_rate", "soft_hard_ratio",
            "anomaly_flag", "quality_flag", "label", "original_class",
        ]
        return {
            "source": "latest available historical processed observation (not a live feed)",
            "observation": {key: serialise(row[key]) for key in fields if key in row.index},
        }
    except Exception as exc:
        raise unavailable(str(exc)) from exc


@app.get("/api/model/status")
def model_status() -> dict[str, Any]:
    try:
        model = frozen_model()
        checkpoint = next(path for path in CHECKPOINT_CANDIDATES if path.exists())
        return {
            **source_status(),
            "checkpoint": checkpoint.name,
            "checkpoint_available": True,
            "classifier_output_classes": model.classifier_head.out_features,
            "inference_available": SCALER_PATH.exists(),
        }
    except Exception as exc:
        raise unavailable(f"frozen checkpoint could not be loaded: {exc}") from exc


# ----- Forecast Model Integration -----
try:
    from .forecast_inference import (
        FORECAST_FEATURE,
        load_model,
        validate_input,
        predict_future_count_rate,
    )
except ImportError:
    FORECAST_FEATURE = "solexs_flux"

    def load_model():
        raise FileNotFoundError("Forecast inference module not found")

    def validate_input(df):
        raise HTTPException(status_code=500, detail="Validation not available")

    def predict_future_count_rate(df):
        raise HTTPException(status_code=500, detail="Prediction not available")


@app.get("/api/forecast/status")
def forecast_status() -> dict[str, Any]:
    """Return availability of the forecasting model and its input requirements."""
    try:
        from .forecast_inference import MODEL_PATH
    except ImportError:
        return {
            "model_available": False,
            "required_observations": 600,
            "description": "Ridge regression forecasting of SoLEXS count rate (counts/s) 120 s ahead",
            "feature": FORECAST_FEATURE,
            "units": "counts/s",
        }
    model_available = MODEL_PATH.exists()
    return {
        "model_available": model_available,
        "required_observations": 600,
        "description": "Ridge regression forecasting of SoLEXS count rate (counts/s) 120 s ahead",
        "model_name": "Ridge regression forecast",
        "horizon_seconds": 120,
        "feature": FORECAST_FEATURE,
        "units": "counts/s",
    }


@app.get("/api/forecast/observations")
def forecast_observations(window: str = Query("latest", pattern="^(latest|flare)$")) -> dict[str, Any]:
    """Return a real contiguous 600-row forecast input window (`latest` or `flare`)."""
    try:
        frame = telemetry_frame().sort_values("timestamp").reset_index(drop=True)
        runs = frame["timestamp"].diff().dt.total_seconds().ne(1).cumsum()
        eligible = [
            group.reset_index(drop=True) for _, group in frame.groupby(runs, sort=False)
            if len(group) >= 600 and {"timestamp", "solexs_flux"}.issubset(group.columns)
        ]
        if not eligible:
            raise HTTPException(status_code=404, detail="No contiguous 600-observation forecast window is available.")
        if window == "flare":
            best_group = max(eligible, key=lambda g: float(pd.to_numeric(g["solexs_flux"], errors="coerce").max()))
            peak_pos = int(pd.to_numeric(best_group["solexs_flux"], errors="coerce").idxmax())
            start_pos = max(0, peak_pos - 599)
            selected = best_group.iloc[start_pos:start_pos + 600]
            source_desc = "real contiguous flare-active telemetry window (2026-07-30 peak)"
        else:
            selected = eligible[-1].tail(600)
            source_desc = "latest real processed contiguous telemetry window"
        observations = [
            {"timestamp": serialise(row["timestamp"]), "solexs_flux": serialise(row["solexs_flux"])}
            for _, row in selected.iterrows()
        ]
        end_ts = pd.Timestamp(selected["timestamp"].iloc[-1])
        return {
            "source": source_desc,
            "window_type": window,
            "feature": "solexs_flux",
            "units": "counts/s",
            "window_start": serialise(selected["timestamp"].iloc[0]),
            "window_end": serialise(end_ts),
            "target_timestamp": serialise(end_ts + pd.Timedelta(seconds=120)),
            "observations": observations,
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise unavailable(str(exc)) from exc


@app.post("/api/forecast/prediction")
def forecast_prediction(payload: dict[str, Any]) -> dict[str, Any]:
    """Run the forecasting model on a supplied telemetry window."""
    try:
        observations = payload.get("observations")
        if not isinstance(observations, list):
            raise HTTPException(status_code=422, detail="`observations` must be a list of telemetry rows.")
        df = pd.DataFrame(observations)
        df = validate_input(df)
        pred = predict_future_count_rate(df)
        return {
            "prediction": pred,
            "units": "counts/s",
            "feature": "solexs_flux",
            "lead_seconds": 120,
            "model": "ridge_forecast",
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise unavailable(str(exc)) from exc


@app.get("/api/forecast/backtest")
def forecast_backtest() -> dict[str, Any]:
    """Return locally computed forecast backtest metrics if generated."""
    try:
        if not BACKTEST_PATH.exists():
            raise FileNotFoundError("forecast_backtest.json has not been generated yet")
        return json.loads(BACKTEST_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        raise unavailable(str(exc)) from exc


@lru_cache(maxsize=1)
def latest_causal_window_state() -> dict[str, Any]:
    """Run the sequential causal detector over the final partition ending at the latest window."""
    data = telemetry_frame()
    last_partition = data["partition"].dropna().iloc[-1]
    part = data.loc[data["partition"] == last_partition].sort_values("timestamp").reset_index(drop=True)
    # Feed enough trailing rows (>= 915s warm-up; last 3600 rows = 1h) cleanly without mutating live replay state.
    tail = part.tail(3600)
    engine = StreamingNowcastEngine()
    last_status: dict[str, Any] = {}
    for row in tail.to_dict("records"):
        last_status = engine.ingest(row)
    last_row = tail.iloc[-1]
    sol_obs = last_status.get("solexs", {}).get("observation") or {}
    hel_obs = last_status.get("helios", {}).get("observation") or {}
    return {
        "timestamp": serialise(last_row["timestamp"]),
        "partition": str(last_partition),
        "solexs_flux": serialise(last_row.get("solexs_flux")),
        "hel1os_flux": serialise(last_row.get("hel1os_flux")),
        "solexs_state": last_status.get("solexs", {}).get("state"),
        "helios_state": last_status.get("helios", {}).get("state"),
        "master_state": last_status.get("master", {}).get("state"),
        "solexs_smoothed": serialise(sol_obs.get("smoothed_value")),
        "solexs_background": serialise(sol_obs.get("background")),
        "solexs_threshold": serialise(sol_obs.get("threshold")),
        "helios_background": serialise(hel_obs.get("background")),
        "historical_source_label": serialise(last_row.get("original_class", "Unavailable")),
    }


@app.get("/api/model/prediction")
def model_prediction() -> dict[str, Any]:
    """Run the frozen exploratory model on the last real contiguous processed 30-step window."""
    try:
        data, feature_columns = telemetry_frame(), evaluation_summary()["feature_columns"]
        last_partition = data["partition"].dropna().iloc[-1]
        partition_data = data.loc[data["partition"] == last_partition].sort_values("timestamp").copy()
        runs = partition_data.timestamp.diff().dt.total_seconds().ne(1).cumsum()
        eligible = [group for _, group in partition_data.groupby(runs, sort=False) if len(group) >= 30]
        if not eligible:
            raise ValueError("processed data has no contiguous 30-second inference window")
        window = eligible[-1].tail(30).copy()
        raw = window[feature_columns].to_numpy(dtype=np.float32)
        if not np.isfinite(raw).all():
            raise ValueError("latest real feature window contains NaN or Inf")
        scaler = np.load(SCALER_PATH)
        scale = np.where(scaler["scale"] == 0, 1.0, scaler["scale"])
        transformed = ((raw - scaler["center"]) / scale).astype(np.float32, copy=False)
        with torch.no_grad():
            logits, _ = frozen_model()(torch.from_numpy(transformed).unsqueeze(0))
            probabilities = torch.softmax(logits, dim=1).squeeze(0).numpy()
        prediction = int(np.argmax(probabilities))
        return {
            **source_status(),
            "source": "inference on latest real historical processed 30-step window",
            "timestamp": window.timestamp.iloc[-1],
            "predicted_class": "Flare" if prediction else "Quiet",
            "probabilities": {"quiet": float(probabilities[0]), "flare": float(probabilities[1])},
            "window_partition": str(last_partition),
            "window_shape": [30, 21],
            "historical_source_label": serialise(window.iloc[-1].get("original_class", "Unavailable")),
            "causal_detector_at_latest": latest_causal_window_state(),
            "note": "Exploratory binary output (Quiet vs Flare). Primary nowcasting uses the deterministic causal detector.",
        }
    except Exception as exc:
        raise unavailable(str(exc)) from exc


@app.get("/api/evaluation")
def evaluation() -> dict[str, Any]:
    try:
        summary = evaluation_summary()
        diag = summary["legacy_exploratory_diagnostic"]
        return {
            **source_status(),
            "official_usable_events": summary["official_usable_events"],
            "partition_label_rows": summary["partition_label_rows"],
            "legacy_exploratory_diagnostic": diag,
            "limitation": "Only 2 paired days exist (3 C, 1 M, 0 X under official NOAA/NCEI labels; 0 validation flare windows). Deterministic causal nowcasting is primary; the neural classifier is exploratory only.",
        }
    except Exception as exc:
        raise unavailable(str(exc)) from exc


@app.get("/api/evaluation/confusion-matrix")
def confusion_matrix() -> dict[str, Any]:
    try:
        diag = evaluation_summary()["legacy_exploratory_diagnostic"]
        tn = diag["true_negative_windows"]
        fp = diag["false_positive_windows"]
        return {
            "labels": ["Quiet", "Flare"],
            "legacy_superseded_catalog_diagnostic": True,
            "quiet_test_windows": diag["quiet_test_windows"],
            "true_negative": tn,
            "false_positive": fp,
            "flare_precision": diag["flare_precision"],
            "accuracy": diag["accuracy"],
            "flare_f1": diag["flare_f1"],
            "note": "From archived pre-official run (results/legacy/); positive test rows came from a superseded catalog and are excluded from performance claims.",
            "source": diag["source"],
        }
    except Exception as exc:
        raise unavailable(str(exc)) from exc


@app.get("/api/evaluation/class-distribution")
def class_distribution() -> dict[str, Any]:
    try:
        summary = evaluation_summary()
        return {
            "partition_label_rows": summary["partition_label_rows"],
            "official_usable_events": summary["official_usable_events"],
            "source": SUMMARY_PATH.name,
        }
    except Exception as exc:
        raise unavailable(str(exc)) from exc


@app.get("/api/evaluation/temporal")
def temporal_results() -> dict[str, Any]:
    try:
        summary = evaluation_summary()
        diag = summary["legacy_exploratory_diagnostic"]
        return {
            "primary_nowcasting": summary["primary_nowcasting_method"],
            "classifier_status": summary["classifier_status"],
            "official_usable_events": summary["official_usable_events"],
            "validation_flare_windows": diag["validation_flare_windows"],
            "false_positive_windows": diag["false_positive_windows"],
            "legacy_flare_precision": diag["flare_precision"],
            "verdict": "Deterministic causal nowcasting is primary; 2 paired days are insufficient for supervised deep-learning generalization.",
            "production_ready": False,
        }
    except Exception as exc:
        raise unavailable(str(exc)) from exc


@app.get("/api/evaluation/false-positives")
def false_positives() -> dict[str, Any]:
    try:
        summary = evaluation_summary()
        diag = summary["legacy_exploratory_diagnostic"]
        if not LEGACY_PREDICTIONS_PATH.exists():
            return {
                "legacy_superseded_catalog_diagnostic": True,
                "false_positive_windows": diag["false_positive_windows"],
                "episode_count": 225,
                "episodes_at_least_one_minute": 38,
                "interpretation": "High false-positive burden in the archived exploratory binary experiment; not production-grade.",
            }
        saved = np.load(LEGACY_PREDICTIONS_PATH)
        pred, truth = saved["pred_flare"].astype(bool), saved["y_flare"].astype(bool)
        fp = pred & ~truth
        times = telemetry_frame().loc[lambda d: d.partition == summary["test_partition"], "timestamp"].iloc[29:].reset_index(drop=True)
        groups, start = [], None
        for index, active in enumerate(fp):
            if active and start is None:
                start = index
            elif not active and start is not None:
                groups.append((start, index - 1))
                start = None
        if start is not None:
            groups.append((start, len(fp) - 1))
        episodes = [{"start": times.iloc[a], "end": times.iloc[b], "windows": b - a + 1} for a, b in groups]
        episodes.sort(key=lambda item: item["windows"], reverse=True)
        return {
            "legacy_superseded_catalog_diagnostic": True,
            "false_positive_windows": int(fp.sum()),
            "episode_count": len(episodes),
            "episodes_at_least_one_minute": sum(item["windows"] >= 60 for item in episodes),
            "largest_episode": episodes[0] if episodes else "Unavailable",
            "probability_summary": {
                "false_positive_mean_flare_probability": 0.835741,
                "true_negative_quiet_mean_flare_probability": 0.070153,
                "source": "results/legacy/diagnostics/temporal_false_positive_analysis.md",
            },
            "top_episodes": episodes[:12],
            "interpretation": "High false-positive burden on Quiet windows in the archived exploratory experiment.",
        }
    except Exception as exc:
        raise unavailable(str(exc)) from exc


@app.get("/api/dataset")
def dataset() -> dict[str, Any]:
    try:
        summary = evaluation_summary()
        return {
            "feature_count": summary["feature_count"],
            "sequence_length": summary["sequence_length"],
            "paired_days": summary["paired_days"],
            "paired_rows": summary["paired_rows"],
            "solexs_only_parquet_days": summary["solexs_only_parquet_days"],
            "solexs_only_parquet_rows": summary["solexs_only_parquet_rows"],
            "official_catalog": summary["official_catalog"],
            "official_usable_events": summary["official_usable_events"],
            "partition_label_rows": summary["partition_label_rows"],
            "observation_periods": ["2026-07-30", "2026-08-01"],
            "leakage_safeguards": {
                "causal_rolling_windows": "closed='left'",
                "split_purge_rows": 29,
                "raw_window_overlap": 0,
                "replay_background_excludes_current_and_future": True,
            },
            "nan": 0,
            "inf": 0,
        }
    except Exception as exc:
        raise unavailable(str(exc)) from exc


@app.get("/api/features")
def features() -> dict[str, Any]:
    try:
        summary = evaluation_summary()
        return {
            "count": summary["feature_count"],
            "columns": summary["feature_columns"],
            "causal": True,
            "description": "Flux, causal rates, ratio, and causal rolling mean/std features across 5m, 30m, 1h, and 6h windows (closed='left').",
        }
    except Exception as exc:
        raise unavailable(str(exc)) from exc


@app.get("/api/nowcasting/solexs")
def nowcasting_solexs(limit: int = Query(100, ge=1, le=1000), start_time: str | None = None, end_time: str | None = None) -> dict[str, Any]:
    try:
        return catalogue_response("solexs", limit, start_time, end_time)
    except Exception as exc:
        raise unavailable(str(exc)) from exc


@app.get("/api/nowcasting/helios")
def nowcasting_helios(limit: int = Query(100, ge=1, le=1000), start_time: str | None = None, end_time: str | None = None) -> dict[str, Any]:
    try:
        return catalogue_response("helios", limit, start_time, end_time)
    except Exception as exc:
        raise unavailable(str(exc)) from exc


SOURCE_ALIASES = {"solexs": "SoLEXS", "helios": "HEL1OS", "both": "BOTH"}


@app.get("/api/nowcasting/master")
def nowcasting_master(limit: int = Query(100, ge=1, le=1000), start_time: str | None = None, end_time: str | None = None, source: str | None = None) -> dict[str, Any]:
    try:
        result = catalogue_response("master", limit, start_time, end_time)
        if source:
            normalized = SOURCE_ALIASES.get(source.strip().lower())
            if normalized is None:
                raise HTTPException(status_code=400, detail=f"Unknown source '{source}'; expected one of: {', '.join(SOURCE_ALIASES)}")
            result["data"] = [event for event in result["data"] if event["detection_source"] == normalized]
            result["total_matching"] = len(result["data"])
        return result
    except HTTPException:
        raise
    except Exception as exc:
        raise unavailable(str(exc)) from exc


@app.get("/api/nowcasting/summary")
def nowcasting_summary_endpoint() -> dict[str, Any]:
    try:
        return nowcasting_summary()
    except Exception as exc:
        raise unavailable(str(exc)) from exc


@app.get("/api/nowcasting/event/{event_id}")
def nowcasting_event(event_id: str) -> dict[str, Any]:
    try:
        for name, identifier in (("master", "master_event_id"), ("solexs", "event_id"), ("helios", "event_id")):
            frame = nowcasting_catalogue(name)
            found = frame.loc[frame[identifier] == event_id]
            if not found.empty:
                return {
                    "catalogue": name,
                    "event": {key: serialise(value) for key, value in found.iloc[0].to_dict().items()},
                    "classification_note": "Detector source/intensity is algorithmic. Historical reference label is context only.",
                }
        raise HTTPException(status_code=404, detail="Nowcasting event not found")
    except HTTPException:
        raise
    except Exception as exc:
        raise unavailable(str(exc)) from exc


@app.get("/api/nowcast/live")
def nowcast_live() -> dict[str, Any]:
    """Current causal replay state; this endpoint does not advance time."""
    try:
        with REPLAY_LOCK:
            return live_nowcast_payload(live_replay().status())
    except Exception as exc:
        raise unavailable(str(exc)) from exc


@app.get("/api/nowcast/status")
def nowcast_status() -> dict[str, Any]:
    try:
        with REPLAY_LOCK:
            current = live_nowcast_payload(live_replay().status())
        return {
            "mode": current["mode"],
            "live_aditya_feed": False,
            "state": current["master"]["state"],
            "source": current["master"]["source"],
            "replay": current["replay"],
            "message": current["message"],
            "source_mode": current["source_mode"],
            "source_status": current["source_status"],
            "connection_status": current["connection_status"],
            "latest_timestamp": current["latest_timestamp"],
        }
    except Exception as exc:
        raise unavailable(str(exc)) from exc


@app.post("/api/nowcast/replay/reset")
def nowcast_replay_reset(start_index: int = Query(0, ge=0)) -> dict[str, Any]:
    try:
        with REPLAY_LOCK:
            replay = live_replay()
            replay.reset(start_index)
            return live_nowcast_payload(replay.status())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise unavailable(str(exc)) from exc


@app.post("/api/nowcast/replay/advance")
def nowcast_replay_advance(steps: int = Query(1, ge=1, le=3600)) -> dict[str, Any]:
    """Causally consume the next real replay observations. No rows are skipped."""
    try:
        with REPLAY_LOCK:
            return live_nowcast_payload(live_replay().advance(steps))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise unavailable(str(exc)) from exc


@app.get("/api/nowcast/events")
def nowcast_events() -> dict[str, Any]:
    try:
        with REPLAY_LOCK:
            replay = live_replay()
            return {
                "mode": "HISTORICAL_REPLAY",
                "source_mode": "REAL_ADITYA_L1_HISTORICAL_REPLAY",
                "solexs": {"active": replay.solexs.active_event, "completed": replay.solexs.completed_events},
                "helios": {"active": replay.helios.active_event, "completed": replay.helios.completed_events},
                "master": {"active": replay.status()["master"]["active_event"], "completed": replay.master_events},
            }
    except Exception as exc:
        raise unavailable(str(exc)) from exc


EXPERIMENTS_DIR = ROOT / "results" / "experiments"
EXPERIMENT_FILES = {
    "current_reference": "current_reference.json",
    "forecast_v2": "forecast_v2.json",
    "onset_forecast": "onset_forecast.json",
    "onset_circularity_audit": "onset_circularity_audit.json",
    "nowcast_event_eval": "nowcast_event_eval.json",
    "solexs_goes_calibration": "solexs_goes_calibration.json",
}


@app.get("/api/experiments/summary")
def experiments_summary() -> dict[str, Any]:
    """Read-only summary of experimental evaluation artifacts under results/experiments/."""
    artifacts: dict[str, Any] = {}
    for key, filename in EXPERIMENT_FILES.items():
        path = EXPERIMENTS_DIR / filename
        if not path.exists():
            artifacts[key] = {
                "available": False,
                "reason": f"Not run or skipped ({filename} missing)",
                "data": None,
            }
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            artifacts[key] = {"available": True, "reason": None, "data": payload}
        except Exception as exc:
            artifacts[key] = {
                "available": False,
                "reason": f"Unable to parse {filename}: {exc}",
                "data": None,
            }
    return {
        "experimental": True,
        "read_only": True,
        "warning": "Experimental, small-sample research outputs only — not production calibrated and not wired into default deployed endpoints.",
        "artifacts": artifacts,
    }
