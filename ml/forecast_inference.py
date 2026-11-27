# Forecast model inference.
# The production artifact is the Ridge model handed off from the Colab workflow.
# Per colab/KARN_Ridge_Backend_Handoff/metadata.json, it was trained on raw
# SoLEXS COUNTS (counts/s), which the KARN pipeline stores in `solexs_flux`.

from pathlib import Path
import numpy as np
import pandas as pd
from fastapi import HTTPException

# Expected location of the serialized model (e.g., a joblib or pickle file)
MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "forecast" / "ridge_model.pkl"
FORECAST_WINDOW_SIZE = 600
FORECAST_HORIZON_SECONDS = 120
MAX_TIMESTAMP_GAP_SECONDS = 2
FORECAST_FEATURE = "solexs_flux"


def load_model():
    """Load the Ridge regression model if the artifact exists.

    Returns:
        The deserialized model object.
    Raises:
        FileNotFoundError: If the model file is missing.
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Forecast model artifact not found at {MODEL_PATH}")
    # The model is a scikit-learn Ridge regression trained on 600s of COUNTS.
    import joblib
    return joblib.load(MODEL_PATH)


def validate_input(df: pd.DataFrame) -> pd.DataFrame:
    """Validate that the input DataFrame meets the forecasting requirements.

    Requirements:
        * Exactly 600 rows (historical observations).
        * No NaN or infinite values.
        * Monotonically increasing timestamps.
        * No gaps larger than 2 seconds between consecutive timestamps.
        * Presence of the `solexs_flux` column (SoLEXS count rate in counts/s).

    Args:
        df: DataFrame containing the telemetry window.
    Returns:
        The validated DataFrame (may be a copy).
    Raises:
        HTTPException: 422 if validation fails.
    """
    # 1. Row count
    if df.shape[0] != FORECAST_WINDOW_SIZE:
        raise HTTPException(status_code=422, detail="Forecast model requires exactly 600 historical observations.")

    # 2. Timestamp column existence
    if "timestamp" not in df.columns:
        raise HTTPException(status_code=422, detail="Timestamp column missing from input data.")

    # 3. Convert timestamps to UTC datetime and check monotonicity
    try:
        ts = pd.to_datetime(df["timestamp"], utc=True)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="Timestamps must be valid datetimes.") from exc
    if ts.isna().any():
        raise HTTPException(status_code=422, detail="Timestamps must be valid datetimes.")
    if not ts.is_monotonic_increasing or (ts.diff().dropna() <= pd.Timedelta(0)).any():
        raise HTTPException(status_code=422, detail="Timestamps must be strictly increasing.")

    # 4. Enforce maximum gap of 2 seconds
    gaps = ts.diff().dt.total_seconds().iloc[1:]
    if (gaps > MAX_TIMESTAMP_GAP_SECONDS).any():
        raise HTTPException(status_code=422, detail="Timestamp gaps greater than 2 seconds are not allowed.")

    # 5. Required count-rate column (COUNTS stored as solexs_flux)
    if FORECAST_FEATURE not in df.columns:
        raise HTTPException(status_code=422, detail="Required column 'solexs_flux' (SoLEXS count rate in counts/s) is missing.")

    # 6. Numeric validation for the count-rate column
    if not np.isfinite(df[FORECAST_FEATURE].to_numpy(dtype=float, na_value=np.nan)).all():
        raise HTTPException(status_code=422, detail="Input contains NaN or infinite values.")

    # Keep only timestamp and solexs_flux (the model consumes raw COUNTS values)
    return df[["timestamp", FORECAST_FEATURE]].copy()


def build_model_input(df: pd.DataFrame) -> np.ndarray:
    """Convert a validated forecast window to the Ridge input shape."""
    values = df[[FORECAST_FEATURE]].to_numpy(dtype=np.float32)
    return values.reshape(1, FORECAST_WINDOW_SIZE)


def predict_future_count_rate(df: pd.DataFrame) -> float:
    """Run the forecasting model on a validated 600-row window.

    Args:
        df: Validated DataFrame with exactly 600 rows and a 'solexs_flux' column.
    Returns:
        Predicted SoLEXS count rate (counts/s) 120 seconds ahead.
    """
    model = load_model()
    # Extract the solexs_flux (COUNTS) column; shape must be (1, 600)
    pred = model.predict(build_model_input(df))
    # Ensure the prediction is a finite float
    if not np.isfinite(pred).all():
        raise HTTPException(status_code=500, detail="Model produced non-finite prediction.")
    return float(pred[0])
