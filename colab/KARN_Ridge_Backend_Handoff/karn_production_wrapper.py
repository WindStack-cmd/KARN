import os
import pickle
import numpy as np
import pandas as pd

class KARNProductionWrapper:
    def __init__(self, model_path="best_model.pkl"):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"No trained model found at {model_path}")
        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)
        self.window_size = 600
        self.forecast_horizon = 120
        self.model_id = "KARN_Ridge_V1.0.0"

    def predict_safe(self, historical_counts, timestamps=None):
        try:
            counts = np.array(historical_counts, dtype=float)
            if len(counts) != self.window_size:
                raise ValueError(f"Length must be {self.window_size}. Got {len(counts)}.")
            if not np.isfinite(counts).all():
                raise ValueError("Non-finite (NaN or Inf) values detected.")
            latest_time = None
            if timestamps is not None:
                ts = pd.to_datetime(timestamps)
                if len(ts) != self.window_size:
                    raise ValueError("Timestamps length mismatch.")
                time_diffs = np.diff(ts).astype('timedelta64[s]').astype(int)
                if (time_diffs <= 0).any():
                    raise ValueError("Timestamps must be monotonic.")
                if (time_diffs > 2).any():
                    raise ValueError("Discontinuity gap > 2s.")
                latest_time = str(ts[-1])
            prediction = float(self.model.predict(counts.reshape(1, -1))[0])
            return {"status": "SUCCESS", "prediction_value": prediction, "latest_input_timestamp": latest_time, "error": None}
        except Exception as e:
            return {"status": "FAILED", "prediction_value": None, "latest_input_timestamp": None, "error": str(e)}
