import numpy as np
import pandas as pd

from ml.forecast_inference import (
    FORECAST_FEATURE,
    FORECAST_HORIZON_SECONDS,
    FORECAST_WINDOW_SIZE,
    build_model_input,
    predict_future_count_rate,
    validate_input,
)


def make_observations(level: float = 100.0):
    timestamps = pd.date_range("2026-01-01T00:00:00Z", periods=FORECAST_WINDOW_SIZE, freq="s")
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            FORECAST_FEATURE: np.full(FORECAST_WINDOW_SIZE, level, dtype=np.float64),
            "solexs_rate": np.zeros(FORECAST_WINDOW_SIZE, dtype=np.float64),
            "unrelated_feature": 999,
        }
    )


def test_forecast_contract_uses_only_solexs_flux_and_expected_shape():
    assert FORECAST_FEATURE == "solexs_flux"
    validated = validate_input(make_observations())
    model_input = build_model_input(validated)

    assert FORECAST_HORIZON_SECONDS == 120
    assert list(validated.columns) == ["timestamp", FORECAST_FEATURE]
    assert model_input.shape == (1, FORECAST_WINDOW_SIZE)
    np.testing.assert_array_equal(model_input[0], np.full(FORECAST_WINDOW_SIZE, 100.0, dtype=np.float32))


def test_forecast_prediction_responds_to_counts_level_not_derivative():
    # A constant 100.0 counts/s series has zero derivative (solexs_rate=0).
    # If the model mistakenly read solexs_rate, prediction would be ~intercept (1.59).
    validated = validate_input(make_observations(level=100.0))
    pred = predict_future_count_rate(validated)
    assert 70.0 < pred < 110.0
