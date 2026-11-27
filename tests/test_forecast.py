import datetime
import json
import math
import os

from fastapi.testclient import TestClient

from ml.main import app

client = TestClient(app)


def _valid_observations(count: int = 600) -> list[dict]:
    start = datetime.datetime(2026, 1, 1, 0, 0, 0)
    return [
        {
            "timestamp": (start + datetime.timedelta(seconds=i)).isoformat() + "Z",
            "solexs_flux": 10.0 + i * 0.01,
        }
        for i in range(count)
    ]


def test_health_endpoint():
    response = client.get('/api/health')
    assert response.status_code == 200
    data = response.json()
    assert data['status'] == 'ok'
    assert data['artifacts_available'] is True


def test_forecast_status_available_and_missing_model():
    from ml.forecast_inference import MODEL_PATH

    ok_resp = client.get('/api/forecast/status')
    assert ok_resp.status_code == 200
    assert ok_resp.json()['model_available'] is True
    assert ok_resp.json()['required_observations'] == 600
    assert ok_resp.json()['feature'] == 'solexs_flux'

    temp_path = str(MODEL_PATH) + '.bak'
    os.rename(MODEL_PATH, temp_path)
    try:
        missing_status = client.get('/api/forecast/status')
        assert missing_status.status_code == 200
        assert missing_status.json()['model_available'] is False

        missing_pred = client.post('/api/forecast/prediction', json={"observations": _valid_observations(600)})
        assert missing_pred.status_code == 503
    finally:
        os.rename(temp_path, str(MODEL_PATH))


def test_forecast_prediction_invalid_lengths():
    for count in (0, 599, 601):
        response = client.post('/api/forecast/prediction', json={"observations": _valid_observations(count)})
        assert response.status_code == 422
        assert 'exactly 600' in response.json()['detail']


def test_forecast_prediction_invalid_nan_and_inf():
    rows_none = _valid_observations(600)
    rows_none[5]["solexs_flux"] = None
    resp_none = client.post('/api/forecast/prediction', json={"observations": rows_none})
    assert resp_none.status_code == 422

    rows_nan = _valid_observations(600)
    rows_nan[5]["solexs_flux"] = float("nan")
    resp_nan = client.post(
        '/api/forecast/prediction',
        content=json.dumps({"observations": rows_nan}, allow_nan=True),
        headers={"Content-Type": "application/json"},
    )
    assert resp_nan.status_code == 422

    rows_inf = _valid_observations(600)
    rows_inf[5]["solexs_flux"] = float("inf")
    resp_inf = client.post(
        '/api/forecast/prediction',
        content=json.dumps({"observations": rows_inf}, allow_nan=True),
        headers={"Content-Type": "application/json"},
    )
    assert resp_inf.status_code == 422


def test_forecast_prediction_invalid_timestamps():
    # Duplicate timestamps
    duplicate = _valid_observations(600)
    duplicate[10]["timestamp"] = duplicate[9]["timestamp"]
    resp_dup = client.post('/api/forecast/prediction', json={"observations": duplicate})
    assert resp_dup.status_code == 422
    assert 'strictly increasing' in resp_dup.json()['detail']

    # Decreasing timestamps
    decreasing = _valid_observations(600)
    decreasing[10], decreasing[11] = decreasing[11], decreasing[10]
    resp_dec = client.post('/api/forecast/prediction', json={"observations": decreasing})
    assert resp_dec.status_code == 422
    assert 'strictly increasing' in resp_dec.json()['detail']

    # Timestamp gap > 2s
    start = datetime.datetime(2026, 1, 1, 0, 0, 0)
    gap_rows = [
        {
            "timestamp": (start + datetime.timedelta(seconds=i + (5 if i >= 20 else 0))).isoformat() + "Z",
            "solexs_flux": 10.0,
        }
        for i in range(600)
    ]
    resp_gap = client.post('/api/forecast/prediction', json={"observations": gap_rows})
    assert resp_gap.status_code == 422
    assert 'greater than 2 seconds' in resp_gap.json()['detail']


def test_forecast_prediction_rejects_rate_without_flux():
    observations = [
        {
            "timestamp": f"2023-01-01T00:{i // 60:02d}:{i % 60:02d}Z",
            "solexs_rate": 0.0,
        }
        for i in range(600)
    ]
    response = client.post('/api/forecast/prediction', json={"observations": observations})
    assert response.status_code == 422
    assert 'solexs_flux' in response.json()['detail']


def test_forecast_observations_latest_and_flare_windows():
    latest_resp = client.get('/api/forecast/observations')
    assert latest_resp.status_code == 200
    latest_obs = latest_resp.json()['observations']
    assert len(latest_obs) == 600
    assert set(latest_obs[0]) == {'timestamp', 'solexs_flux'}

    flare_resp = client.get('/api/forecast/observations?window=flare')
    assert flare_resp.status_code == 200
    flare_payload = flare_resp.json()
    assert len(flare_payload['observations']) == 600
    assert max(row['solexs_flux'] for row in flare_payload['observations']) > 500.0


def test_forecast_prediction_matches_input_flux_scale():
    obs_resp = client.get('/api/forecast/observations')
    assert obs_resp.status_code == 200
    observations = obs_resp.json()['observations']
    mean_flux = sum(row['solexs_flux'] for row in observations) / len(observations)

    pred_resp = client.post('/api/forecast/prediction', json={"observations": observations})
    assert pred_resp.status_code == 200
    payload = pred_resp.json()
    pred = payload['prediction']
    assert math.isfinite(pred)
    assert payload['units'] == 'counts/s'
    assert payload['lead_seconds'] == 120
    # Passing the derivative column (solexs_rate) collapsed to ~1.46.
    assert abs(pred - mean_flux) < 5.0
    assert pred > 5.0


def test_forecast_backtest_endpoint():
    resp = client.get('/api/forecast/backtest')
    assert resp.status_code == 200
    data = resp.json()
    assert data['solexs_parquet']['all_dates']['overall']['ridge']['count'] > 0
    assert data['paired_fits_days']['overall']['ridge']['count'] > 0
