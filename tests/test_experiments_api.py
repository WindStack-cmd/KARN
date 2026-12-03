"""Tests for the read-only /api/experiments/summary endpoint and demo isolation."""
from __future__ import annotations

from fastapi.testclient import TestClient

from ml import main as ml_main


EXPECTED_KEYS = {
    "current_reference",
    "forecast_v2",
    "onset_forecast",
    "onset_circularity_audit",
    "nowcast_event_eval",
    "solexs_goes_calibration",
}


def test_experiments_summary_live_artifacts():
    client = TestClient(ml_main.app)
    resp = client.get("/api/experiments/summary")
    assert resp.status_code == 200
    body = resp.json()
    assert body["experimental"] is True
    assert body["read_only"] is True
    assert set(body["artifacts"].keys()) == EXPECTED_KEYS
    for key in EXPECTED_KEYS:
        art = body["artifacts"][key]
        assert art["available"] is True
        assert art["reason"] is None
        assert isinstance(art["data"], dict)


def test_experiments_summary_missing_and_corrupt_files_graceful(tmp_path, monkeypatch):
    bad_file = tmp_path / "forecast_v2.json"
    bad_file.write_text("{not valid json", encoding="utf-8")
    monkeypatch.setattr(ml_main, "EXPERIMENTS_DIR", tmp_path)

    client = TestClient(ml_main.app)
    resp = client.get("/api/experiments/summary")
    assert resp.status_code == 200
    body = resp.json()
    assert body["artifacts"]["forecast_v2"]["available"] is False
    assert "Unable to parse" in body["artifacts"]["forecast_v2"]["reason"]

    for key in EXPECTED_KEYS - {"forecast_v2"}:
        assert body["artifacts"][key]["available"] is False
        assert "missing" in body["artifacts"][key]["reason"].lower()
        assert body["artifacts"][key]["data"] is None


def test_default_forecast_status_unchanged_by_experiments():
    client = TestClient(ml_main.app)
    resp = client.get("/api/forecast/status")
    assert resp.status_code == 200
    assert "forecast_v2" not in resp.text


def test_model_prediction_exposes_quiet_causal_state():
    client = TestClient(ml_main.app)
    resp = client.get("/api/model/prediction")
    assert resp.status_code == 200
    body = resp.json()
    causal = body["causal_detector_at_latest"]
    assert causal["master_state"] == "NORMAL"
    assert causal["solexs_state"] == "NORMAL"
    assert causal["historical_source_label"] == 0
    assert causal["solexs_flux"] == 8.0
