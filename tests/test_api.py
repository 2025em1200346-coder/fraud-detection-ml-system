"""Integration tests for FastAPI /health, /predict, validation errors, and fallback logic."""

from fastapi.testclient import TestClient

from serving.app import app


def _sample_tx(amount: float = 42.5) -> dict:
    payload = {"transaction_id": "test_tx_9001", "Time": 72000.0, "Amount": amount}
    for i in range(1, 29):
        payload[f"V{i}"] = 0.05 * ((i % 5) - 2)
    return payload


def test_health_endpoint_returns_healthy() -> None:
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "healthy"
        assert body["model_loaded"] is True
        assert body["optimal_threshold"] is not None


def test_predict_valid_and_extreme_outlier() -> None:
    with TestClient(app) as client:
        for amount in [42.5, 250000.0]:
            resp = client.post("/predict", json=_sample_tx(amount=amount))
            assert resp.status_code == 200
            body = resp.json()
            assert 0.0 <= body["fraud_probability"] <= 1.0
            assert body["risk_tier"] in {"LOW", "MEDIUM", "HIGH"}
            assert body["fallback_used"] is False


def test_predict_rejects_malformed_payload_with_422() -> None:
    with TestClient(app) as client:
        bad_payload = _sample_tx()
        del bad_payload["V14"]
        resp = client.post("/predict", json=bad_payload)
        assert resp.status_code == 422


def test_predict_graceful_fallback_when_model_fails() -> None:
    class BrokenModel:
        def predict_proba(self, _x):
            raise RuntimeError("Simulated inference backend failure")

    with TestClient(app) as client:
        original_model = app.state.model
        app.state.model = BrokenModel()
        try:
            resp = client.post("/predict", json=_sample_tx(amount=500.0))
            assert resp.status_code == 200
            body = resp.json()
            assert body["fallback_used"] is True
            assert "RuntimeError" in body["fallback_reason"]
            assert 0.0 <= body["fraud_probability"] <= 1.0
        finally:
            app.state.model = original_model
