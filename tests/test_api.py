"""Integration tests for SentinelGuard FastAPI scoring endpoints."""

from fastapi.testclient import TestClient

from api.main import create_app
from services.inference_service import ArtifactBundle
from utils.sample_data import SCENARIO_PRESETS


def test_api_health_and_single_predict_with_shap(artifact_bundle: ArtifactBundle) -> None:
    """Health endpoint and /v1/predict return valid scoring and SHAP explanations."""
    app = create_app(bundle=artifact_bundle)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        h_data = health.json()
        assert h_data["status"] == "ok"
        assert h_data["ml_ready"] is True

        high_payload = SCENARIO_PRESETS["High-Risk Pattern ($1,850.50)"]
        resp = client.post(
            "/v1/predict",
            json={"transaction": high_payload, "include_explanation": True, "top_k": 5, "persist": False},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["risk_level"] == "HIGH RISK"
        assert body["decision"] == "BLOCK"
        assert body["persisted"] is False
        assert "explanation" in body
        assert len(body["explanation"]["top_contributions"]) == 5

        med_payload = SCENARIO_PRESETS["Borderline Anomaly ($420.00)"]
        med_resp = client.post(
            "/v1/predict",
            json={"transaction": med_payload, "include_explanation": False, "persist": False},
        )
        assert med_resp.status_code == 200
        assert med_resp.json()["risk_level"] == "MEDIUM RISK"
        assert med_resp.json()["decision"] == "2FA CHALLENGE"


def test_api_rejects_negative_amount_and_scores_batch_with_drift(artifact_bundle: ArtifactBundle) -> None:
    """Invalid single inputs return 422 and batch endpoint isolates dirty rows alongside PSI drift."""
    app = create_app(bundle=artifact_bundle)
    with TestClient(app) as client:
        bad = dict(SCENARIO_PRESETS["Custom Transaction"], Amount=-15.0)
        bad_resp = client.post("/v1/predict", json={"transaction": bad})
        assert bad_resp.status_code == 422

        norm = dict(SCENARIO_PRESETS["Typical Normal Purchase ($35.00)"])
        high = dict(SCENARIO_PRESETS["High-Risk Pattern ($1,850.50)"])
        dirty = dict(norm, Amount=-5.0)

        batch_resp = client.post(
            "/v1/predict/batch",
            json={"filename": "api_test.json", "transactions": [norm, high, dirty], "persist": False},
        )
        assert batch_resp.status_code == 200
        data = batch_resp.json()
        assert data["status"] == "PARTIAL"
        assert data["summary"]["total_valid"] == 2
        assert data["summary"]["rejected_records"] == 1
        assert data["drift"]["baseline_available"] is True
        assert len(data["scored_transactions"]) == 2
        assert len(data["rejected_transactions"]) == 1
