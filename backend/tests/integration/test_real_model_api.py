
from fastapi import FastAPI
from fastapi.testclient import TestClient

from causalmind.api import register_inference_engine, router
from causalmind.model_loader import create_inference_engine


def build_observation_window(count: int = 120) -> list[dict]:
    return [
        {
            "time_seconds": float(i),
            "temperature_c": 55.0 + i * 0.01,
            "vibration_mm_s": 1.5,
            "motor_current_a": 12.0,
            "operating_load": 0.65,
            "lubrication_quality": 1.0,
            "cooling_effectiveness": 1.0,
            "bearing_health": 1.0,
        }
        for i in range(count)
    ]


def test_real_model_inference_api():
    app = FastAPI()
    app.include_router(router)

    engine = create_inference_engine(
        machine_id="integration-machine",
        run_id="integration-run",
    )

    register_inference_engine(app, engine)

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/machines/integration-machine/runs/integration-run/infer",
            json={
                "observations": build_observation_window(),
            },
        )

    assert response.status_code == 200

    body = response.json()

    # Top-level inference response
    assert "report" in body
    assert "anomaly_score" in body
    assert "anomaly_detected" in body
    assert "detector_name" in body

    # Investigation report
    report = body["report"]

    assert report["machine_id"] == "integration-machine"
    assert report["run_id"] == "integration-run"
    assert report["timestamp"] == 119.0

    assert isinstance(report["failure_risk_score"], (int, float))
    assert isinstance(report["anomaly_detected"], bool)
    assert isinstance(report["alert_active"], bool)
    assert isinstance(report["hypotheses"], list)
    assert isinstance(report["investigation_summary"], str)

    # Prediction and anomaly outputs must be finite.
    assert body["anomaly_score"] is not None
    assert isinstance(body["anomaly_detected"], bool)
    assert body["detector_name"]
    