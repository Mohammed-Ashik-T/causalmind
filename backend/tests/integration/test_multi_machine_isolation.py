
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


def test_multiple_machine_runs_have_independent_inference_engines():
    app = FastAPI()
    app.include_router(router)

    engine_a = create_inference_engine(
        machine_id="machine-A",
        run_id="run-001",
    )
    engine_b = create_inference_engine(
        machine_id="machine-B",
        run_id="run-001",
    )
    engine_a_second_run = create_inference_engine(
        machine_id="machine-A",
        run_id="run-002",
    )

    register_inference_engine(app, engine_a)
    register_inference_engine(app, engine_b)
    register_inference_engine(app, engine_a_second_run)

    # Every machine/run must own a separate engine and lifecycle.
    assert engine_a is not engine_b
    assert engine_a is not engine_a_second_run

    assert engine_a.alert_lifecycle is not engine_b.alert_lifecycle
    assert engine_a.alert_lifecycle is not engine_a_second_run.alert_lifecycle
    assert engine_b.alert_lifecycle is not engine_a_second_run.alert_lifecycle

    # Activate only machine A, run 001.
    for timestamp in range(7):
        update = engine_a.alert_lifecycle.update(
            timestamp=float(timestamp),
            score=0.99,
        )

    assert update.alert_active is True

    # Other machine/run lifecycles must remain unaffected.
    machine_b_update = engine_b.alert_lifecycle.update(
        timestamp=0.0,
        score=0.10,
    )
    second_run_update = engine_a_second_run.alert_lifecycle.update(
        timestamp=0.0,
        score=0.10,
    )

    assert machine_b_update.alert_active is False
    assert second_run_update.alert_active is False

    # Verify that API requests resolve to the correct engine.
    with TestClient(app) as client:
        observations = build_observation_window()

        response_a = client.post(
            "/api/v1/machines/machine-A/runs/run-001/infer",
            json={"observations": observations},
        )
        response_b = client.post(
            "/api/v1/machines/machine-B/runs/run-001/infer",
            json={"observations": observations},
        )
        response_a_second_run = client.post(
            "/api/v1/machines/machine-A/runs/run-002/infer",
            json={"observations": observations},
        )

    assert response_a.status_code == 200
    assert response_b.status_code == 200
    assert response_a_second_run.status_code == 200

    assert response_a.json()["report"]["machine_id"] == "machine-A"
    assert response_a.json()["report"]["run_id"] == "run-001"

    assert response_b.json()["report"]["machine_id"] == "machine-B"
    assert response_b.json()["report"]["run_id"] == "run-001"

    assert response_a_second_run.json()["report"]["machine_id"] == "machine-A"
    assert response_a_second_run.json()["report"]["run_id"] == "run-002"
