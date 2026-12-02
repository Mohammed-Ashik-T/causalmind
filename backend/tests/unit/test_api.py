
import json
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

import causalmind.api as api_module
from causalmind.api import register_inference_engine, router
from causalmind.db.models import AlertEvent, InferenceRecord, InferenceRun
from causalmind.db.session import get_db


def create_test_app() -> FastAPI:
    app = FastAPI()
    app.include_router(router)
    return app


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


class FakeInferenceEngine:
    def __init__(self, machine_id: str, run_id: str) -> None:
        self.machine_id = machine_id
        self.run_id = run_id
        self.called = False

    def process(self, observations):
        self.called = True

        return {
            "machine_id": self.machine_id,
            "run_id": self.run_id,
            "failure_risk_score": 0.91,
            "anomaly_detected": True,
            "alert_active": True,
        }


class FakeQuery:
    def __init__(self, items: list) -> None:
        self.items = items

    def filter(self, *args, **kwargs):
        return self

    def order_by(self, *args, **kwargs):
        return self

    def limit(self, value: int):
        self.items = self.items[:value]
        return self

    def first(self):
        return self.items[0] if self.items else None

    def all(self):
        return self.items


class FakeDBSession:
    def __init__(self) -> None:
        self.committed = False
        self.rolled_back = False

        self.persisted_run = None
        self.inference_records = []
        self.alert_events = []

    def query(self, model):
        if model is InferenceRun:
            return FakeQuery(
                [self.persisted_run]
                if self.persisted_run is not None
                else []
            )

        if model is InferenceRecord:
            return FakeQuery(self.inference_records)

        if model is AlertEvent:
            return FakeQuery(self.alert_events)

        raise AssertionError(f"Unexpected query model: {model}")

    def commit(self) -> None:
        self.committed = True

    def rollback(self) -> None:
        self.rolled_back = True



def configure_unit_test_dependencies(
    app: FastAPI,
    monkeypatch=None,
) -> FakeDBSession:
    """Replace database access and persistence for API unit tests."""

    fake_db = FakeDBSession()

    app.dependency_overrides[get_db] = lambda: fake_db

    if monkeypatch is not None:
        monkeypatch.setattr(
            api_module.persistence_service,
            "persist",
            lambda **kwargs: None,
        )

    return fake_db



def configure_persisted_run(fake_db: FakeDBSession) -> None:
    fake_db.persisted_run = SimpleNamespace(
        id="persisted-run-id",
        machine_id="machine-001",
        external_run_id="run-001",
    )


def test_infer_returns_404_for_unregistered_engine():
    app = create_test_app()
    client = TestClient(app)

    response = client.post(
        "/api/v1/machines/machine-001/runs/run-001/infer",
        json={
            "observations": [
                {
                    "temperature_c": 70.0,
                    "vibration_mm_s": 3.2,
                }
            ]
        },
    )

    assert response.status_code == 404


def test_infer_returns_result_for_registered_engine(monkeypatch):
    app = create_test_app()
    fake_db = configure_unit_test_dependencies(app, monkeypatch)

    client = TestClient(app)

    engine = FakeInferenceEngine(
        machine_id="machine-001",
        run_id="run-001",
    )

    register_inference_engine(app, engine)

    response = client.post(
        "/api/v1/machines/machine-001/runs/run-001/infer",
        json={"observations": build_observation_window()},
    )

    assert response.status_code == 200
    assert engine.called is True
    assert fake_db.committed is True
    assert fake_db.rolled_back is False

    body = response.json()

    assert body["machine_id"] == "machine-001"
    assert body["run_id"] == "run-001"
    assert body["failure_risk_score"] == 0.91
    assert body["anomaly_detected"] is True
    assert body["alert_active"] is True


def test_infer_returns_422_for_empty_observations():
    app = create_test_app()
    client = TestClient(app)

    response = client.post(
        "/api/v1/machines/machine-001/runs/run-001/infer",
        json={"observations": []},
    )

    assert response.status_code == 422


def test_infer_returns_422_for_insufficient_observations():
    app = create_test_app()
    client = TestClient(app)

    engine = FakeInferenceEngine("machine-001", "run-001")
    register_inference_engine(app, engine)

    response = client.post(
        "/api/v1/machines/machine-001/runs/run-001/infer",
        json={
            "observations": build_observation_window(59),
        },
    )

    assert response.status_code == 422
    assert "At least 60 observations" in response.json()["detail"]
    assert engine.called is False


def test_infer_returns_422_for_missing_sensor_column():
    app = create_test_app()
    client = TestClient(app)

    engine = FakeInferenceEngine("machine-001", "run-001")
    register_inference_engine(app, engine)

    observations = build_observation_window()

    for observation in observations:
        observation.pop("bearing_health")

    response = client.post(
        "/api/v1/machines/machine-001/runs/run-001/infer",
        json={"observations": observations},
    )

    assert response.status_code == 422
    assert "bearing_health" in response.json()["detail"]
    assert engine.called is False


def test_infer_returns_422_for_duplicate_timestamps():
    app = create_test_app()
    client = TestClient(app)

    engine = FakeInferenceEngine("machine-001", "run-001")
    register_inference_engine(app, engine)

    observations = build_observation_window()
    observations[1]["time_seconds"] = observations[0]["time_seconds"]

    response = client.post(
        "/api/v1/machines/machine-001/runs/run-001/infer",
        json={"observations": observations},
    )

    assert response.status_code == 422
    assert "Duplicate timestamps" in response.json()["detail"]
    assert engine.called is False


def test_infer_returns_422_for_non_finite_sensor_value():
    app = create_test_app()
    client = TestClient(app)

    engine = FakeInferenceEngine("machine-001", "run-001")
    register_inference_engine(app, engine)

    observations = build_observation_window()
    observations[10]["temperature_c"] = float("inf")

    response = client.post(
        "/api/v1/machines/machine-001/runs/run-001/infer",
        content=json.dumps({"observations": observations}),
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 422
    assert "non-finite" in response.json()["detail"]
    assert engine.called is False


def test_history_returns_persisted_records():
    app = create_test_app()
    fake_db = configure_unit_test_dependencies(app, monkeypatch=None)
    configure_persisted_run(fake_db)

    # Descending order simulates the database query.
    fake_db.inference_records = [
        {
            "timestamp": 120.0,
            "failure_risk_score": 0.91,
            "anomaly_detected": True,
            "alert_active": True,
        },
        {
            "timestamp": 119.0,
            "failure_risk_score": 0.82,
            "anomaly_detected": False,
            "alert_active": False,
        },
    ]

    client = TestClient(app)

    response = client.get(
        "/api/v1/machines/machine-001/runs/run-001/history"
    )

    assert response.status_code == 200

    body = response.json()

    assert body["machine_id"] == "machine-001"
    assert body["run_id"] == "run-001"
    assert len(body["records"]) == 2

    # API returns chronological order.
    assert body["records"][0]["timestamp"] == 119.0
    assert body["records"][1]["timestamp"] == 120.0


def test_alert_history_returns_persisted_events():
    app = create_test_app()
    fake_db = configure_unit_test_dependencies(app, monkeypatch=None)
    configure_persisted_run(fake_db)

    fake_db.alert_events = [
        {
            "timestamp": 120.0,
            "from_state": "NORMAL",
            "to_state": "ACTIVE",
            "score": 0.91,
            "reason": "Alert activated",
        },
    ]

    client = TestClient(app)

    response = client.get(
        "/api/v1/machines/machine-001/runs/run-001/alerts"
    )

    assert response.status_code == 200

    body = response.json()

    assert body["machine_id"] == "machine-001"
    assert body["run_id"] == "run-001"
    assert len(body["events"]) == 1
    assert body["events"][0]["to_state"] == "ACTIVE"
    assert body["events"][0]["score"] == 0.91


def test_history_returns_404_when_run_not_persisted():
    app = create_test_app()
    configure_unit_test_dependencies(app, monkeypatch=None)

    client = TestClient(app)

    response = client.get(
        "/api/v1/machines/machine-001/runs/run-001/history"
    )

    assert response.status_code == 404
    assert "No persisted run found" in response.json()["detail"]


def test_history_rejects_invalid_limit():
    app = create_test_app()
    client = TestClient(app)

    response = client.get(
        "/api/v1/machines/machine-001/runs/run-001/history?limit=0"
    )

    assert response.status_code == 422
