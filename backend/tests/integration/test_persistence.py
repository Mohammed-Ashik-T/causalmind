
from __future__ import annotations

import os
from dataclasses import dataclass
from enum import StrEnum
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, delete, func, select
from sqlalchemy.orm import Session, sessionmaker

from causalmind.db.models import (
    AlertEvent,
    InferenceRecord,
    InferenceRun,
    Machine,
)
from causalmind.db.persistence import InferencePersistenceService
from causalmind.inference import MachineInferenceResult


class TestAlertState(StrEnum):
    NORMAL = "normal"
    ACTIVE = "active"


@dataclass
class FakeInvestigationReport:
    machine_id: str
    run_id: str
    timestamp: float
    failure_risk_score: float
    anomaly_detected: bool
    alert_state: TestAlertState
    alert_active: bool
    active_since: float | None
    recovery_started_at: float | None
    recovery_observations: int
    transition: str | None
    leading_hypothesis: object | None
    summary: str
    hypotheses: tuple
    limitations: tuple


def make_result(
    *,
    machine_id: str,
    run_id: str,
    timestamp: float,
    transition: str | None,
    alert_state: TestAlertState,
    alert_active: bool,
) -> MachineInferenceResult:
    report = FakeInvestigationReport(
        machine_id=machine_id,
        run_id=run_id,
        timestamp=timestamp,
        failure_risk_score=0.91,
        anomaly_detected=True,
        alert_state=alert_state,
        alert_active=alert_active,
        active_since=timestamp if alert_active else None,
        recovery_started_at=None,
        recovery_observations=0,
        transition=transition,
        leading_hypothesis=None,
        summary="Test investigation summary",
        hypotheses=(),
        limitations=("Synthetic integration test.",),
    )

    return MachineInferenceResult(
        report=report,
        anomaly_score=0.82,
        anomaly_detected=True,
        detector_name="test_detector",
    )


@pytest.fixture
def persistence_session():
    database_url = os.getenv("CAUSALMIND_TEST_DATABASE_URL")

    if not database_url:
        pytest.skip(
            "Set CAUSALMIND_TEST_DATABASE_URL to run "
            "PostgreSQL persistence integration tests."
        )

    engine = create_engine(
        database_url,
        pool_pre_ping=True,
    )

    session_factory = sessionmaker(
        bind=engine,
        class_=Session,
        autoflush=False,
        expire_on_commit=False,
    )

    session = session_factory()

    try:
        yield session
    finally:
        session.rollback()
        session.close()
        engine.dispose()


def test_persist_inference_and_alert_transition(
    persistence_session: Session,
):
    service = InferencePersistenceService()

    machine_id = f"test-machine-{uuid4().hex}"
    run_id = f"test-run-{uuid4().hex}"

    try:
        with persistence_session.begin():
            record = service.persist(
                persistence_session,
                machine_id=machine_id,
                run_id=run_id,
                result=make_result(
                    machine_id=machine_id,
                    run_id=run_id,
                    timestamp=100.0,
                    transition="normal_to_active",
                    alert_state=TestAlertState.ACTIVE,
                    alert_active=True,
                ),
            )

            assert record.failure_risk_score == 0.91
            assert record.anomaly_detected is True
            assert record.alert_active is True
            assert record.investigation_report["summary"] == (
                "Test investigation summary"
            )

        with persistence_session.begin():
            run = persistence_session.scalar(
                select(InferenceRun).where(
                    InferenceRun.machine_id == machine_id,
                    InferenceRun.external_run_id == run_id,
                )
            )

            assert run is not None

            record_count = persistence_session.scalar(
                select(func.count())
                .select_from(InferenceRecord)
                .where(
                    InferenceRecord.inference_run_id == run.id
                )
            )

            event_count = persistence_session.scalar(
                select(func.count())
                .select_from(AlertEvent)
                .where(
                    AlertEvent.inference_run_id == run.id
                )
            )

            assert record_count == 1
            assert event_count == 1

    finally:
        persistence_session.rollback()

        persistence_session.execute(
            delete(Machine).where(
                Machine.machine_id == machine_id
            )
        )

        persistence_session.commit()


def test_persist_non_transition_does_not_create_alert_event(
    persistence_session: Session,
):
    service = InferencePersistenceService()

    machine_id = f"test-machine-{uuid4().hex}"
    run_id = f"test-run-{uuid4().hex}"

    try:
        with persistence_session.begin():
            service.persist(
                persistence_session,
                machine_id=machine_id,
                run_id=run_id,
                result=make_result(
                    machine_id=machine_id,
                    run_id=run_id,
                    timestamp=200.0,
                    transition=None,
                    alert_state=TestAlertState.ACTIVE,
                    alert_active=True,
                ),
            )

        with persistence_session.begin():
            run = persistence_session.scalar(
                select(InferenceRun).where(
                    InferenceRun.machine_id == machine_id,
                    InferenceRun.external_run_id == run_id,
                )
            )

            assert run is not None

            event_count = persistence_session.scalar(
                select(func.count())
                .select_from(AlertEvent)
                .where(
                    AlertEvent.inference_run_id == run.id
                )
            )

            assert event_count == 0

    finally:
        persistence_session.rollback()

        persistence_session.execute(
            delete(Machine).where(
                Machine.machine_id == machine_id
            )
        )

        persistence_session.commit()
