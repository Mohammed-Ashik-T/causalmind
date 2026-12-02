
from __future__ import annotations

from enum import Enum
from typing import Any

from fastapi.encoders import jsonable_encoder
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from causalmind.db.models import (
    AlertEvent,
    InferenceRecord,
    InferenceRun,
    Machine,
)
from causalmind.inference import MachineInferenceResult


def _enum_value(value: Any) -> Any:
    """Convert enum values to their JSON/database representation."""

    if isinstance(value, Enum):
        return value.value

    return value


def _hypothesis_fields(report: Any) -> tuple[str | None, float | None]:
    """Extract the leading hypothesis name and its heuristic score."""

    hypothesis = getattr(report, "leading_hypothesis", None)

    if hypothesis is None:
        return None, None

    if hasattr(hypothesis, "failure_mode"):
        name = _enum_value(hypothesis.failure_mode)
        score = getattr(hypothesis, "evidence_score", None)
    else:
        name = _enum_value(hypothesis)
        score = getattr(
            report,
            "leading_hypothesis_score",
            getattr(report, "leading_evidence_score", None),
        )

    return (
        str(name) if name is not None else None,
        float(score) if score is not None else None,
    )


class InferencePersistenceService:
    """Persist inference outputs and alert lifecycle transitions.

    The caller owns the outer database transaction and must commit
    after persistence succeeds.
    """

    def persist(
        self,
        session: Session,
        *,
        machine_id: str,
        run_id: str,
        result: MachineInferenceResult,
    ) -> InferenceRecord:
        report = result.report

        timestamp = float(report.timestamp)
        alert_state = str(_enum_value(report.alert_state))
        #transition = _enum_value(report.transition)
        transition = _enum_value(report.latest_alert_transition)
        transition_reason = (
            getattr(transition, "reason", None)
            if transition is not None
            else None
        )

        leading_hypothesis, leading_score = _hypothesis_fields(report)

        with session.begin_nested():
            # Ensure the machine exists. ON CONFLICT makes registration
            # safe when multiple requests initialize the same machine.
            session.execute(
                insert(Machine)
                .values(machine_id=machine_id)
                .on_conflict_do_nothing(
                    index_elements=["machine_id"]
                )
            )

            # Create or retrieve the machine-specific inference run.
            session.execute(
                insert(InferenceRun)
                .values(
                    machine_id=machine_id,
                    external_run_id=run_id,
                )
                .on_conflict_do_nothing(
                    index_elements=[
                        "machine_id",
                        "external_run_id",
                    ]
                )
            )

            inference_run = session.scalar(
                select(InferenceRun).where(
                    InferenceRun.machine_id == machine_id,
                    InferenceRun.external_run_id == run_id,
                )
            )

            if inference_run is None:
                raise RuntimeError(
                    "Inference run could not be registered."
                )

            # Find the previous state before inserting this record.
            previous_state = session.scalar(
                select(InferenceRecord.alert_state)
                .where(
                    InferenceRecord.inference_run_id
                    == inference_run.id,
                    InferenceRecord.timestamp < timestamp,
                )
                .order_by(InferenceRecord.timestamp.desc())
                .limit(1)
            )

            investigation_summary = getattr(
                report,
                "summary",
                getattr(report, "investigation_summary", ""),
            )

            record = InferenceRecord(
                inference_run_id=inference_run.id,
                timestamp=timestamp,
                failure_risk_score=float(
                    report.failure_risk_score
                ),
                anomaly_score=float(result.anomaly_score),
                anomaly_detected=bool(result.anomaly_detected),
                detector_name=str(result.detector_name),
                alert_state=alert_state,
                alert_active=bool(report.alert_active),
                active_since=report.active_since,
                recovery_started_at=report.recovery_started_at,
                recovery_observations=int(
                    report.recovery_observations
                ),
                #transition=(
                    #str(transition)
                    #if transition is not None
                    #else None
                #),
                transition=transition_reason,
                leading_hypothesis=leading_hypothesis,
                leading_evidence_score=leading_score,
                investigation_summary=str(
                    investigation_summary
                ),
                investigation_report=jsonable_encoder(report),
            )

            session.add(record)
            session.flush()

            # An event represents a state transition, not every
            # observation while an alert remains active.
            if transition is not None:
                session.add(
                    AlertEvent(
                        inference_run_id=inference_run.id,
                        timestamp=timestamp,
                        from_state=previous_state,
                        to_state=alert_state,
                        score=float(report.failure_risk_score),
                        #reason=str(transition),
                        reason=transition_reason or "state_transition",
                    )
                )

            session.flush()

        return record
