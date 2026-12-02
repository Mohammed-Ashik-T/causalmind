
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from causalmind.db.base import Base


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Machine(Base):
    __tablename__ = "machines"

    machine_id: Mapped[str] = mapped_column(
        String(100),
        primary_key=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
    )

    inference_runs: Mapped[list[InferenceRun]] = relationship(
        back_populates="machine",
        cascade="all, delete-orphan",
    )


class InferenceRun(Base):
    __tablename__ = "inference_runs"

    __table_args__ = (
        UniqueConstraint(
            "machine_id",
            "external_run_id",
            name="uq_inference_run_machine_external_id",
        ),
        
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    machine_id: Mapped[str] = mapped_column(
        ForeignKey("machines.machine_id", ondelete="CASCADE"),
        nullable=False,
    )

    external_run_id: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
    )

    machine: Mapped[Machine] = relationship(
        back_populates="inference_runs",
    )

    inference_records: Mapped[list[InferenceRecord]] = relationship(
        back_populates="inference_run",
        cascade="all, delete-orphan",
    )

    alert_events: Mapped[list[AlertEvent]] = relationship(
        back_populates="inference_run",
        cascade="all, delete-orphan",
    )


class InferenceRecord(Base):
    __tablename__ = "inference_records"

    __table_args__ = (
        UniqueConstraint(
            "inference_run_id",
            "timestamp",
            name="uq_inference_record_run_timestamp",
        ),
    
        Index(
            "ix_inference_records_alert_active",
            "alert_active",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    inference_run_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("inference_runs.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Simulator/run elapsed time, not wall-clock time.
    timestamp: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    failure_risk_score: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    anomaly_score: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    anomaly_detected: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
    )

    detector_name: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    alert_state: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
    )

    alert_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
    )

    active_since: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    recovery_started_at: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    recovery_observations: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    transition: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    leading_hypothesis: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )

    leading_evidence_score: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    investigation_summary: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    # Complete investigation report, including nested hypothesis
    # evidence, relationship IDs, explanations, and limitations.
    investigation_report: Mapped[dict] = mapped_column(
        JSONB,
        nullable=False,
    )

    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
    )

    inference_run: Mapped[InferenceRun] = relationship(
        back_populates="inference_records",
    )


class AlertEvent(Base):
    __tablename__ = "alert_events"

    __table_args__ = (
        UniqueConstraint(
            "inference_run_id",
            "timestamp",
            name="uq_alert_event_run_timestamp",
        ),
        
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    inference_run_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("inference_runs.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Run elapsed time at which the lifecycle transition occurred.
    timestamp: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    from_state: Mapped[str | None] = mapped_column(
        String(50),
        nullable=True,
    )

    to_state: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
    )

    score: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    reason: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
    )

    inference_run: Mapped[InferenceRun] = relationship(
        back_populates="alert_events",
    )
