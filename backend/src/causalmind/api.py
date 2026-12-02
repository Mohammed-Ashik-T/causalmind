
from __future__ import annotations

import logging
import math
from typing import Any

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from causalmind.db.models import (
    AlertEvent,
    InferenceRecord,
    InferenceRun,
    Machine,
)
from causalmind.db.persistence import InferencePersistenceService
from causalmind.db.session import get_db
from causalmind.features import create_features
from causalmind.features.config import FeatureConfig
from causalmind.features.engineering import SENSOR_COLUMNS
from causalmind.inference import MachineInferenceEngine


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1",
    tags=["Machine Inference"],
)

MIN_OBSERVATIONS = FeatureConfig().maximum_window
REQUIRED_COLUMNS = ("time_seconds", *SENSOR_COLUMNS)

persistence_service = InferencePersistenceService()


class ObservationWindowRequest(BaseModel):
    observations: list[dict[str, float]] = Field(
        min_length=1,
        description=(
            "Chronologically ordered raw sensor observations. "
            f"At least {MIN_OBSERVATIONS} observations are required."
        ),
    )


def _get_registry(
    request: Request,
) -> dict[tuple[str, str], MachineInferenceEngine]:
    registry = getattr(
        request.app.state,
        "inference_engines",
        None,
    )

    if registry is None:
        registry = {}
        request.app.state.inference_engines = registry

    return registry


def register_inference_engine(
    app: Any,
    engine: MachineInferenceEngine,
) -> None:
    """Register an independent engine for one machine/run."""

    registry = getattr(app.state, "inference_engines", None)

    if registry is None:
        registry = {}
        app.state.inference_engines = registry

    key = (engine.machine_id, engine.run_id)

    if key in registry:
        raise ValueError(
            f"Inference engine already registered for {key}."
        )

    registry[key] = engine


def _validate_observations(
    observations: list[dict[str, float]],
) -> pd.DataFrame:
    if len(observations) < MIN_OBSERVATIONS:
        raise ValueError(
            f"At least {MIN_OBSERVATIONS} observations are required; "
            f"received {len(observations)}."
        )

    dataframe = pd.DataFrame(observations)

    missing_columns = sorted(
        set(REQUIRED_COLUMNS) - set(dataframe.columns)
    )

    if missing_columns:
        raise ValueError(
            "Missing required observation columns: "
            + ", ".join(missing_columns)
        )

    for column in REQUIRED_COLUMNS:
        values = pd.to_numeric(
            dataframe[column],
            errors="coerce",
        )

        if values.isna().any():
            raise ValueError(
                f"Column '{column}' contains missing or invalid values."
            )

        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError(
                f"Column '{column}' contains non-finite values."
            )

        dataframe[column] = values.astype(float)

    timestamps = dataframe["time_seconds"]

    if timestamps.duplicated().any():
        raise ValueError("Duplicate timestamps are not allowed.")

    if not timestamps.is_monotonic_increasing:
        raise ValueError("Timestamps must be strictly increasing.")

    return dataframe


def _get_persisted_machine(
    db: Session,
    machine_id: str,
) -> Machine:
    machine = (
        db.query(Machine)
        .filter(Machine.machine_id == machine_id)
        .first()
    )

    if machine is None:
        raise HTTPException(
            status_code=404,
            detail=f"No persisted machine found with ID '{machine_id}'.",
        )

    return machine


def _get_persisted_run(
    db: Session,
    machine_id: str,
    run_id: str,
) -> InferenceRun:
    persisted_run = (
        db.query(InferenceRun)
        .filter(
            InferenceRun.machine_id == machine_id,
            InferenceRun.external_run_id == run_id,
        )
        .first()
    )

    if persisted_run is None:
        raise HTTPException(
            status_code=404,
            detail=(
                f"No persisted run found for machine '{machine_id}' "
                f"and run '{run_id}'."
            ),
        )

    return persisted_run


def _latest_record_for_run(
    db: Session,
    inference_run_id: Any,
) -> InferenceRecord | None:
    return (
        db.query(InferenceRecord)
        .filter(
            InferenceRecord.inference_run_id == inference_run_id
        )
        .order_by(InferenceRecord.timestamp.desc())
        .first()
    )


def _record_summary(
    record: InferenceRecord | None,
) -> dict[str, Any] | None:
    """Return compact latest-inference information for fleet views."""

    if record is None:
        return None

    return {
        "timestamp": record.timestamp,
        "failure_risk_score": record.failure_risk_score,
        "anomaly_score": record.anomaly_score,
        "anomaly_detected": record.anomaly_detected,
        "detector_name": record.detector_name,
        "alert_state": record.alert_state,
        "alert_active": record.alert_active,
        "active_since": record.active_since,
        "leading_hypothesis": record.leading_hypothesis,
        "leading_evidence_score": record.leading_evidence_score,
        "investigation_summary": record.investigation_summary,
    }


@router.post(
    "/machines/{machine_id}/runs/{run_id}/infer",
    summary="Investigate the latest machine observation window",
)
def infer_machine(
    machine_id: str,
    run_id: str,
    payload: ObservationWindowRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> dict[str, Any]:

    # 1. Resolve the registered engine.
    registry = _get_registry(request)
    key = (machine_id, run_id)

    engine = registry.get(key)

    if engine is None:
        raise HTTPException(
            status_code=404,
            detail=(
                "No inference engine is registered for "
                f"machine '{machine_id}' and run '{run_id}'."
            ),
        )

    try:
        # 2. Validate raw sensor observations.
        raw_observations = _validate_observations(
            payload.observations
        )

        # 3. Generate model-compatible features.
        engineered_observations = create_features(
            raw_observations
        )

        if engineered_observations.empty:
            raise ValueError(
                "Feature engineering produced no usable observations."
            )

        # 4. Run machine inference and investigation.
        result = engine.process(engineered_observations)

    except (TypeError, ValueError, KeyError) as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    # 5. Persist inference result and alert transition.
    try:
        persistence_service.persist(
            session=db,
            machine_id=machine_id,
            run_id=run_id,
            result=result,
        )

        db.commit()

    except SQLAlchemyError:
        db.rollback()

        logger.exception(
            "Inference persistence failed for machine=%s run=%s",
            machine_id,
            run_id,
        )

        raise HTTPException(
            status_code=500,
            detail="Inference completed, but persistence failed.",
        )

    return jsonable_encoder(result)


@router.get(
    "/machines",
    summary="Discover persisted machines and their latest status",
)
def get_machines(
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Return persisted machines with their latest inference status."""

    machines = (
        db.query(Machine)
        .order_by(Machine.machine_id.asc())
        .all()
    )

    results = []

    for machine in machines:
        latest_run = None
        latest_record = None

        runs = (
            db.query(InferenceRun)
            .filter(InferenceRun.machine_id == machine.machine_id)
            .all()
        )

        for run in runs:
            record = _latest_record_for_run(db, run.id)

            if record is not None:
                if (
                    latest_record is None
                    or record.timestamp > latest_record.timestamp
                ):
                    latest_record = record
                    latest_run = run

        results.append(
            {
                "machine_id": machine.machine_id,
                "created_at": machine.created_at,
                "run_count": len(runs),
                "latest_run_id": (
                    latest_run.external_run_id
                    if latest_run is not None
                    else None
                ),
                "latest_inference": _record_summary(latest_record),
            }
        )

    return {
        "total_machines": len(results),
        "machines": jsonable_encoder(results),
    }


@router.get(
    "/machines/{machine_id}/runs",
    summary="Discover inference runs for a machine",
)
def get_machine_runs(
    machine_id: str,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Return all persisted runs and their latest inference status."""

    machine = _get_persisted_machine(
        db=db,
        machine_id=machine_id,
    )

    runs = (
        db.query(InferenceRun)
        .filter(InferenceRun.machine_id == machine_id)
        .order_by(InferenceRun.created_at.desc())
        .all()
    )

    results = []

    for run in runs:
        latest_record = _latest_record_for_run(db, run.id)

        results.append(
            {
                "run_id": run.external_run_id,
                "created_at": run.created_at,
                "latest_inference": _record_summary(latest_record),
            }
        )

    return {
        "machine_id": machine.machine_id,
        "total_runs": len(results),
        "runs": jsonable_encoder(results),
    }


@router.get(
    "/alerts",
    summary="Get fleet-wide alert transition history",
)
def get_fleet_alerts(
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Return alert transitions across all persisted machines."""

    rows = (
        db.query(
            AlertEvent,
            InferenceRun.machine_id,
            InferenceRun.external_run_id,
        )
        .join(
            InferenceRun,
            AlertEvent.inference_run_id == InferenceRun.id,
        )
        .order_by(AlertEvent.timestamp.desc())
        .limit(limit)
        .all()
    )

    alerts = []

    for event, machine_id, run_id in rows:
        alerts.append(
            {
                "machine_id": machine_id,
                "run_id": run_id,
                "timestamp": event.timestamp,
                "from_state": event.from_state,
                "to_state": event.to_state,
                "score": event.score,
                "reason": event.reason,
                "recorded_at": event.recorded_at,
            }
        )

    return {
        "total_alerts": len(alerts),
        "limit": limit,
        "alerts": jsonable_encoder(alerts),
    }


@router.get(
    "/machines/{machine_id}/runs/{run_id}/history",
    summary="Get persisted machine inference history",
)
def get_inference_history(
    machine_id: str,
    run_id: str,
    limit: int = Query(default=100, ge=1, le=500),
    before_timestamp: float | None = Query(default=None),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Return persisted inference records in chronological order."""

    persisted_run = _get_persisted_run(
        db=db,
        machine_id=machine_id,
        run_id=run_id,
    )

    query = db.query(InferenceRecord).filter(
        InferenceRecord.inference_run_id == persisted_run.id
    )

    if before_timestamp is not None:
        query = query.filter(
            InferenceRecord.timestamp < before_timestamp
        )

    records = (
        query
        .order_by(InferenceRecord.timestamp.desc())
        .limit(limit)
        .all()
    )

    records.reverse()

    return {
        "machine_id": machine_id,
        "run_id": run_id,
        "limit": limit,
        "before_timestamp": before_timestamp,
        "records": jsonable_encoder(records),
    }


@router.get(
    "/machines/{machine_id}/runs/{run_id}/alerts",
    summary="Get persisted alert transition history",
)
def get_alert_history(
    machine_id: str,
    run_id: str,
    limit: int = Query(default=100, ge=1, le=500),
    before_timestamp: float | None = Query(default=None),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Return persisted alert state transitions."""

    persisted_run = _get_persisted_run(
        db=db,
        machine_id=machine_id,
        run_id=run_id,
    )

    query = db.query(AlertEvent).filter(
        AlertEvent.inference_run_id == persisted_run.id
    )

    if before_timestamp is not None:
        query = query.filter(
            AlertEvent.timestamp < before_timestamp
        )

    events = (
        query
        .order_by(AlertEvent.timestamp.desc())
        .limit(limit)
        .all()
    )

    events.reverse()

    return {
        "machine_id": machine_id,
        "run_id": run_id,
        "limit": limit,
        "before_timestamp": before_timestamp,
        "events": jsonable_encoder(events),
    }
