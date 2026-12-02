
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from causalmind.causal.hypotheses import FailureHypothesis
from causalmind.causal.investigation import FailureInvestigationEngine
from causalmind.evaluation.alert_lifecycle import (
    AlertLifecycle,
    AlertState,
)


def make_observations(
    *,
    degradation: bool = True,
) -> pd.DataFrame:
    """Create deterministic observations for investigation tests."""

    count = 60
    time = np.arange(count, dtype=float)

    if degradation:
        bearing_health = 1.0 - 0.004 * time
        vibration = 1.5 + 0.04 * time
        temperature = 55.0 + 0.10 * time
    else:
        bearing_health = np.ones(count)
        vibration = np.full(count, 1.5)
        temperature = np.full(count, 55.0)

    return pd.DataFrame(
        {
            "time_seconds": time,
            "temperature_c": temperature,
            "vibration_mm_s": vibration,
            "motor_current_a": np.full(count, 12.0),
            "operating_load": np.full(count, 0.65),
            "lubrication_quality": np.ones(count),
            "cooling_effectiveness": np.ones(count),
            "bearing_health": bearing_health,
        }
    )


def make_alert_update(
    *,
    active: bool = True,
    recovery_pending: bool = False,
):
    lifecycle = AlertLifecycle()

    # Satisfy the default 5-of-7 activation policy.
    scores = [0.90, 0.90, 0.90, 0.90, 0.90, 0.20, 0.20]

    update = None

    for timestamp, score in enumerate(scores):
        update = lifecycle.update(
            timestamp=float(timestamp),
            score=score,
        )

    assert update is not None

    if recovery_pending:
        return lifecycle.update(
            timestamp=7.0,
            score=0.20,
        )

    if not active:
        # Complete recovery using five consecutive low scores.
        for timestamp in range(8, 12):
            update = lifecycle.update(
                timestamp=float(timestamp),
                score=0.20,
            )

        return lifecycle.update(
            timestamp=12.0,
            score=0.20,
        )

    return update


def test_active_alert_produces_investigation_report():
    engine = FailureInvestigationEngine()

    report = engine.investigate(
        make_observations(),
        machine_id="MOTOR-001",
        run_id="RUN-001",
        alert_update=make_alert_update(),
        anomaly_detected=True,
    )

    assert report.machine_id == "MOTOR-001"
    assert report.run_id == "RUN-001"
    assert report.alert_state == AlertState.ACTIVE
    assert report.alert_active is True
    assert report.anomaly_detected is True
    assert report.failure_risk_score == 0.20
    assert report.hypotheses
    assert report.leading_hypothesis == FailureHypothesis.BEARING_DEGRADATION
    assert report.leading_evidence_score is not None
    assert report.leading_evidence_score > 0
    assert report.investigation_summary


def test_recovery_pending_state_is_preserved():
    engine = FailureInvestigationEngine()

    report = engine.investigate(
        make_observations(),
        machine_id="MOTOR-002",
        run_id="RUN-002",
        alert_update=make_alert_update(recovery_pending=True),
        anomaly_detected=True,
    )

    assert report.alert_state == AlertState.RECOVERY_PENDING
    assert report.alert_active is True
    assert report.recovery_started_at == 7.0
    assert report.recovery_observations == 1


def test_normal_alert_without_anomaly_is_preserved():
    engine = FailureInvestigationEngine()

    report = engine.investigate(
        make_observations(degradation=False),
        machine_id="MOTOR-003",
        run_id="RUN-003",
        alert_update=make_alert_update(active=False),
        anomaly_detected=False,
    )

    assert report.alert_state == AlertState.NORMAL
    assert report.alert_active is False
    assert report.anomaly_detected is False
    assert report.leading_hypothesis is None
    assert report.leading_evidence_score is None


def test_missing_anomaly_status_is_supported():
    engine = FailureInvestigationEngine()

    report = engine.investigate(
        make_observations(),
        machine_id="MOTOR-004",
        run_id="RUN-004",
        alert_update=make_alert_update(),
    )

    assert report.anomaly_detected is None
    assert "not supplied" in report.investigation_summary


def test_report_contains_limitations():
    engine = FailureInvestigationEngine()

    report = engine.investigate(
        make_observations(),
        machine_id="MOTOR-005",
        run_id="RUN-005",
        alert_update=make_alert_update(),
    )

    assert report.limitations
    assert any(
        "not been validated against industrial machine data" in item
        for item in report.limitations
    )


@pytest.mark.parametrize(
    ("machine_id", "run_id"),
    [
        ("", "RUN-001"),
        ("MOTOR-001", ""),
        ("   ", "RUN-001"),
        ("MOTOR-001", "   "),
    ],
)
def test_empty_identifiers_are_rejected(machine_id, run_id):
    engine = FailureInvestigationEngine()

    with pytest.raises(ValueError):
        engine.investigate(
            make_observations(),
            machine_id=machine_id,
            run_id=run_id,
            alert_update=make_alert_update(),
        )


def test_invalid_alert_update_is_rejected():
    engine = FailureInvestigationEngine()

    with pytest.raises(TypeError, match="AlertUpdate"):
        engine.investigate(
            make_observations(),
            machine_id="MOTOR-006",
            run_id="RUN-006",
            alert_update=None,
        )


def test_invalid_anomaly_status_is_rejected():
    engine = FailureInvestigationEngine()

    with pytest.raises(TypeError, match="anomaly_detected"):
        engine.investigate(
            make_observations(),
            machine_id="MOTOR-007",
            run_id="RUN-007",
            alert_update=make_alert_update(),
            anomaly_detected=1,
        )


def test_report_score_matches_alert_update():
    engine = FailureInvestigationEngine()
    alert_update = make_alert_update()

    report = engine.investigate(
        make_observations(),
        machine_id="MOTOR-008",
        run_id="RUN-008",
        alert_update=alert_update,
    )

    assert report.failure_risk_score == alert_update.score
    assert report.timestamp == alert_update.timestamp
    assert report.latest_alert_transition == alert_update.transition


def test_zero_evidence_does_not_produce_leading_hypothesis():
    engine = FailureInvestigationEngine()

    report = engine.investigate(
        make_observations(degradation=False),
        machine_id="MOTOR-009",
        run_id="RUN-009",
        alert_update=make_alert_update(),
    )

    assert report.leading_hypothesis is None
    assert report.leading_evidence_score is None
    assert "No failure hypothesis" in report.investigation_summary
