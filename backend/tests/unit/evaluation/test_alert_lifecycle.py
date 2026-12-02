
from __future__ import annotations

import pytest

from causalmind.evaluation.alert_lifecycle import (
    AlertLifecycle,
    AlertLifecycleConfig,
    AlertState,
)


def activate(lifecycle: AlertLifecycle, start: int = 0) -> None:
    """Generate seven observations with five positive scores."""

    scores = [0.90, 0.90, 0.90, 0.90, 0.90, 0.50, 0.50]

    for offset, score in enumerate(scores):
        lifecycle.update(
            timestamp=start + offset,
            score=score,
        )

    assert lifecycle.state == AlertState.ACTIVE


def test_alert_activates_after_five_of_seven_observations():
    lifecycle = AlertLifecycle()

    scores = [0.90, 0.90, 0.50, 0.90, 0.50, 0.90, 0.90]

    for timestamp, score in enumerate(scores):
        result = lifecycle.update(
            timestamp=timestamp,
            score=score,
        )

    assert result.state == AlertState.ACTIVE
    assert result.alert_active is True
    assert result.transition is not None
    assert result.transition.reason == "activation_persistence_satisfied"


def test_alert_does_not_activate_with_only_four_positive_observations():
    lifecycle = AlertLifecycle()

    scores = [0.90, 0.90, 0.50, 0.90, 0.50, 0.90, 0.50]

    for timestamp, score in enumerate(scores):
        result = lifecycle.update(
            timestamp=timestamp,
            score=score,
        )

    assert result.state == AlertState.NORMAL
    assert result.alert_active is False
    assert result.transition is None


def test_alert_enters_recovery_pending_after_first_low_score():
    lifecycle = AlertLifecycle()
    activate(lifecycle)

    result = lifecycle.update(timestamp=7, score=0.50)

    assert result.state == AlertState.RECOVERY_PENDING
    assert result.alert_active is True
    assert result.recovery_observations == 1
    assert result.recovery_started_at == 7
    assert result.transition is not None
    assert result.transition.reason == "recovery_check_started"


def test_alert_recovers_after_five_consecutive_low_scores():
    lifecycle = AlertLifecycle()
    activate(lifecycle)

    results = []

    for timestamp in range(7, 12):
        results.append(
            lifecycle.update(
                timestamp=timestamp,
                score=0.50,
            )
        )

    result = results[-1]

    assert result.state == AlertState.NORMAL
    assert result.alert_active is False
    assert result.active_since is None
    assert result.recovery_started_at is None
    assert result.recovery_observations == 0
    assert result.transition is not None
    assert result.transition.reason == "recovery_persistence_satisfied"


def test_recovery_is_interrupted_by_score_at_threshold():
    lifecycle = AlertLifecycle()
    activate(lifecycle)

    lifecycle.update(timestamp=7, score=0.50)
    lifecycle.update(timestamp=8, score=0.50)

    result = lifecycle.update(timestamp=9, score=0.85)

    assert result.state == AlertState.ACTIVE
    assert result.alert_active is True
    assert result.recovery_started_at is None
    assert result.recovery_observations == 0
    assert result.transition is not None
    assert result.transition.reason == "recovery_interrupted"


def test_deactivation_threshold_is_configurable():
    config = AlertLifecycleConfig(
        activation_threshold=0.85,
        deactivation_threshold=0.75,
    )

    lifecycle = AlertLifecycle(config)
    activate(lifecycle)

    result = lifecycle.update(timestamp=7, score=0.80)

    assert result.state == AlertState.ACTIVE
    assert result.alert_active is True
    assert result.transition is None

    result = lifecycle.update(timestamp=8, score=0.70)

    assert result.state == AlertState.RECOVERY_PENDING
    assert result.recovery_observations == 1


def test_threshold_equality_counts_as_activation():
    lifecycle = AlertLifecycle()

    for timestamp in range(7):
        result = lifecycle.update(
            timestamp=timestamp,
            score=0.85,
        )

    assert result.state == AlertState.ACTIVE
    assert result.alert_active is True


def test_transition_history_is_preserved():
    lifecycle = AlertLifecycle()
    activate(lifecycle)

    lifecycle.update(timestamp=7, score=0.50)
    lifecycle.update(timestamp=8, score=0.50)

    result = lifecycle.update(timestamp=9, score=0.90)

    transitions = lifecycle.transitions

    assert len(transitions) == 3
    assert transitions[0].from_state == AlertState.NORMAL
    assert transitions[0].to_state == AlertState.ACTIVE
    assert transitions[1].to_state == AlertState.RECOVERY_PENDING
    assert transitions[2].to_state == AlertState.ACTIVE
    assert result.transition == transitions[-1]


def test_timestamp_must_be_strictly_increasing():
    lifecycle = AlertLifecycle()

    lifecycle.update(timestamp=1, score=0.90)

    with pytest.raises(ValueError, match="strictly greater"):
        lifecycle.update(timestamp=1, score=0.90)


@pytest.mark.parametrize(
    "score",
    [-0.01, 1.01, float("nan"), float("inf"), float("-inf")],
)
def test_invalid_scores_are_rejected(score):
    lifecycle = AlertLifecycle()

    with pytest.raises(ValueError):
        lifecycle.update(timestamp=0, score=score)


def test_reset_clears_state_and_history():
    lifecycle = AlertLifecycle()
    activate(lifecycle)

    assert lifecycle.state == AlertState.ACTIVE
    assert len(lifecycle.transitions) == 1

    lifecycle.reset()

    assert lifecycle.state == AlertState.NORMAL
    assert lifecycle.alert_active is False
    assert lifecycle.active_since is None
    assert lifecycle.recovery_started_at is None
    assert lifecycle.recovery_observations == 0
    assert lifecycle.transitions == ()

    result = lifecycle.update(timestamp=0, score=0.90)

    assert result.state == AlertState.NORMAL


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError):
        AlertLifecycleConfig(
            activation_threshold=0.70,
            deactivation_threshold=0.80,
        )

    with pytest.raises(ValueError):
        AlertLifecycleConfig(
            activation_window=5,
            activation_required=6,
        )

    with pytest.raises(ValueError):
        AlertLifecycleConfig(recovery_required=0)

    with pytest.raises(TypeError):
        AlertLifecycleConfig(activation_window=2.5)
