from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum


class AlertState(str, Enum):
    NORMAL = "NORMAL"
    ACTIVE = "ACTIVE"
    RECOVERY_PENDING = "RECOVERY_PENDING"


@dataclass(frozen=True, slots=True)
class AlertLifecycleConfig:
    activation_threshold: float = 0.85
    deactivation_threshold: float = 0.85
    activation_window: int = 7
    activation_required: int = 5
    recovery_required: int = 5

    def __post_init__(self) -> None:
        for name, value in (
            ("activation_threshold", self.activation_threshold),
            ("deactivation_threshold", self.deactivation_threshold),
        ):
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise TypeError(f"{name} must be numeric")

            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")

        if self.deactivation_threshold > self.activation_threshold:
            raise ValueError(
                "deactivation_threshold cannot exceed activation_threshold"
            )

        for name, value in (
            ("activation_window", self.activation_window),
            ("activation_required", self.activation_required),
            ("recovery_required", self.recovery_required),
        ):
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer")

            if value < 1:
                raise ValueError(f"{name} must be >= 1")

        if self.activation_required > self.activation_window:
            raise ValueError(
                "activation_required cannot exceed activation_window"
            )


@dataclass(frozen=True, slots=True)
class AlertTransition:
    timestamp: float
    from_state: AlertState
    to_state: AlertState
    score: float
    reason: str


@dataclass(frozen=True, slots=True)
class AlertUpdate:
    timestamp: float
    score: float
    state: AlertState
    alert_active: bool
    transition: AlertTransition | None
    active_since: float | None
    recovery_started_at: float | None
    recovery_observations: int


class AlertLifecycle:
    """
    Stateful alert lifecycle for sequential model risk scores.

    Activation:
        At least activation_required scores must meet or exceed
        activation_threshold within activation_window observations.

    Recovery:
        An active alert enters RECOVERY_PENDING when a score is
        strictly below deactivation_threshold.

        The alert returns to ACTIVE if a score reaches or exceeds
        deactivation_threshold before recovery completes.

        The alert clears after recovery_required consecutive
        below-threshold observations.

    One instance should be maintained per monitored machine/run.
    """

    def __init__(
        self,
        config: AlertLifecycleConfig | None = None,
    ) -> None:
        self.config = config or AlertLifecycleConfig()

        self._state = AlertState.NORMAL
        self._activation_history: deque[bool] = deque(
            maxlen=self.config.activation_window
        )

        self._last_timestamp: float | None = None
        self._active_since: float | None = None
        self._recovery_started_at: float | None = None
        self._recovery_observations = 0

        self._transitions: list[AlertTransition] = []

    @property
    def state(self) -> AlertState:
        return self._state

    @property
    def alert_active(self) -> bool:
        return self._state != AlertState.NORMAL

    @property
    def active_since(self) -> float | None:
        return self._active_since

    @property
    def recovery_started_at(self) -> float | None:
        return self._recovery_started_at

    @property
    def recovery_observations(self) -> int:
        return self._recovery_observations

    @property
    def transitions(self) -> tuple[AlertTransition, ...]:
        return tuple(self._transitions)

    def reset(self) -> None:
        """Reset the lifecycle for a new independent machine run."""

        self._state = AlertState.NORMAL
        self._activation_history.clear()
        self._last_timestamp = None
        self._active_since = None
        self._recovery_started_at = None
        self._recovery_observations = 0
        self._transitions.clear()

    def _transition(
        self,
        *,
        timestamp: float,
        score: float,
        new_state: AlertState,
        reason: str,
    ) -> AlertTransition:
        event = AlertTransition(
            timestamp=timestamp,
            from_state=self._state,
            to_state=new_state,
            score=score,
            reason=reason,
        )

        self._state = new_state
        self._transitions.append(event)

        return event

    def update(
        self,
        *,
        timestamp: float,
        score: float,
    ) -> AlertUpdate:
        """
        Process one model score and return the resulting alert state.

        Timestamps must be strictly increasing.
        Scores must be finite values in the range [0, 1].
        """

        if not isinstance(timestamp, (int, float)) or isinstance(timestamp, bool):
            raise TypeError("timestamp must be numeric")

        if not isinstance(score, (int, float)) or isinstance(score, bool):
            raise TypeError("score must be numeric")

        timestamp = float(timestamp)
        score = float(score)

        if not float("-inf") < timestamp < float("inf"):
            raise ValueError("timestamp must be finite")

        if not float("-inf") < score < float("inf"):
            raise ValueError("score must be finite")

        if not 0.0 <= score <= 1.0:
            raise ValueError("score must be between 0 and 1")

        if (
            self._last_timestamp is not None
            and timestamp <= self._last_timestamp
        ):
            raise ValueError(
                "timestamp must be strictly greater than the previous timestamp"
            )

        self._last_timestamp = timestamp
        transition: AlertTransition | None = None

        if self._state == AlertState.NORMAL:
            positive = score >= self.config.activation_threshold
            self._activation_history.append(positive)

            if (
                len(self._activation_history) == self.config.activation_window
                and sum(self._activation_history)
                >= self.config.activation_required
            ):
                transition = self._transition(
                    timestamp=timestamp,
                    score=score,
                    new_state=AlertState.ACTIVE,
                    reason="activation_persistence_satisfied",
                )

                self._active_since = timestamp
                self._activation_history.clear()

        elif self._state == AlertState.ACTIVE:
            if score < self.config.deactivation_threshold:
                transition = self._transition(
                    timestamp=timestamp,
                    score=score,
                    new_state=AlertState.RECOVERY_PENDING,
                    reason="recovery_check_started",
                )

                self._recovery_started_at = timestamp
                self._recovery_observations = 1

                if self._recovery_observations >= self.config.recovery_required:
                    transition = self._complete_recovery(
                        timestamp=timestamp,
                        score=score,
                    )

        elif self._state == AlertState.RECOVERY_PENDING:
            if score >= self.config.deactivation_threshold:
                transition = self._transition(
                    timestamp=timestamp,
                    score=score,
                    new_state=AlertState.ACTIVE,
                    reason="recovery_interrupted",
                )

                self._recovery_started_at = None
                self._recovery_observations = 0
            else:
                self._recovery_observations += 1

                if (
                    self._recovery_observations
                    >= self.config.recovery_required
                ):
                    transition = self._complete_recovery(
                        timestamp=timestamp,
                        score=score,
                    )

        return AlertUpdate(
            timestamp=timestamp,
            score=score,
            state=self._state,
            alert_active=self.alert_active,
            transition=transition,
            active_since=self._active_since,
            recovery_started_at=self._recovery_started_at,
            recovery_observations=self._recovery_observations,
        )

    def _complete_recovery(
        self,
        *,
        timestamp: float,
        score: float,
    ) -> AlertTransition:
        transition = self._transition(
            timestamp=timestamp,
            score=score,
            new_state=AlertState.NORMAL,
            reason="recovery_persistence_satisfied",
        )

        self._active_since = None
        self._recovery_started_at = None
        self._recovery_observations = 0
        self._activation_history.clear()

        return transition