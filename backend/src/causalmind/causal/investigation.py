
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from causalmind.causal.hypotheses import (
    FailureHypothesis,
    FailureHypothesisEngine,
    FailureHypothesisResult,
    HypothesisAnalysis,
)
from causalmind.evaluation.alert_lifecycle import (
    AlertState,
    AlertUpdate,
)

if TYPE_CHECKING:
    from causalmind.causal.graph import CausalGraph


@dataclass(frozen=True, slots=True)
class InvestigationReport:
    machine_id: str
    run_id: str

    timestamp: float

    failure_risk_score: float
    anomaly_detected: bool | None

    alert_state: AlertState
    alert_active: bool
    active_since: float | None
    recovery_started_at: float | None
    recovery_observations: int

    latest_alert_transition: object | None

    hypotheses: tuple[FailureHypothesisResult, ...]
    leading_hypothesis: FailureHypothesis | None
    leading_evidence_score: float | None

    investigation_summary: str
    limitations: tuple[str, ...]


class FailureInvestigationEngine:
    """
    Coordinates model risk, anomaly status, alert lifecycle,
    and causal failure hypotheses into one investigation report.

    This component does not:
    - Load or train prediction models.
    - Run anomaly detectors.
    - Maintain alert lifecycle state.
    - Claim that observational evidence proves causation.

    The caller supplies the already-computed model score,
    anomaly result, and latest alert lifecycle update.
    """

    def __init__(
        self,
        hypothesis_engine: FailureHypothesisEngine | None = None,
        graph: CausalGraph | None = None,
    ) -> None:
        if hypothesis_engine is not None and graph is not None:
            raise ValueError(
                "Provide either hypothesis_engine or graph, not both."
            )

        if hypothesis_engine is not None:
            self.hypothesis_engine = hypothesis_engine
        else:
            self.hypothesis_engine = FailureHypothesisEngine(
                graph=graph
            )

    def investigate(
        self,
        observations: pd.DataFrame,
        *,
        machine_id: str,
        run_id: str,
        alert_update: AlertUpdate,
        anomaly_detected: bool | None = None,
    ) -> InvestigationReport:
        self._validate_identifiers(machine_id, run_id)
        self._validate_alert_update(alert_update)

        if anomaly_detected is not None and not isinstance(
            anomaly_detected, bool
        ):
            raise TypeError("anomaly_detected must be bool or None.")

        hypothesis_analysis: HypothesisAnalysis = (
            self.hypothesis_engine.analyze(
                observations,
                failure_risk_score=alert_update.score,
                anomaly_detected=anomaly_detected,
            )
        )

        leading_hypothesis, leading_score = self._select_leading_hypothesis(
            hypothesis_analysis.hypotheses
        )

        summary = self._build_summary(
            alert_update=alert_update,
            anomaly_detected=anomaly_detected,
            leading_hypothesis=leading_hypothesis,
            leading_score=leading_score,
        )

        limitations = (
            "Failure risk is the supplied prediction model score, not a calibrated physical failure probability.",
            "Anomaly status is supplied by the caller and is not independently verified by this engine.",
            "Alert state reflects the supplied sequential alert lifecycle update.",
            "Failure hypotheses are heuristic rankings, not probabilities.",
            "Causal relationships describe the current simulator implementation.",
            "Simulator state indicators are not necessarily physical sensor measurements.",
            "Observational evidence does not establish real-world causation.",
            "The simulator has not been validated against industrial machine data.",
        ) + hypothesis_analysis.limitations

        return InvestigationReport(
            machine_id=machine_id,
            run_id=run_id,
            timestamp=alert_update.timestamp,
            failure_risk_score=alert_update.score,
            anomaly_detected=anomaly_detected,
            alert_state=alert_update.state,
            alert_active=alert_update.alert_active,
            active_since=alert_update.active_since,
            recovery_started_at=alert_update.recovery_started_at,
            recovery_observations=alert_update.recovery_observations,
            latest_alert_transition=alert_update.transition,
            hypotheses=hypothesis_analysis.hypotheses,
            leading_hypothesis=leading_hypothesis,
            leading_evidence_score=leading_score,
            investigation_summary=summary,
            limitations=tuple(dict.fromkeys(limitations)),
        )

    @staticmethod
    def _validate_identifiers(
        machine_id: str,
        run_id: str,
    ) -> None:
        if not isinstance(machine_id, str) or not machine_id.strip():
            raise ValueError("machine_id must be a non-empty string.")

        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be a non-empty string.")

    @staticmethod
    def _validate_alert_update(
        alert_update: AlertUpdate,
    ) -> None:
        if not isinstance(alert_update, AlertUpdate):
            raise TypeError("alert_update must be an AlertUpdate.")

        if not np.isfinite(alert_update.timestamp):
            raise ValueError("Alert timestamp must be finite.")

        if (
            not np.isfinite(alert_update.score)
            or not 0.0 <= alert_update.score <= 1.0
        ):
            raise ValueError("Alert score must be finite and between 0 and 1.")

        if not isinstance(alert_update.state, AlertState):
            raise ValueError("Alert update contains an invalid state.")

        if alert_update.alert_active != (
            alert_update.state != AlertState.NORMAL
        ):
            raise ValueError(
                "alert_active is inconsistent with the alert state."
            )

    @staticmethod
    def _select_leading_hypothesis(
        hypotheses: tuple[FailureHypothesisResult, ...],
    ) -> tuple[FailureHypothesis | None, float | None]:
        if not hypotheses:
            return None, None

        leading = hypotheses[0]

        # A zero score means no net supporting evidence.
        # Do not present an arbitrary tied hypothesis as a diagnosis.
        if leading.evidence_score <= 0:
            return None, None

        return leading.failure_mode, leading.evidence_score

    @staticmethod
    def _build_summary(
        *,
        alert_update: AlertUpdate,
        anomaly_detected: bool | None,
        leading_hypothesis: FailureHypothesis | None,
        leading_score: float | None,
    ) -> str:
        if alert_update.state == AlertState.ACTIVE:
            alert_description = "The machine alert is active."
        elif alert_update.state == AlertState.RECOVERY_PENDING:
            alert_description = (
                "The machine alert is active and recovery is being evaluated."
            )
        else:
            alert_description = "No active machine alert is currently latched."

        if anomaly_detected is True:
            anomaly_description = "Anomaly detection reports an anomaly."
        elif anomaly_detected is False:
            anomaly_description = "Anomaly detection reports no anomaly."
        else:
            anomaly_description = (
                "Anomaly detection status was not supplied."
            )

        if leading_hypothesis is None:
            hypothesis_description = (
                "No failure hypothesis has sufficient net supporting "
                "evidence in the current observation window."
            )
        else:
            hypothesis_description = (
                f"The leading failure hypothesis is "
                f"{leading_hypothesis.value}, with a heuristic "
                f"evidence score of {leading_score:.3f}."
            )

        return " ".join(
            (
                alert_description,
                f"Latest failure risk score: {alert_update.score:.3f}.",
                anomaly_description,
                hypothesis_description,
            )
        )
