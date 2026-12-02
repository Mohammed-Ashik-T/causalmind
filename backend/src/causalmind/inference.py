
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from causalmind.anomaly_detection.base import AnomalyDetector
from causalmind.causal.investigation import (
    FailureInvestigationEngine,
    InvestigationReport,
)
from causalmind.evaluation.alert_lifecycle import AlertLifecycle


@dataclass(frozen=True, slots=True)
class MachineInferenceResult:
    report: InvestigationReport
    anomaly_score: float
    anomaly_detected: bool
    detector_name: str


class MachineInferenceEngine:
    """
    Sequential inference orchestration for one monitored machine.

    The caller supplies:
    - A trained failure prediction artifact bundle.
    - A fitted anomaly detector.
    - A dedicated alert lifecycle.
    - A failure investigation engine.

    Each call processes only the latest observation while retaining
    the supplied observation window for failure investigation.

    Maintain one engine instance per machine/run.
    """

    REQUIRED_OBSERVATION_COLUMNS = {
        "time_seconds",
        "temperature_c",
        "vibration_mm_s",
        "motor_current_a",
        "operating_load",
        "lubrication_quality",
        "cooling_effectiveness",
        "bearing_health",
    }

    def __init__(
        self,
        *,
        machine_id: str,
        run_id: str,
        model_bundle: dict[str, Any],
        anomaly_detector: AnomalyDetector,
        alert_lifecycle: AlertLifecycle,
        investigation_engine: FailureInvestigationEngine | None = None,
    ) -> None:
        if not isinstance(machine_id, str) or not machine_id.strip():
            raise ValueError("machine_id must be a non-empty string.")

        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be a non-empty string.")

        if not isinstance(model_bundle, dict):
            raise TypeError("model_bundle must be a dictionary.")

        required_bundle_keys = {"model", "feature_columns"}
        missing = required_bundle_keys - model_bundle.keys()

        if missing:
            raise ValueError(
                f"Model bundle is missing keys: {sorted(missing)}"
            )

        feature_columns = model_bundle["feature_columns"]

        if (
            not isinstance(feature_columns, (list, tuple))
            or not feature_columns
        ):
            raise ValueError(
                "Model bundle feature_columns must be a non-empty list."
            )

        if not isinstance(anomaly_detector, AnomalyDetector):
            raise TypeError(
                "anomaly_detector must implement AnomalyDetector."
            )

        if not isinstance(alert_lifecycle, AlertLifecycle):
            raise TypeError(
                "alert_lifecycle must be an AlertLifecycle."
            )

        self.machine_id = machine_id
        self.run_id = run_id
        self.model = model_bundle["model"]
        self.feature_columns = tuple(feature_columns)

        self.anomaly_detector = anomaly_detector
        self.alert_lifecycle = alert_lifecycle

        self.investigation_engine = (
            investigation_engine or FailureInvestigationEngine()
        )

    def process(
        self,
        observations: pd.DataFrame,
    ) -> MachineInferenceResult:
        """
        Process the latest observation in a rolling machine window.

        The supplied dataframe must contain the engineered features
        expected by the trained model and the sensor/state columns
        required by the hypothesis engine.

        Its timestamps must be strictly increasing.
        """

        self._validate_observations(observations)

        latest = observations.iloc[[-1]]
        timestamp = float(latest["time_seconds"].iloc[0])

        model_input = latest.loc[:, self.feature_columns]

        probabilities = np.asarray(
            self.model.predict_proba(model_input),
            dtype=float,
        )

        if (
            probabilities.ndim != 2
            or probabilities.shape[0] != 1
            or probabilities.shape[1] < 2
        ):
            raise ValueError(
                "Failure prediction model must return "
                "a two-class predict_proba result."
            )

        failure_risk_score = float(probabilities[0, 1])

        if (
            not np.isfinite(failure_risk_score)
            or not 0.0 <= failure_risk_score <= 1.0
        ):
            raise ValueError(
                "Failure model returned an invalid risk score."
            )

        anomaly_result = self.anomaly_detector.predict(latest)

        if len(anomaly_result.predictions) != 1:
            raise ValueError(
                "Anomaly detector must return exactly one prediction "
                "for the latest observation."
            )

        anomaly_detected = bool(anomaly_result.predictions[0])
        anomaly_score = float(anomaly_result.anomaly_scores[0])

        alert_update = self.alert_lifecycle.update(
            timestamp=timestamp,
            score=failure_risk_score,
        )

        report = self.investigation_engine.investigate(
            observations,
            machine_id=self.machine_id,
            run_id=self.run_id,
            alert_update=alert_update,
            anomaly_detected=anomaly_detected,
        )

        return MachineInferenceResult(
            report=report,
            anomaly_score=anomaly_score,
            anomaly_detected=anomaly_detected,
            detector_name=anomaly_result.detector_name,
        )

    def reset(self) -> None:
        """Reset alert history before starting an independent run."""

        self.alert_lifecycle.reset()

    def _validate_observations(
        self,
        observations: pd.DataFrame,
    ) -> None:
        if not isinstance(observations, pd.DataFrame):
            raise TypeError("observations must be a pandas DataFrame.")

        if observations.empty:
            raise ValueError("observations cannot be empty.")

        required = (
            self.REQUIRED_OBSERVATION_COLUMNS
            | set(self.feature_columns)
        )

        missing = required - set(observations.columns)

        if missing:
            raise ValueError(
                f"Observations are missing columns: {sorted(missing)}"
            )

        timestamps = pd.to_numeric(
            observations["time_seconds"],
            errors="coerce",
        ).to_numpy(dtype=float)

        if not np.isfinite(timestamps).all():
            raise ValueError("Observation timestamps must be finite.")

        if len(timestamps) > 1 and not np.all(
            np.diff(timestamps) > 0
        ):
            raise ValueError(
                "Observation timestamps must be strictly increasing."
            )

        latest_features = observations.iloc[[-1]][
            list(self.feature_columns)
        ]

        try:
            feature_values = latest_features.to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Latest model features must be numeric."
            ) from exc

        if not np.isfinite(feature_values).all():
            raise ValueError(
                "Latest model features must contain finite values."
            )
