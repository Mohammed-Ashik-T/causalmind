
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

from causalmind.anomaly_detection.base import AnomalyDetector
from causalmind.evaluation.alert_lifecycle import AlertLifecycle
from causalmind.inference import MachineInferenceEngine


PROJECT_ROOT = Path(__file__).resolve().parents[3]

FAILURE_MODEL_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "models"
    / "robustness_v1"
    / "failure_prediction_model.joblib"
)

ANOMALY_MODEL_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "models"
    / "isolation_forest.joblib"
)


def load_model_artifacts() -> tuple[dict[str, Any], dict[str, Any]]:
    if not FAILURE_MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Failure prediction model not found: {FAILURE_MODEL_PATH}"
        )

    if not ANOMALY_MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Anomaly detection model not found: {ANOMALY_MODEL_PATH}"
        )

    failure_bundle = joblib.load(FAILURE_MODEL_PATH)
    anomaly_bundle = joblib.load(ANOMALY_MODEL_PATH)

    if not isinstance(failure_bundle, dict):
        raise TypeError("Failure model artifact must be a dictionary.")

    if not isinstance(anomaly_bundle, dict):
        raise TypeError("Anomaly model artifact must be a dictionary.")

    required_failure_keys = {
        "model",
        "feature_columns",
        "threshold",
    }

    required_anomaly_keys = {
        "detector",
        "feature_columns",
        "threshold",
    }

    missing_failure_keys = required_failure_keys - failure_bundle.keys()
    missing_anomaly_keys = required_anomaly_keys - anomaly_bundle.keys()

    if missing_failure_keys:
        raise ValueError(
            f"Failure model artifact missing keys: {missing_failure_keys}"
        )

    if missing_anomaly_keys:
        raise ValueError(
            f"Anomaly model artifact missing keys: {missing_anomaly_keys}"
        )

    return failure_bundle, anomaly_bundle


def create_inference_engine(
    machine_id: str,
    run_id: str,
) -> MachineInferenceEngine:
    failure_bundle, anomaly_bundle = load_model_artifacts()

    detector = anomaly_bundle["detector"]

    if not isinstance(detector, AnomalyDetector):
        raise TypeError(
            "Saved anomaly detector does not implement AnomalyDetector."
        )

    anomaly_threshold = float(anomaly_bundle["threshold"])

    # Apply the artifact's calibrated threshold when supported
    # by the saved detector implementation.
    if hasattr(detector, "threshold"):
        detector.threshold = anomaly_threshold

    alert_lifecycle = AlertLifecycle()

    return MachineInferenceEngine(
        machine_id=machine_id,
        run_id=run_id,
        model_bundle=failure_bundle,
        anomaly_detector=detector,
        alert_lifecycle=alert_lifecycle,
    )
