
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from causalmind.anomaly_detection.base import (
    AnomalyDetectionResult,
    AnomalyDetector,
)
from causalmind.anomaly_detection.config import ThresholdRule


class ThresholdDetector(AnomalyDetector):
    """
    Rule-based anomaly detector.

    A row is anomalous when at least one configured sensor
    crosses its lower or upper engineering threshold.
    """

    def __init__(
        self,
        rules: Sequence[ThresholdRule],
    ) -> None:
        if not rules:
            raise ValueError(
                "At least one threshold rule is required."
            )

        columns = [rule.column for rule in rules]

        if len(columns) != len(set(columns)):
            raise ValueError(
                "Each sensor column must have only one threshold rule."
            )

        self.rules = tuple(rules)
        self._fitted = False

    @property
    def required_columns(self) -> list[str]:
        return [rule.column for rule in self.rules]

    def _validate_dataframe(
        self,
        dataframe: pd.DataFrame,
    ) -> None:
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        if dataframe.empty:
            raise ValueError("Input dataframe cannot be empty.")

        missing = [
            column
            for column in self.required_columns
            if column not in dataframe.columns
        ]

        if missing:
            raise ValueError(
                f"Missing required sensor columns: {missing}"
            )

        for column in self.required_columns:
            if not pd.api.types.is_numeric_dtype(dataframe[column]):
                raise TypeError(
                    f"Sensor column '{column}' must be numeric."
                )

            values = dataframe[column].to_numpy(dtype=float)

            if not np.isfinite(values).all():
                raise ValueError(
                    f"Sensor column '{column}' contains "
                    "missing or non-finite values."
                )

    def fit(
        self,
        dataframe: pd.DataFrame,
    ) -> "ThresholdDetector":
        # Thresholds are supplied explicitly, not learned from labels.
        self._validate_dataframe(dataframe)
        self._fitted = True
        return self

    def predict(
        self,
        dataframe: pd.DataFrame,
    ) -> AnomalyDetectionResult:
        if not self._fitted:
            raise RuntimeError(
                "Detector must be fitted before prediction."
            )

        self._validate_dataframe(dataframe)

        violation_count = np.zeros(
            len(dataframe),
            dtype=np.float64,
        )

        for rule in self.rules:
            values = dataframe[rule.column].to_numpy(dtype=float)

            if rule.lower is not None:
                violation_count += values < rule.lower

            if rule.upper is not None:
                violation_count += values > rule.upper

        predictions = (violation_count > 0).astype(np.int8)

        return AnomalyDetectionResult(
            detector_name="threshold",
            predictions=predictions,
            anomaly_scores=violation_count,
        )
