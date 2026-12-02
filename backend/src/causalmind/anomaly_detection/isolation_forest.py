
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_curve

from causalmind.anomaly_detection.base import (
    AnomalyDetectionResult,
    AnomalyDetector,
)


@dataclass(frozen=True)
class IsolationForestConfig:
    n_estimators: int = 200
    max_samples: int | float | str = "auto"
    random_state: int = 42
    n_jobs: int = -1

    def __post_init__(self) -> None:
        if self.n_estimators < 1:
            raise ValueError("n_estimators must be at least 1.")

        if isinstance(self.max_samples, (int, float)):
            if self.max_samples <= 0:
                raise ValueError("max_samples must be positive.")


class IsolationForestDetector(AnomalyDetector):
    """
    Isolation Forest trained on healthy machine observations.

    Higher anomaly scores indicate more unusual observations.
    A validation-derived threshold is required before predict().
    """

    def __init__(
        self,
        feature_columns: Sequence[str],
        config: IsolationForestConfig | None = None,
    ) -> None:
        self.feature_columns = tuple(feature_columns)
        self.config = config or IsolationForestConfig()

        if not self.feature_columns:
            raise ValueError("At least one feature column is required.")

        if len(set(self.feature_columns)) != len(self.feature_columns):
            raise ValueError("Feature columns must be unique.")

        self.model: IsolationForest | None = None
        self.threshold: float | None = None

    def _validate_features(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        if dataframe.empty:
            raise ValueError("Input DataFrame cannot be empty.")

        missing = [
            column
            for column in self.feature_columns
            if column not in dataframe.columns
        ]

        if missing:
            raise ValueError(f"Missing feature columns: {missing}")

        features = dataframe.loc[:, self.feature_columns].copy()

        for column in self.feature_columns:
            if not pd.api.types.is_numeric_dtype(features[column]):
                raise ValueError(
                    f"Feature '{column}' must contain numeric values."
                )

        values = features.to_numpy(dtype=np.float64)

        if not np.isfinite(values).all():
            raise ValueError("Features contain NaN or infinite values.")

        return features

    def fit(self, dataframe: pd.DataFrame) -> None:
        features = self._validate_features(dataframe)

        self.model = IsolationForest(
            n_estimators=self.config.n_estimators,
            max_samples=self.config.max_samples,
            contamination="auto",
            random_state=self.config.random_state,
            n_jobs=self.config.n_jobs,
        )

        self.model.fit(features)

        # A new model requires a new validation threshold.
        self.threshold = None

    def score_samples(self, dataframe: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Detector must be fitted before scoring.")

        features = self._validate_features(dataframe)

        # sklearn returns lower scores for more anomalous observations.
        # Negating the scores makes higher values mean more anomalous.
        scores = -self.model.score_samples(features)

        return scores.astype(np.float64)

    def calibrate_threshold(
        self,
        dataframe: pd.DataFrame,
        labels: Sequence[int] | np.ndarray,
    ) -> float:
        """
        Select a threshold by maximizing F1 on validation observations.

        Labels:
            0 = normal
            1 = anomaly

        Do not call this method with test labels.
        """
        scores = self.score_samples(dataframe)
        y_true = np.asarray(labels)

        if y_true.ndim != 1:
            raise ValueError("Labels must be a one-dimensional array.")

        if len(y_true) != len(scores):
            raise ValueError("Labels and observations must have equal length.")

        if not np.isin(y_true, [0, 1]).all():
            raise ValueError("Labels must contain only 0 and 1.")

        if not np.any(y_true == 1):
            raise ValueError(
                "Validation data must contain at least one anomaly."
            )

        if not np.any(y_true == 0):
            raise ValueError(
                "Validation data must contain at least one normal observation."
            )

        precision, recall, thresholds = precision_recall_curve(
            y_true,
            scores,
        )

        if len(thresholds) == 0:
            raise ValueError("Unable to derive a threshold from validation data.")

        precision_values = precision[:-1]
        recall_values = recall[:-1]

        denominator = precision_values + recall_values

        f1_scores = np.divide(
            2 * precision_values * recall_values,
            denominator,
            out=np.zeros_like(denominator),
            where=denominator > 0,
        )

        best_index = int(np.argmax(f1_scores))
        self.threshold = float(thresholds[best_index])

        return self.threshold

    def predict(self, dataframe: pd.DataFrame) -> AnomalyDetectionResult:
        if self.threshold is None:
            raise RuntimeError(
                "Threshold is not calibrated. "
                "Call calibrate_threshold() using validation data first."
            )

        scores = self.score_samples(dataframe)
        predictions = (scores >= self.threshold).astype(np.int8)

        return AnomalyDetectionResult(
            detector_name="isolation_forest",
            predictions=predictions,
            anomaly_scores=scores,
        )
