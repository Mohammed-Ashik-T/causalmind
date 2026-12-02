
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class AnomalyDetectionResult:
    detector_name: str
    predictions: np.ndarray
    anomaly_scores: np.ndarray

    def __post_init__(self) -> None:
        predictions = np.asarray(self.predictions)
        scores = np.asarray(self.anomaly_scores, dtype=float)

        if predictions.ndim != 1 or scores.ndim != 1:
            raise ValueError("Predictions and scores must be 1D arrays.")

        if len(predictions) != len(scores):
            raise ValueError(
                "Predictions and scores must have equal lengths."
            )

        if not np.isin(predictions, [0, 1]).all():
            raise ValueError("Predictions must contain only 0 or 1.")

        if not np.isfinite(scores).all():
            raise ValueError("Anomaly scores must be finite.")

        object.__setattr__(
            self, "predictions", predictions.astype(np.int8)
        )
        object.__setattr__(self, "anomaly_scores", scores)


class AnomalyDetector(ABC):
    """Common interface for CausalMind anomaly detectors."""

    @abstractmethod
    def fit(self, dataframe: pd.DataFrame) -> "AnomalyDetector":
        """Validate or learn from training data."""
        raise NotImplementedError

    @abstractmethod
    def predict(
        self,
        dataframe: pd.DataFrame,
    ) -> AnomalyDetectionResult:
        """Return binary anomaly predictions and anomaly scores."""
        raise NotImplementedError
