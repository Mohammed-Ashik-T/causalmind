
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from causalmind.causal.graph import (
    CausalGraph,
    build_simulator_causal_graph,
)
from causalmind.causal.relationships import RelationshipType


class FailureHypothesis(StrEnum):
    BEARING_DEGRADATION = "bearing_degradation"
    LUBRICATION_FAILURE = "lubrication_failure"
    COOLING_FAILURE = "cooling_failure"
    OVERLOAD = "overload"


class EvidenceDirection(StrEnum):
    SUPPORTING = "supporting"
    CONFLICTING = "conflicting"
    NEUTRAL = "neutral"


@dataclass(frozen=True, slots=True)
class HypothesisEvidence:
    evidence_id: str
    variable: str
    direction: EvidenceDirection
    observed_value: float
    reference_value: float
    explanation: str
    evidence_source: str


@dataclass(frozen=True, slots=True)
class FailureHypothesisResult:
    failure_mode: FailureHypothesis
    evidence_score: float
    supporting_evidence: tuple[HypothesisEvidence, ...]
    conflicting_evidence: tuple[HypothesisEvidence, ...]
    relevant_relationship_ids: tuple[str, ...]
    explanation: str
    limitations: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class HypothesisAnalysis:
    hypotheses: tuple[FailureHypothesisResult, ...]
    observation_count: int
    analysis_window: int
    failure_risk_score: float | None
    anomaly_detected: bool | None
    limitations: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class HypothesisConfig:
    analysis_window: int = 60
    minimum_observations: int = 10

    temperature_change_threshold: float = 2.0
    vibration_change_threshold: float = 0.5
    current_change_threshold: float = 1.0
    load_change_threshold: float = 0.05
    health_change_threshold: float = 0.05

    def __post_init__(self) -> None:
        if self.analysis_window < 2:
            raise ValueError("analysis_window must be at least 2.")

        if self.minimum_observations < 2:
            raise ValueError("minimum_observations must be at least 2.")

        if self.minimum_observations > self.analysis_window:
            raise ValueError(
                "minimum_observations cannot exceed analysis_window."
            )

        thresholds = (
            self.temperature_change_threshold,
            self.vibration_change_threshold,
            self.current_change_threshold,
            self.load_change_threshold,
            self.health_change_threshold,
        )

        if not all(
            np.isfinite(value) and value > 0
            for value in thresholds
        ):
            raise ValueError(
                "All evidence thresholds must be positive and finite."
            )


class FailureHypothesisEngine:
    """
    Simulator-informed failure hypothesis ranking.

    Combines temporal trends with deviations from an empirical
    healthy operating reference.

    Scores are heuristic diagnostic rankings, not probabilities.

    The healthy reference is derived from the final 60 observations
    of 20 normal simulator runs (1,200 observations).

    Simulator state indicators are distinguished from measured
    sensor signals. The engine does not establish real-world causation.
    """

    REQUIRED_COLUMNS = (
        "temperature_c",
        "vibration_mm_s",
        "motor_current_a",
        "operating_load",
        "bearing_health",
        "lubrication_quality",
        "cooling_effectiveness",
    )

    SENSOR_VARIABLES = {
        "temperature_c",
        "vibration_mm_s",
        "motor_current_a",
        "operating_load",
    }

    STATE_VARIABLES = {
        "bearing_health",
        "lubrication_quality",
        "cooling_effectiveness",
    }

    # Empirical 5th and 95th percentile ranges from the
    # 1,200 healthy simulator observations.
    HEALTHY_REFERENCE_RANGES = {
        "temperature_c": (53.7253, 56.3339),
        "vibration_mm_s": (1.3159, 1.6987),
        "motor_current_a": (11.5940, 12.4143),
        "operating_load": (0.65, 0.65),
    }

    # Healthy simulator state indicators are all 1.0.
    # A small tolerance avoids treating tiny numerical differences
    # as meaningful degradation.
    HEALTHY_STATE_MINIMUM = 0.95

    # Operating load has no variation in the healthy reference.
    # Allow a 0.05 deviation before considering it abnormal.
    LOAD_UPPER_LIMIT = 0.70
    LOAD_LOWER_LIMIT = 0.60

    FAILURE_LIMITATIONS = {
        FailureHypothesis.BEARING_DEGRADATION: (
            "Vibration can increase under multiple failure mechanisms.",
            "Bearing health is a simulator state indicator.",
            "The signature is not validated against industrial bearing data.",
        ),
        FailureHypothesis.LUBRICATION_FAILURE: (
            "Lubrication quality is a simulator state indicator.",
            "Other degradation mechanisms can produce similar sensor changes.",
            "The observed signals do not independently establish lubrication causation.",
        ),
        FailureHypothesis.COOLING_FAILURE: (
            "Cooling effectiveness is a simulator state indicator.",
            "Ambient temperature can influence measured temperature.",
            "Cooling effectiveness does not directly drive temperature in the simulator equation.",
        ),
        FailureHypothesis.OVERLOAD: (
            "Operating load can naturally vary during normal operation.",
            "High load alone does not establish an overload failure.",
            "The signature is not validated against industrial operating conditions.",
        ),
    }

    # Primary and secondary diagnostic indicators.
    # Weights are manually specified heuristic choices.
    SIGNATURES = {
        FailureHypothesis.BEARING_DEGRADATION: {
            "bearing_health": 3.0,
            "vibration_mm_s": 2.0,
            "temperature_c": 0.5,
        },
        FailureHypothesis.LUBRICATION_FAILURE: {
            "lubrication_quality": 3.0,
            "bearing_health": 1.5,
            "vibration_mm_s": 1.5,
            "temperature_c": 0.5,
        },
        FailureHypothesis.COOLING_FAILURE: {
            "cooling_effectiveness": 3.0,
            "temperature_c": 1.0,
        },
        FailureHypothesis.OVERLOAD: {
            "operating_load": 3.0,
            "motor_current_a": 2.0,
            "temperature_c": 0.5,
        },
    }

    DECREASE_VARIABLES = {
        "bearing_health",
        "lubrication_quality",
        "cooling_effectiveness",
    }

    def __init__(
        self,
        config: HypothesisConfig | None = None,
        graph: CausalGraph | None = None,
    ) -> None:
        self.config = config or HypothesisConfig()
        self.graph = graph or build_simulator_causal_graph()

    def analyze(
        self,
        observations: pd.DataFrame,
        *,
        failure_risk_score: float | None = None,
        anomaly_detected: bool | None = None,
    ) -> HypothesisAnalysis:
        dataframe = self._validate_observations(observations)

        window = dataframe.tail(self.config.analysis_window)

        if len(window) < self.config.minimum_observations:
            raise ValueError(
                "Insufficient observations for hypothesis analysis: "
                f"received {len(window)}, "
                f"minimum required {self.config.minimum_observations}."
            )

        if failure_risk_score is not None:
            if (
                not np.isfinite(failure_risk_score)
                or not 0 <= failure_risk_score <= 1
            ):
                raise ValueError(
                    "failure_risk_score must be finite and between 0 and 1."
                )

        evidence = self._extract_evidence(window)
        results = self._rank_hypotheses(evidence)

        return HypothesisAnalysis(
            hypotheses=results,
            observation_count=len(window),
            analysis_window=self.config.analysis_window,
            failure_risk_score=failure_risk_score,
            anomaly_detected=anomaly_detected,
            limitations=(
                "Evidence scores are weighted heuristic rankings, not probabilities.",
                "Weights and thresholds are manually specified and not learned from data.",
                "Healthy reference ranges come from synthetic normal simulator runs.",
                "Healthy reference ranges are not validated industrial operating limits.",
                "Relationships describe the current simulator implementation.",
                "Simulator state indicators are not necessarily physical sensor measurements.",
                "Observational evidence does not prove real-world causation.",
                "Failure risk is supplied separately and does not identify failure mode.",
                "The analysis uses the latest observations, not future information.",
            ),
        )

    def _validate_observations(
        self,
        observations: pd.DataFrame,
    ) -> pd.DataFrame:
        if not isinstance(observations, pd.DataFrame):
            raise TypeError("observations must be a pandas DataFrame.")

        if observations.empty:
            raise ValueError("observations cannot be empty.")

        missing = [
            column
            for column in self.REQUIRED_COLUMNS
            if column not in observations.columns
        ]

        if missing:
            raise ValueError(f"Missing observation columns: {missing}")

        dataframe = observations.copy()

        for column in self.REQUIRED_COLUMNS:
            if not pd.api.types.is_numeric_dtype(dataframe[column]):
                raise ValueError(f"{column} must be numeric.")

            values = dataframe[column].to_numpy(dtype=float)

            if not np.isfinite(values).all():
                raise ValueError(f"{column} contains non-finite values.")

        for column in (
            "bearing_health",
            "lubrication_quality",
            "cooling_effectiveness",
            "operating_load",
        ):
            if not dataframe[column].between(0, 1).all():
                raise ValueError(f"{column} must be between 0 and 1.")

        if "time_seconds" in dataframe.columns:
            timestamps = dataframe["time_seconds"].to_numpy(dtype=float)

            if not np.isfinite(timestamps).all():
                raise ValueError("time_seconds contains non-finite values.")

            if np.any(np.diff(timestamps) <= 0):
                raise ValueError(
                    "Observations must have strictly increasing timestamps."
                )

        return dataframe

    def _extract_evidence(
        self,
        window: pd.DataFrame,
    ) -> dict[str, HypothesisEvidence]:
        evidence: dict[str, HypothesisEvidence] = {}

        for variable in self.REQUIRED_COLUMNS:
            values = window[variable].to_numpy(dtype=float)

            first_value = float(values[0])
            last_value = float(values[-1])
            observed_value = float(np.median(values))

            # Fit a deterministic linear trend over the window.
            x = np.arange(len(values), dtype=float)
            slope = float(np.polyfit(x, values, 1)[0])
            trend_change = slope * (len(values) - 1)

            threshold = self._threshold_for(variable)

            decreasing = variable in self.DECREASE_VARIABLES

            if decreasing:
                trend_supporting = trend_change <= -threshold
                trend_conflicting = trend_change >= threshold
            else:
                trend_supporting = trend_change >= threshold
                trend_conflicting = trend_change <= -threshold

            # Significant trends take precedence.
            # If the trend is insignificant, inspect the absolute
            # operating level against the healthy reference.
            if trend_supporting or trend_conflicting:
                direction = (
                    EvidenceDirection.SUPPORTING
                    if trend_supporting
                    else EvidenceDirection.CONFLICTING
                )

                evidence_source = (
                    "simulator_state_indicator_trend"
                    if variable in self.STATE_VARIABLES
                    else "observed_sensor_trend"
                )

                evidence_id = f"{variable}_temporal_trend"

                reference_value = first_value

                explanation = (
                    f"{variable} fitted trend change over "
                    f"{len(values)} observations: {trend_change:.4f}. "
                    f"Latest value: {last_value:.4f}."
                )

            else:
                direction, reference_value = self._evaluate_healthy_level(
                    variable=variable,
                    observed_value=observed_value,
                )

                evidence_source = (
                    "simulator_state_indicator_level"
                    if variable in self.STATE_VARIABLES
                    else "observed_sensor_level"
                )

                evidence_id = f"{variable}_healthy_reference"

                explanation = self._level_explanation(
                    variable=variable,
                    observed_value=observed_value,
                    direction=direction,
                )

            evidence[variable] = HypothesisEvidence(
                evidence_id=evidence_id,
                variable=variable,
                direction=direction,
                observed_value=observed_value,
                reference_value=reference_value,
                explanation=explanation,
                evidence_source=evidence_source,
            )

        return evidence

    def _evaluate_healthy_level(
        self,
        *,
        variable: str,
        observed_value: float,
    ) -> tuple[EvidenceDirection, float]:
        if variable in self.STATE_VARIABLES:
            reference_value = 1.0

            if observed_value < self.HEALTHY_STATE_MINIMUM:
                return EvidenceDirection.SUPPORTING, reference_value

            return EvidenceDirection.NEUTRAL, reference_value

        if variable == "operating_load":
            reference_value = 0.65

            if observed_value > self.LOAD_UPPER_LIMIT:
                return EvidenceDirection.SUPPORTING, reference_value

            if observed_value < self.LOAD_LOWER_LIMIT:
                return EvidenceDirection.CONFLICTING, reference_value

            return EvidenceDirection.NEUTRAL, reference_value

        lower, upper = self.HEALTHY_REFERENCE_RANGES[variable]
        reference_value = (lower + upper) / 2.0

        if observed_value > upper:
            return EvidenceDirection.SUPPORTING, reference_value

        if observed_value < lower:
            return EvidenceDirection.CONFLICTING, reference_value

        return EvidenceDirection.NEUTRAL, reference_value

    def _level_explanation(
        self,
        *,
        variable: str,
        observed_value: float,
        direction: EvidenceDirection,
    ) -> str:
        if variable in self.STATE_VARIABLES:
            return (
                f"{variable} median is {observed_value:.4f}; "
                f"healthy simulator state is 1.0000. "
                f"Deviation tolerance minimum: "
                f"{self.HEALTHY_STATE_MINIMUM:.2f}."
            )

        if variable == "operating_load":
            return (
                f"{variable} median is {observed_value:.4f}; "
                f"healthy reference is 0.6500. "
                f"Evaluation limits: "
                f"{self.LOAD_LOWER_LIMIT:.2f}–"
                f"{self.LOAD_UPPER_LIMIT:.2f}."
            )

        lower, upper = self.HEALTHY_REFERENCE_RANGES[variable]

        return (
            f"{variable} median is {observed_value:.4f}; "
            f"healthy reference range is "
            f"{lower:.4f}–{upper:.4f}."
        )

    def _threshold_for(self, variable: str) -> float:
        if variable == "temperature_c":
            return self.config.temperature_change_threshold

        if variable == "vibration_mm_s":
            return self.config.vibration_change_threshold

        if variable == "motor_current_a":
            return self.config.current_change_threshold

        if variable == "operating_load":
            return self.config.load_change_threshold

        return self.config.health_change_threshold

    def _rank_hypotheses(
        self,
        evidence: Mapping[str, HypothesisEvidence],
    ) -> tuple[FailureHypothesisResult, ...]:
        results = []

        for failure_mode, signature in self.SIGNATURES.items():
            supporting = tuple(
                evidence[variable]
                for variable in signature
                if evidence[variable].direction
                == EvidenceDirection.SUPPORTING
            )

            conflicting = tuple(
                evidence[variable]
                for variable in signature
                if evidence[variable].direction
                == EvidenceDirection.CONFLICTING
            )

            total_weight = sum(signature.values())

            net_weight = sum(
                signature[item.variable]
                for item in supporting
            ) - sum(
                signature[item.variable]
                for item in conflicting
            )

            score = float(
                np.clip(net_weight / total_weight, 0.0, 1.0)
            )

            results.append(
                FailureHypothesisResult(
                    failure_mode=failure_mode,
                    evidence_score=score,
                    supporting_evidence=supporting,
                    conflicting_evidence=conflicting,
                    relevant_relationship_ids=self._relationship_ids(
                        failure_mode
                    ),
                    explanation=self._build_explanation(
                        failure_mode,
                        supporting,
                        conflicting,
                    ),
                    limitations=self.FAILURE_LIMITATIONS[failure_mode],
                )
            )

        results.sort(
            key=lambda result: (
                result.evidence_score,
                len(result.supporting_evidence),
                -len(result.conflicting_evidence),
            ),
            reverse=True,
        )

        return tuple(results)

    def _relationship_ids(
        self,
        failure_mode: FailureHypothesis,
    ) -> tuple[str, ...]:
        relationship_ids = {
            FailureHypothesis.BEARING_DEGRADATION: {
                "bearing_health_to_vibration",
                "failure_severity_to_bearing_health",
                "failure_severity_to_vibration",
                "precursor_severity_to_bearing_health",
                "precursor_severity_to_vibration",
            },
            FailureHypothesis.LUBRICATION_FAILURE: {
                "failure_severity_to_lubrication",
                "failure_severity_to_bearing_health",
                "failure_severity_to_vibration",
                "precursor_severity_to_lubrication",
                "precursor_severity_to_bearing_health",
                "precursor_severity_to_vibration",
            },
            FailureHypothesis.COOLING_FAILURE: {
                "failure_severity_to_cooling",
                "failure_severity_to_temperature",
                "precursor_severity_to_cooling",
                "precursor_severity_to_temperature",
            },
            FailureHypothesis.OVERLOAD: {
                "load_to_temperature",
                "load_to_current",
                "failure_severity_to_load",
                "failure_severity_to_current",
                "failure_severity_to_temperature",
                "precursor_severity_to_load",
                "precursor_severity_to_current",
                "precursor_severity_to_temperature",
            },
        }

        available_ids = {
            relationship.relationship_id
            for relationship in self.graph.relationships
            if relationship.relationship_type
            in (
                RelationshipType.DIRECT,
                RelationshipType.SCENARIO_DRIVER,
            )
        }

        return tuple(
            relationship.relationship_id
            for relationship in self.graph.relationships
            if relationship.relationship_id
            in relationship_ids[failure_mode]
            and relationship.relationship_id in available_ids
        )

    @staticmethod
    def _build_explanation(
        failure_mode: FailureHypothesis,
        supporting: Sequence[HypothesisEvidence],
        conflicting: Sequence[HypothesisEvidence],
    ) -> str:
        if not supporting and not conflicting:
            return (
                f"No strong supporting or conflicting evidence was "
                f"identified for {failure_mode.value}."
            )

        if not supporting:
            conflicting_variables = ", ".join(
                item.variable for item in conflicting
            )

            return (
                f"{failure_mode.value} has conflicting evidence in: "
                f"{conflicting_variables}. "
                f"The current observations do not support this hypothesis."
            )

        supported_variables = ", ".join(
            item.variable for item in supporting
        )

        explanation = (
            f"{failure_mode.value} has supporting evidence in: "
            f"{supported_variables}."
        )

        if conflicting:
            conflicting_variables = ", ".join(
                item.variable for item in conflicting
            )

            explanation += (
                f" Conflicting evidence was observed in: "
                f"{conflicting_variables}."
            )

        return explanation
