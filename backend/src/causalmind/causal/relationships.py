from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class RelationshipType(StrEnum):
    DIRECT = "direct"
    COMMON_CAUSE = "common_cause"
    SCENARIO_DRIVER = "scenario_driver"


class EvidenceSource(StrEnum):
    SIMULATOR_EQUATION = "simulator_equation"
    SIMULATOR_SCENARIO = "simulator_scenario"


class CausalVariable(StrEnum):
    FAILURE_MODE = "failure_mode"
    FAILURE_SEVERITY = "failure_severity"
    PRECURSOR_SEVERITY = "precursor_severity"
    AMBIENT_TEMPERATURE = "ambient_temperature_c"
    OPERATING_LOAD = "operating_load"
    BEARING_HEALTH = "bearing_health"
    LUBRICATION_QUALITY = "lubrication_quality"
    COOLING_EFFECTIVENESS = "cooling_effectiveness"
    TEMPERATURE = "temperature_c"
    VIBRATION = "vibration_mm_s"
    MOTOR_CURRENT = "motor_current_a"


@dataclass(frozen=True, slots=True)
class CausalRelationship:
    relationship_id: str
    source: CausalVariable
    target: CausalVariable
    relationship_type: RelationshipType
    evidence_source: EvidenceSource
    mechanism: str
    explanation: str
    limitations: str


_SIMULATOR_LIMITATION = (
    "This relationship describes the current simplified simulator "
    "implementation and has not been validated against industrial equipment."
)

_CONDITIONAL_LIMITATION = (
    "This effect applies only to failure modes whose simulator equations "
    "modify the target variable."
)

SIMULATOR_RELATIONSHIPS: tuple[CausalRelationship, ...] = (
    # ---------------------------------------------------------
    # OPERATING LOAD -> SENSOR MEASUREMENTS
    # ---------------------------------------------------------
    CausalRelationship(
        relationship_id="load_to_temperature",
        source=CausalVariable.OPERATING_LOAD,
        target=CausalVariable.TEMPERATURE,
        relationship_type=RelationshipType.DIRECT,
        evidence_source=EvidenceSource.SIMULATOR_EQUATION,
        mechanism="Temperature includes 8 * (load - base_load).",
        explanation=(
            "Operating load directly contributes to the simulated "
            "motor temperature."
        ),
        limitations=_SIMULATOR_LIMITATION,
    ),
    CausalRelationship(
        relationship_id="load_to_current",
        source=CausalVariable.OPERATING_LOAD,
        target=CausalVariable.MOTOR_CURRENT,
        relationship_type=RelationshipType.DIRECT,
        evidence_source=EvidenceSource.SIMULATOR_EQUATION,
        mechanism="Motor current includes 5 * (load - base_load).",
        explanation=(
            "Operating load directly contributes to the simulated "
            "motor current."
        ),
        limitations=_SIMULATOR_LIMITATION,
    ),

    # ---------------------------------------------------------
    # MACHINE STATE -> SENSOR MEASUREMENTS
    # ---------------------------------------------------------
    CausalRelationship(
        relationship_id="bearing_health_to_vibration",
        source=CausalVariable.BEARING_HEALTH,
        target=CausalVariable.VIBRATION,
        relationship_type=RelationshipType.DIRECT,
        evidence_source=EvidenceSource.SIMULATOR_EQUATION,
        mechanism=(
            "Vibration includes 1.5 * max(0, 1 - bearing_health)."
        ),
        explanation=(
            "Decreasing bearing health increases the vibration "
            "contribution in the simulator."
        ),
        limitations=(
            "Failure severity also independently contributes to vibration."
        ),
    ),
    CausalRelationship(
        relationship_id="ambient_temperature_to_temperature",
        source=CausalVariable.AMBIENT_TEMPERATURE,
        target=CausalVariable.TEMPERATURE,
        relationship_type=RelationshipType.DIRECT,
        evidence_source=EvidenceSource.SIMULATOR_EQUATION,
        mechanism=(
            "Reported temperature is bounded below by ambient temperature."
        ),
        explanation=(
            "Ambient temperature acts as a lower bound on reported "
            "simulated temperature."
        ),
        limitations=(
            "Ambient temperature is a simulator configuration parameter, "
            "not a generated sensor column."
        ),
    ),

    # ---------------------------------------------------------
    # FAILURE MODE -> MACHINE STATE AND SENSOR EQUATIONS
    # ---------------------------------------------------------
    CausalRelationship(
        relationship_id="failure_mode_to_machine_state",
        source=CausalVariable.FAILURE_MODE,
        target=CausalVariable.BEARING_HEALTH,
        relationship_type=RelationshipType.SCENARIO_DRIVER,
        evidence_source=EvidenceSource.SIMULATOR_SCENARIO,
        mechanism=(
            "Failure mode selects the degradation equations that modify "
            "bearing health."
        ),
        explanation=(
            "Bearing degradation and lubrication scenarios modify "
            "simulated bearing health."
        ),
        limitations=(
            "This relationship applies only to selected failure modes."
        ),
    ),
    CausalRelationship(
        relationship_id="failure_mode_to_lubrication",
        source=CausalVariable.FAILURE_MODE,
        target=CausalVariable.LUBRICATION_QUALITY,
        relationship_type=RelationshipType.SCENARIO_DRIVER,
        evidence_source=EvidenceSource.SIMULATOR_SCENARIO,
        mechanism=(
            "The lubrication failure scenario modifies lubrication quality."
        ),
        explanation=(
            "The selected failure scenario determines whether lubrication "
            "quality degrades."
        ),
        limitations=(
            "The simulator changes lubrication quality only in the "
            "lubrication failure scenario."
        ),
    ),
    CausalRelationship(
        relationship_id="failure_mode_to_cooling",
        source=CausalVariable.FAILURE_MODE,
        target=CausalVariable.COOLING_EFFECTIVENESS,
        relationship_type=RelationshipType.SCENARIO_DRIVER,
        evidence_source=EvidenceSource.SIMULATOR_SCENARIO,
        mechanism=(
            "The cooling failure scenario modifies cooling effectiveness."
        ),
        explanation=(
            "The selected failure scenario determines whether cooling "
            "effectiveness degrades."
        ),
        limitations=(
            "The simulator changes cooling effectiveness only in the "
            "cooling failure scenario."
        ),
    ),
    CausalRelationship(
        relationship_id="failure_mode_to_load",
        source=CausalVariable.FAILURE_MODE,
        target=CausalVariable.OPERATING_LOAD,
        relationship_type=RelationshipType.SCENARIO_DRIVER,
        evidence_source=EvidenceSource.SIMULATOR_SCENARIO,
        mechanism=(
            "The overload scenario modifies operating load."
        ),
        explanation=(
            "The selected overload scenario increases simulated operating load."
        ),
        limitations=(
            "Other scenarios use the configured base load."
        ),
    ),
    CausalRelationship(
        relationship_id="failure_mode_to_temperature",
        source=CausalVariable.FAILURE_MODE,
        target=CausalVariable.TEMPERATURE,
        relationship_type=RelationshipType.SCENARIO_DRIVER,
        evidence_source=EvidenceSource.SIMULATOR_SCENARIO,
        mechanism=(
            "Failure mode selects the mode-specific temperature "
            "degradation equation."
        ),
        explanation=(
            "Different failure scenarios apply different temperature "
            "contributions."
        ),
        limitations=_CONDITIONAL_LIMITATION,
    ),
    CausalRelationship(
        relationship_id="failure_mode_to_vibration",
        source=CausalVariable.FAILURE_MODE,
        target=CausalVariable.VIBRATION,
        relationship_type=RelationshipType.SCENARIO_DRIVER,
        evidence_source=EvidenceSource.SIMULATOR_SCENARIO,
        mechanism=(
            "Failure mode selects the mode-specific vibration "
            "degradation equation."
        ),
        explanation=(
            "Different failure scenarios apply different vibration "
            "contributions."
        ),
        limitations=_CONDITIONAL_LIMITATION,
    ),
    CausalRelationship(
        relationship_id="failure_mode_to_current",
        source=CausalVariable.FAILURE_MODE,
        target=CausalVariable.MOTOR_CURRENT,
        relationship_type=RelationshipType.SCENARIO_DRIVER,
        evidence_source=EvidenceSource.SIMULATOR_SCENARIO,
        mechanism=(
            "Failure mode selects the mode-specific motor-current "
            "degradation equation."
        ),
        explanation=(
            "Different failure scenarios apply different motor-current "
            "contributions."
        ),
        limitations=_CONDITIONAL_LIMITATION,
    ),

    # ---------------------------------------------------------
    # FAILURE SEVERITY -> MACHINE STATE AND SENSOR MEASUREMENTS
    # ---------------------------------------------------------
    CausalRelationship(
        relationship_id="failure_severity_to_bearing_health",
        source=CausalVariable.FAILURE_SEVERITY,
        target=CausalVariable.BEARING_HEALTH,
        relationship_type=RelationshipType.DIRECT,
        evidence_source=EvidenceSource.SIMULATOR_EQUATION,
        mechanism=(
            "Bearing and lubrication failure equations reduce bearing "
            "health as severity increases."
        ),
        explanation=(
            "Failure severity directly modifies simulated bearing health "
            "in selected failure modes."
        ),
        limitations=_CONDITIONAL_LIMITATION,
    ),
    CausalRelationship(
        relationship_id="failure_severity_to_lubrication",
        source=CausalVariable.FAILURE_SEVERITY,
        target=CausalVariable.LUBRICATION_QUALITY,
        relationship_type=RelationshipType.DIRECT,
        evidence_source=EvidenceSource.SIMULATOR_EQUATION,
        mechanism=(
            "Lubrication quality is reduced by 0.75 * failure severity "
            "during lubrication failure."
        ),
        explanation=(
            "Increasing lubrication failure severity reduces simulated "
            "lubrication quality."
        ),
        limitations=_CONDITIONAL_LIMITATION,
    ),
    CausalRelationship(
        relationship_id="failure_severity_to_cooling",
        source=CausalVariable.FAILURE_SEVERITY,
        target=CausalVariable.COOLING_EFFECTIVENESS,
        relationship_type=RelationshipType.DIRECT,
        evidence_source=EvidenceSource.SIMULATOR_EQUATION,
        mechanism=(
            "Cooling effectiveness is reduced by 0.70 * failure severity "
            "during cooling failure."
        ),
        explanation=(
            "Increasing cooling failure severity reduces simulated "
            "cooling effectiveness."
        ),
        limitations=_CONDITIONAL_LIMITATION,
    ),
    CausalRelationship(
        relationship_id="failure_severity_to_load",
        source=CausalVariable.FAILURE_SEVERITY,
        target=CausalVariable.OPERATING_LOAD,
        relationship_type=RelationshipType.DIRECT,
        evidence_source=EvidenceSource.SIMULATOR_EQUATION,
        mechanism=(
            "Operating load increases by up to 0.30 * failure severity "
            "during overload."
        ),
        explanation=(
            "Increasing overload severity increases simulated operating load."
        ),
        limitations=(
            "The load is clipped at 1.0 and this effect applies only "
            "during overload."
        ),
    ),
    CausalRelationship(
        relationship_id="failure_severity_to_temperature",
        source=CausalVariable.FAILURE_SEVERITY,
        target=CausalVariable.TEMPERATURE,
        relationship_type=RelationshipType.DIRECT,
        evidence_source=EvidenceSource.SIMULATOR_EQUATION,
        mechanism=(
            "Mode-specific temperature increments depend directly "
            "on failure severity."
        ),
        explanation=(
            "Increasing failure severity contributes directly to "
            "simulated temperature."
        ),
        limitations=(
            "The contribution varies by failure mode; load and ambient "
            "temperature also influence reported temperature."
        ),
    ),
    CausalRelationship(
        relationship_id="failure_severity_to_vibration",
        source=CausalVariable.FAILURE_SEVERITY,
        target=CausalVariable.VIBRATION,
        relationship_type=RelationshipType.DIRECT,
        evidence_source=EvidenceSource.SIMULATOR_EQUATION,
        mechanism=(
            "Mode-specific vibration increments depend directly "
            "on failure severity."
        ),
        explanation=(
            "Increasing failure severity contributes directly to "
            "simulated vibration."
        ),
        limitations=(
            "Bearing health also contributes to vibration through "
            "a separate equation."
        ),
    ),
    CausalRelationship(
        relationship_id="failure_severity_to_current",
        source=CausalVariable.FAILURE_SEVERITY,
        target=CausalVariable.MOTOR_CURRENT,
        relationship_type=RelationshipType.DIRECT,
        evidence_source=EvidenceSource.SIMULATOR_EQUATION,
        mechanism=(
            "Mode-specific current increments depend directly "
            "on failure severity."
        ),
        explanation=(
            "Increasing failure severity contributes directly to "
            "simulated motor current."
        ),
        limitations=(
            "Operating load also contributes to motor current."
        ),
    ),

    # ---------------------------------------------------------
    # PRECURSOR SEVERITY -> MACHINE STATE AND SENSOR MEASUREMENTS
    # ---------------------------------------------------------
    CausalRelationship(
        relationship_id="precursor_severity_to_bearing_health",
        source=CausalVariable.PRECURSOR_SEVERITY,
        target=CausalVariable.BEARING_HEALTH,
        relationship_type=RelationshipType.DIRECT,
        evidence_source=EvidenceSource.SIMULATOR_EQUATION,
        mechanism=(
            "Bearing and lubrication precursor equations reduce "
            "bearing health."
        ),
        explanation=(
            "Increasing precursor severity reduces simulated bearing "
            "health in selected failure modes."
        ),
        limitations=_CONDITIONAL_LIMITATION,
    ),
    CausalRelationship(
        relationship_id="precursor_severity_to_lubrication",
        source=CausalVariable.PRECURSOR_SEVERITY,
        target=CausalVariable.LUBRICATION_QUALITY,
        relationship_type=RelationshipType.DIRECT,
        evidence_source=EvidenceSource.SIMULATOR_EQUATION,
        mechanism=(
            "Lubrication quality is reduced by 0.15 * precursor severity "
            "during lubrication failure."
        ),
        explanation=(
            "Increasing lubrication precursor severity reduces simulated "
            "lubrication quality."
        ),
        limitations=_CONDITIONAL_LIMITATION,
    ),
    CausalRelationship(
        relationship_id="precursor_severity_to_cooling",
        source=CausalVariable.PRECURSOR_SEVERITY,
        target=CausalVariable.COOLING_EFFECTIVENESS,
        relationship_type=RelationshipType.DIRECT,
        evidence_source=EvidenceSource.SIMULATOR_EQUATION,
        mechanism=(
            "Cooling effectiveness is reduced by 0.12 * precursor severity "
            "during cooling failure."
        ),
        explanation=(
            "Increasing cooling precursor severity reduces simulated "
            "cooling effectiveness."
        ),
        limitations=_CONDITIONAL_LIMITATION,
    ),
    CausalRelationship(
        relationship_id="precursor_severity_to_load",
        source=CausalVariable.PRECURSOR_SEVERITY,
        target=CausalVariable.OPERATING_LOAD,
        relationship_type=RelationshipType.DIRECT,
        evidence_source=EvidenceSource.SIMULATOR_EQUATION,
        mechanism=(
            "Operating load increases by up to 0.05 * precursor severity "
            "during overload."
        ),
        explanation=(
            "Increasing overload precursor severity increases simulated "
            "operating load."
        ),
        limitations=_CONDITIONAL_LIMITATION,
    ),
    CausalRelationship(
        relationship_id="precursor_severity_to_temperature",
        source=CausalVariable.PRECURSOR_SEVERITY,
        target=CausalVariable.TEMPERATURE,
        relationship_type=RelationshipType.DIRECT,
        evidence_source=EvidenceSource.SIMULATOR_EQUATION,
        mechanism=(
            "Mode-specific temperature increments depend directly "
            "on precursor severity."
        ),
        explanation=(
            "Pre-failure degradation contributes directly to simulated "
            "temperature before the defined failure onset."
        ),
        limitations=_CONDITIONAL_LIMITATION,
    ),
    CausalRelationship(
        relationship_id="precursor_severity_to_vibration",
        source=CausalVariable.PRECURSOR_SEVERITY,
        target=CausalVariable.VIBRATION,
        relationship_type=RelationshipType.DIRECT,
        evidence_source=EvidenceSource.SIMULATOR_EQUATION,
        mechanism=(
            "Mode-specific vibration increments depend directly "
            "on precursor severity."
        ),
        explanation=(
            "Pre-failure degradation contributes directly to simulated "
            "vibration before the defined failure onset."
        ),
        limitations=_CONDITIONAL_LIMITATION,
    ),
    CausalRelationship(
        relationship_id="precursor_severity_to_current",
        source=CausalVariable.PRECURSOR_SEVERITY,
        target=CausalVariable.MOTOR_CURRENT,
        relationship_type=RelationshipType.DIRECT,
        evidence_source=EvidenceSource.SIMULATOR_EQUATION,
        mechanism=(
            "Mode-specific current increments depend directly "
            "on precursor severity."
        ),
        explanation=(
            "Pre-failure degradation contributes directly to simulated "
            "motor current before the defined failure onset."
        ),
        limitations=_CONDITIONAL_LIMITATION,
    ),
)