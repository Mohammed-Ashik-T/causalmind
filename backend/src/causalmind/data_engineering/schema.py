
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ColumnSpec:
    name: str
    description: str
    minimum: float | None = None
    maximum: float | None = None
    nullable: bool = False


# Sensor measurements and normalized machine state.
NUMERIC_COLUMNS: dict[str, ColumnSpec] = {
    "time_seconds": ColumnSpec(
        name="time_seconds",
        description="Elapsed simulation time in seconds",
        minimum=0.0,
    ),
    "temperature_c": ColumnSpec(
        name="temperature_c",
        description="Machine temperature in degrees Celsius",
        minimum=0.0,
        maximum=250.0,
    ),
    "vibration_mm_s": ColumnSpec(
        name="vibration_mm_s",
        description="Machine vibration velocity in mm/s",
        minimum=0.0,
        maximum=100.0,
    ),
    "motor_current_a": ColumnSpec(
        name="motor_current_a",
        description="Motor electrical current in amperes",
        minimum=0.0,
        maximum=500.0,
    ),
    "operating_load": ColumnSpec(
        name="operating_load",
        description="Normalized operating load",
        minimum=0.0,
        maximum=1.0,
    ),
    "lubrication_quality": ColumnSpec(
        name="lubrication_quality",
        description="Normalized lubrication quality",
        minimum=0.0,
        maximum=1.0,
    ),
    "cooling_effectiveness": ColumnSpec(
        name="cooling_effectiveness",
        description="Normalized cooling effectiveness",
        minimum=0.0,
        maximum=1.0,
    ),
    "bearing_health": ColumnSpec(
        name="bearing_health",
        description="Normalized bearing health",
        minimum=0.0,
        maximum=1.0,
    ),
    "failure_severity": ColumnSpec(
        name="failure_severity",
        description="Ground-truth failure severity",
        minimum=0.0,
        maximum=1.0,
    ),
}

BOOLEAN_COLUMNS = (
    "failure_active",
)

INTEGER_COLUMNS = (
    "anomaly_label",
)

CATEGORICAL_COLUMNS = (
    "failure_mode",
)

REQUIRED_COLUMNS = (
    *NUMERIC_COLUMNS.keys(),
    *CATEGORICAL_COLUMNS,
    *BOOLEAN_COLUMNS,
    *INTEGER_COLUMNS,
)

VALID_FAILURE_MODES = {
    "normal",
    "bearing_degradation",
    "lubrication_failure",
    "cooling_failure",
    "overload",
}

ANOMALY_THRESHOLD = 0.2
