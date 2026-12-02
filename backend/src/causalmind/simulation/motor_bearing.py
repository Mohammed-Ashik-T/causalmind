
from dataclasses import dataclass

import numpy as np

from causalmind.simulation.config import SimulatorConfig
from causalmind.simulation.types import FailureMode


@dataclass(slots=True)
class MachineState:
    """Internal state of the simulated motor and bearing."""

    temperature_c: float
    vibration_mm_s: float
    current_a: float
    load: float
    lubrication_quality: float
    cooling_effectiveness: float
    bearing_health: float


class MotorBearingModel:
    """Physics-inspired model for an industrial motor and bearing."""

    def __init__(self, config: SimulatorConfig) -> None:
        self.config = config

    def calculate_state(
        self,
        elapsed_seconds: float,
        failure_mode: FailureMode,
        rng: np.random.Generator,
    ) -> MachineState:
        """Calculate machine state at a given simulation time."""

        cfg = self.config

        severity = self._failure_severity(elapsed_seconds)
        precursor = self._precursor_severity(elapsed_seconds)

        load = cfg.base_load
        lubrication = 1.0
        cooling = 1.0
        bearing_health = 1.0

        temperature_increase = 0.0
        vibration_increase = 0.0
        current_increase = 0.0

        # ---------------------------------------------------------
        # PRE-FAILURE DEGRADATION
        # ---------------------------------------------------------
        # These signals begin before the defined failure onset.
        # They represent gradual deterioration, not confirmed failure.
        # ---------------------------------------------------------

        if failure_mode == FailureMode.BEARING_DEGRADATION:
            bearing_health = 1.0 - 0.08 * precursor
            vibration_increase += 0.60 * precursor
            temperature_increase += 3.0 * precursor
            current_increase += 0.30 * precursor

        elif failure_mode == FailureMode.LUBRICATION_FAILURE:
            lubrication = 1.0 - 0.15 * precursor
            bearing_health = 1.0 - 0.05 * precursor
            vibration_increase += 0.50 * precursor
            temperature_increase += 3.5 * precursor
            current_increase += 0.40 * precursor

        elif failure_mode == FailureMode.COOLING_FAILURE:
            cooling = 1.0 - 0.12 * precursor
            temperature_increase += 5.0 * precursor
            vibration_increase += 0.10 * precursor
            current_increase += 0.30 * precursor

        elif failure_mode == FailureMode.OVERLOAD:
            load = min(
                1.0,
                cfg.base_load + 0.05 * precursor,
            )
            current_increase += 1.0 * precursor
            temperature_increase += 3.0 * precursor
            vibration_increase += 0.20 * precursor

        # ---------------------------------------------------------
        # FAILURE PROGRESSION
        # ---------------------------------------------------------

        if failure_mode == FailureMode.BEARING_DEGRADATION:
            bearing_health = min(
                bearing_health,
                1.0 - 0.55 * severity,
            )
            vibration_increase += 3.0 * severity
            temperature_increase += 16.0 * severity
            current_increase += 1.5 * severity

        elif failure_mode == FailureMode.LUBRICATION_FAILURE:
            lubrication = min(
                lubrication,
                1.0 - 0.75 * severity,
            )
            bearing_health = min(
                bearing_health,
                1.0 - 0.30 * severity,
            )
            vibration_increase += 3.5 * severity
            temperature_increase += 22.0 * severity
            current_increase += 2.0 * severity

        elif failure_mode == FailureMode.COOLING_FAILURE:
            cooling = min(
                cooling,
                1.0 - 0.70 * severity,
            )
            temperature_increase += 35.0 * severity
            vibration_increase += 0.4 * severity
            current_increase += 0.8 * severity

        elif failure_mode == FailureMode.OVERLOAD:
            load = min(
                1.0,
                cfg.base_load + 0.30 * severity,
            )
            current_increase += 8.0 * severity
            temperature_increase += 25.0 * severity
            vibration_increase += 1.2 * severity

        # ---------------------------------------------------------
        # SENSOR MEASUREMENTS
        # ---------------------------------------------------------

        temperature = (
            cfg.base_temperature_c
            + 8.0 * (load - cfg.base_load)
            + temperature_increase
            + rng.normal(
                0.0,
                cfg.sensor_noise_temperature,
            )
        )

        vibration = (
            cfg.base_vibration_mm_s
            + vibration_increase
            + 1.5 * max(
                0.0,
                1.0 - bearing_health,
            )
            + rng.normal(
                0.0,
                cfg.sensor_noise_vibration,
            )
        )

        current = (
            cfg.base_current_a
            + 5.0 * (load - cfg.base_load)
            + current_increase
            + rng.normal(
                0.0,
                cfg.sensor_noise_current,
            )
        )

        return MachineState(
            temperature_c=max(
                cfg.ambient_temperature_c,
                temperature,
            ),
            vibration_mm_s=max(
                0.0,
                vibration,
            ),
            current_a=max(
                0.0,
                current,
            ),
            load=float(
                np.clip(load, 0.0, 1.0)
            ),
            lubrication_quality=float(
                np.clip(lubrication, 0.0, 1.0)
            ),
            cooling_effectiveness=float(
                np.clip(cooling, 0.0, 1.0)
            ),
            bearing_health=float(
                np.clip(bearing_health, 0.0, 1.0)
            ),
        )

    def _precursor_severity(
        self,
        elapsed_seconds: float,
    ) -> float:
        """Return gradual pre-failure degradation from 0 to 1."""

        failure_start = self.config.failure_start_seconds

        precursor_duration = (
            self.config.precursor_duration_seconds
        )

        if failure_start <= 0:
            return 0.0

        precursor_start = (
            failure_start - precursor_duration
        )

        if elapsed_seconds < precursor_start:
            return 0.0

        progress = (
            elapsed_seconds - precursor_start
        ) / precursor_duration

        return float(
            np.clip(progress, 0.0, 1.0)
        )

    def _failure_severity(
        self,
        elapsed_seconds: float,
    ) -> float:
        """Return a gradual failure severity from 0 to 1."""

        cfg = self.config

        if elapsed_seconds < cfg.failure_start_seconds:
            return 0.0

        progress = (
            elapsed_seconds - cfg.failure_start_seconds
        ) / cfg.failure_ramp_seconds

        return float(
            np.clip(progress, 0.0, 1.0)
        )
