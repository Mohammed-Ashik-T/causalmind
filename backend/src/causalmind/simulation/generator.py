
import numpy as np
import pandas as pd

from causalmind.simulation.config import SimulatorConfig
from causalmind.simulation.motor_bearing import MotorBearingModel
from causalmind.simulation.types import FailureMode


class MotorBearingSimulator:
    """Generate reproducible motor and bearing sensor datasets."""

    def __init__(self, config: SimulatorConfig | None = None) -> None:
        self.config = config or SimulatorConfig()
        self.model = MotorBearingModel(self.config)

    def run(
        self,
        failure_mode: FailureMode | str = FailureMode.NORMAL,
        seed: int = 42,
    ) -> pd.DataFrame:
        """Run a simulation and return sensor readings with ground truth."""

        try:
            mode = FailureMode(failure_mode)
        except ValueError as exc:
            valid_modes = ", ".join(item.value for item in FailureMode)
            raise ValueError(
                f"Unsupported failure_mode. Choose one of: {valid_modes}"
            ) from exc

        rng = np.random.default_rng(seed)

        times = np.arange(
            0.0,
            self.config.duration_seconds,
            self.config.sample_interval_seconds,
        )

        records: list[dict[str, float | int | str | bool]] = []

        for elapsed_seconds in times:
            severity = (
                self.model._failure_severity(float(elapsed_seconds))
                if mode != FailureMode.NORMAL
                else 0.0
            )

            state = self.model.calculate_state(
                elapsed_seconds=float(elapsed_seconds),
                failure_mode=mode,
                rng=rng,
            )

            records.append(
                {
                    "time_seconds": float(elapsed_seconds),
                    "temperature_c": state.temperature_c,
                    "vibration_mm_s": state.vibration_mm_s,
                    "motor_current_a": state.current_a,
                    "operating_load": state.load,
                    "lubrication_quality": state.lubrication_quality,
                    "cooling_effectiveness": state.cooling_effectiveness,
                    "bearing_health": state.bearing_health,
                    "failure_mode": mode.value,
                    "failure_severity": severity,
                    "failure_active": severity >= 0.2,
                    "anomaly_label": int(severity >= 0.2),
                }
            )

        return pd.DataFrame.from_records(records)
