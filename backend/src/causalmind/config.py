
from dataclasses import dataclass

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "CausalMind"
    app_version: str = "0.1.0"
    database_url: str | None = None
    cors_origins: list[str] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]


settings = Settings()


@dataclass(frozen=True, slots=True)
class SimulatorConfig:
    """Configuration for motor and bearing simulation."""

    duration_seconds: int = 3600
    sample_interval_seconds: float = 1.0

    failure_start_seconds: int = 1200
    failure_ramp_seconds: int = 1200
    precursor_duration_seconds: float = 300.0

    ambient_temperature_c: float = 25.0
    base_temperature_c: float = 55.0
    base_vibration_mm_s: float = 1.5
    base_current_a: float = 12.0
    base_load: float = 0.65

    sensor_noise_temperature: float = 0.8
    sensor_noise_vibration: float = 0.12
    sensor_noise_current: float = 0.25

    def __post_init__(self) -> None:
        if self.duration_seconds <= 0:
            raise ValueError("duration_seconds must be positive")

        if self.sample_interval_seconds <= 0:
            raise ValueError("sample_interval_seconds must be positive")

        if self.failure_start_seconds < 0:
            raise ValueError("failure_start_seconds cannot be negative")

        if self.failure_ramp_seconds <= 0:
            raise ValueError("failure_ramp_seconds must be positive")

        if self.precursor_duration_seconds <= 0:
            raise ValueError("precursor_duration_seconds must be positive")

        if not 0.0 <= self.base_load <= 1.0:
            raise ValueError("base_load must be between 0 and 1")
