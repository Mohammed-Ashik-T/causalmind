
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class FeatureConfig:
    """
    Configuration for causal and ML feature engineering.

    All rolling features use historical observations only.
    """

    rolling_windows: tuple[int, ...] = (10, 30, 60)

    def __post_init__(self) -> None:
        if not self.rolling_windows:
            raise ValueError(
                "At least one rolling window is required."
            )

        if any(window <= 1 for window in self.rolling_windows):
            raise ValueError(
                "Rolling windows must be greater than 1."
            )

        if tuple(sorted(set(self.rolling_windows))) != (
            self.rolling_windows
        ):
            raise ValueError(
                "Rolling windows must be unique and ascending."
            )

    @property
    def maximum_window(self) -> int:
        return max(self.rolling_windows)
