
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ThresholdRule:
    """An upper and/or lower limit for one sensor measurement."""

    column: str
    lower: float | None = None
    upper: float | None = None

    def __post_init__(self) -> None:
        if not self.column.strip():
            raise ValueError("Threshold column cannot be empty.")

        if self.lower is None and self.upper is None:
            raise ValueError(
                "At least one of lower or upper must be provided."
            )

        if (
            self.lower is not None
            and self.upper is not None
            and self.lower >= self.upper
        ):
            raise ValueError(
                "Lower threshold must be less than upper threshold."
            )
