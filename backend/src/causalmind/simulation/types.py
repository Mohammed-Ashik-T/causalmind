
from enum import StrEnum


class FailureMode(StrEnum):
    NORMAL = "normal"
    BEARING_DEGRADATION = "bearing_degradation"
    LUBRICATION_FAILURE = "lubrication_failure"
    COOLING_FAILURE = "cooling_failure"
    OVERLOAD = "overload"
