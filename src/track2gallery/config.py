"""Default tracking parameters and validation."""

from __future__ import annotations

import math
from dataclasses import dataclass


def _finite(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be a finite number")
    return number


def _positive_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field} must be a positive integer")
    return value


@dataclass(frozen=True)
class TrackingConfig:
    """Centroid-matching defaults for tracklet building."""

    max_distance: float = 60.0
    max_frame_gap: int = 3
    min_tracklet_length: int = 2

    def __post_init__(self) -> None:
        max_distance = _finite(self.max_distance, "max_distance")
        if max_distance <= 0:
            raise ValueError("max_distance must be positive")
        object.__setattr__(self, "max_distance", max_distance)
        object.__setattr__(
            self, "max_frame_gap", _positive_int(self.max_frame_gap, "max_frame_gap")
        )
        object.__setattr__(
            self,
            "min_tracklet_length",
            _positive_int(self.min_tracklet_length, "min_tracklet_length"),
        )
