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
    """Quality, overlap and centroid-matching defaults for tracklet building."""

    min_area: float = 24000
    min_aspect_ratio: float = 1.3
    max_aspect_ratio: float = 3.5
    duplicate_threshold: float = 0.85
    overlap_threshold: float = 0.25
    max_distance: float = 60.0
    max_frame_gap: int = 3
    min_tracklet_length: int = 2

    def __post_init__(self) -> None:
        min_area = _finite(self.min_area, "min_area")
        if min_area < 0:
            raise ValueError("min_area must be non-negative")
        min_aspect = _finite(self.min_aspect_ratio, "min_aspect_ratio")
        max_aspect = _finite(self.max_aspect_ratio, "max_aspect_ratio")
        if min_aspect <= 0 or max_aspect <= 0:
            raise ValueError("aspect ratio bounds must be positive")
        if min_aspect > max_aspect:
            raise ValueError("min_aspect_ratio must not exceed max_aspect_ratio")
        duplicate = _finite(self.duplicate_threshold, "duplicate_threshold")
        overlap = _finite(self.overlap_threshold, "overlap_threshold")
        if not (0.0 <= overlap < duplicate <= 1.0):
            raise ValueError(
                "overlap_threshold and duplicate_threshold must satisfy "
                "0 <= overlap_threshold < duplicate_threshold <= 1"
            )
        max_distance = _finite(self.max_distance, "max_distance")
        if max_distance <= 0:
            raise ValueError("max_distance must be positive")
        object.__setattr__(self, "min_area", min_area)
        object.__setattr__(self, "min_aspect_ratio", min_aspect)
        object.__setattr__(self, "max_aspect_ratio", max_aspect)
        object.__setattr__(self, "duplicate_threshold", duplicate)
        object.__setattr__(self, "overlap_threshold", overlap)
        object.__setattr__(self, "max_distance", max_distance)
        object.__setattr__(
            self, "max_frame_gap", _positive_int(self.max_frame_gap, "max_frame_gap")
        )
        object.__setattr__(
            self,
            "min_tracklet_length",
            _positive_int(self.min_tracklet_length, "min_tracklet_length"),
        )
