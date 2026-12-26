"""Core detection and tracking records for one video."""

from __future__ import annotations

import math
from dataclasses import dataclass


def _require_finite_number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be a finite number")
    return number


def _require_non_negative_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be a non-negative integer")
    if value < 0:
        raise ValueError(f"{field} must be a non-negative integer")
    return value


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned box with inclusive top-left and exclusive bottom-right."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        x1 = _require_finite_number(self.x1, "x1")
        y1 = _require_finite_number(self.y1, "y1")
        x2 = _require_finite_number(self.x2, "x2")
        y2 = _require_finite_number(self.y2, "y2")
        object.__setattr__(self, "x1", x1)
        object.__setattr__(self, "y1", y1)
        object.__setattr__(self, "x2", x2)
        object.__setattr__(self, "y2", y2)
        if x1 < 0 or y1 < 0 or x2 < 0 or y2 < 0:
            raise ValueError("bounding box coordinates must be non-negative")
        if x2 <= x1:
            raise ValueError("bounding box width must be positive")
        if y2 <= y1:
            raise ValueError("bounding box height must be positive")

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def aspect_ratio(self) -> float:
        return self.height / self.width

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)


@dataclass(frozen=True)
class Detection:
    """One person box in a single video."""

    detection_id: int
    frame_index: int
    bbox: BoundingBox
    confidence: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "detection_id", _require_non_negative_int(self.detection_id, "detection_id")
        )
        object.__setattr__(
            self, "frame_index", _require_non_negative_int(self.frame_index, "frame_index")
        )
        if not isinstance(self.bbox, BoundingBox):
            raise ValueError("bbox must be a BoundingBox")
        confidence = _require_finite_number(self.confidence, "confidence")
        if confidence < 0.0 or confidence > 1.0:
            raise ValueError("confidence must be between 0 and 1")
        object.__setattr__(self, "confidence", confidence)


@dataclass
class Tracklet:
    """A short sequence of detections that belong to one temporary track."""

    tracklet_id: int
    detections: list[Detection]

    def __post_init__(self) -> None:
        if isinstance(self.tracklet_id, bool) or not isinstance(self.tracklet_id, int):
            raise ValueError("tracklet_id must be a positive integer")
        if self.tracklet_id < 1:
            raise ValueError("tracklet_id must be a positive integer")
        if not self.detections:
            raise ValueError("tracklet detections must be non-empty")
        previous = -1
        seen: set[int] = set()
        for detection in self.detections:
            if not isinstance(detection, Detection):
                raise ValueError("tracklet detections must be Detection instances")
            if detection.detection_id in seen:
                raise ValueError("tracklet detections must use unique detection_id values")
            if detection.frame_index <= previous:
                raise ValueError("tracklet frames must be strictly increasing")
            seen.add(detection.detection_id)
            previous = detection.frame_index

    @property
    def start_frame(self) -> int:
        return self.detections[0].frame_index

    @property
    def end_frame(self) -> int:
        return self.detections[-1].frame_index


@dataclass
class TrackingResult:
    """Tracklets that survived filtering, plus rejected detection reasons."""

    tracklets: list[Tracklet]
    rejected: dict[int, str]


@dataclass
class Identity:
    """Tracklets assigned to one local person identity in a single video."""

    identity_id: int
    tracklets: list[Tracklet]

    def __post_init__(self) -> None:
        if isinstance(self.identity_id, bool) or not isinstance(self.identity_id, int):
            raise ValueError("identity_id must be a positive integer")
        if self.identity_id < 1:
            raise ValueError("identity_id must be a positive integer")
        if not self.tracklets:
            raise ValueError("identity tracklets must be non-empty")

    @property
    def label(self) -> str:
        """Zero-padded identity folder name with at least four digits."""

        return f"{self.identity_id:04d}"


@dataclass(frozen=True)
class AssociationDecision:
    """One greedy linking decision for a newly processed tracklet."""

    tracklet_id: int
    identity_id: str
    best_tail_tracklet_id: int | None
    best_score: float | None
    threshold: float
    reason: str


@dataclass
class AssociationResult:
    """Identities in creation order and decisions in processing order."""

    identities: list[Identity]
    decisions: list[AssociationDecision]
