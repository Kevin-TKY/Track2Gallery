"""Validation rules for boxes, detections and tracking configuration."""

import math

import pytest

from track2gallery.config import TrackingConfig
from track2gallery.structures import BoundingBox, Detection, Tracklet


def test_box_center_keeps_fractional_coordinates() -> None:
    box = BoundingBox(0, 0, 3, 5)
    assert box.center == (1.5, 2.5)
    assert box.width == 3
    assert box.height == 5


@pytest.mark.parametrize(
    ("kwargs", "field"),
    [
        ({"x1": -1, "y1": 0, "x2": 10, "y2": 10}, "non-negative"),
        ({"x1": 0, "y1": 0, "x2": 0, "y2": 10}, "width"),
        ({"x1": 0, "y1": 5, "x2": 10, "y2": 5}, "height"),
        ({"x1": math.nan, "y1": 0, "x2": 10, "y2": 10}, "x1"),
        ({"x1": 0, "y1": math.inf, "x2": 10, "y2": 10}, "y1"),
    ],
)
def test_invalid_boxes(kwargs: dict[str, float], field: str) -> None:
    with pytest.raises(ValueError, match=field):
        BoundingBox(**kwargs)


def test_invalid_detection_fields() -> None:
    box = BoundingBox(0, 0, 10, 20)
    with pytest.raises(ValueError, match="detection_id"):
        Detection(-1, 0, box, 0.9)
    with pytest.raises(ValueError, match="frame_index"):
        Detection(1, -1, box, 0.9)
    with pytest.raises(ValueError, match="confidence"):
        Detection(1, 0, box, 1.1)
    with pytest.raises(ValueError, match="confidence"):
        Detection(1, 0, box, math.nan)


def test_tracklet_requires_increasing_frames() -> None:
    first = Detection(1, 0, BoundingBox(0, 0, 10, 20), 0.9)
    second = Detection(2, 0, BoundingBox(1, 0, 11, 20), 0.9)
    with pytest.raises(ValueError, match="strictly increasing"):
        Tracklet(1, [first, second])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_area": -1},
        {"max_distance": 0},
        {"min_aspect_ratio": 4.0, "max_aspect_ratio": 1.0},
        {"max_frame_gap": 0},
        {"min_tracklet_length": 0},
        {"overlap_threshold": 0.9, "duplicate_threshold": 0.85},
        {"duplicate_threshold": 1.1},
    ],
)
def test_invalid_tracking_config(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        TrackingConfig(**kwargs)
