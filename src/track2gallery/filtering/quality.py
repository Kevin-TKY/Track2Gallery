"""Reject detections whose size or aspect ratio is outside the configured range."""

from __future__ import annotations

from track2gallery.config import TrackingConfig
from track2gallery.structures import Detection


def fails_quality(detection: Detection, config: TrackingConfig) -> bool:
    """Return True when area or height/width is outside the inclusive limits."""

    box = detection.bbox
    if box.area < config.min_area:
        return True
    aspect = box.aspect_ratio
    return aspect < config.min_aspect_ratio or aspect > config.max_aspect_ratio
