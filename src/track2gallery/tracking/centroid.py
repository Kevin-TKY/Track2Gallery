"""Build short-term tracklets from filtered person detections."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

from track2gallery.config import TrackingConfig
from track2gallery.filtering.overlap import overlapping_ids, select_duplicates
from track2gallery.filtering.quality import fails_quality
from track2gallery.structures import Detection, TrackingResult, Tracklet


def _center_distance(a: Detection, b: Detection) -> float:
    ax, ay = a.bbox.center
    bx, by = b.bbox.center
    return math.hypot(ax - bx, ay - by)


def _validate_detections(detections: Sequence[Detection]) -> list[Detection]:
    copied: list[Detection] = []
    seen: set[int] = set()
    for item in detections:
        if not isinstance(item, Detection):
            raise ValueError("detections must contain Detection instances")
        if item.detection_id in seen:
            raise ValueError("detection_id values must be unique")
        seen.add(item.detection_id)
        copied.append(item)
    return copied


def build_tracklets(
    detections: Sequence[Detection],
    config: TrackingConfig | None = None,
) -> TrackingResult:
    """Filter detections and connect nearby boxes into short tracklets.

    Tracklet IDs start at 1 and increase in creation order. Rejected boxes are
    reported once with ``quality``, ``duplicate``, ``overlap`` or ``too_short``.
    """

    settings = TrackingConfig() if config is None else config
    if not isinstance(settings, TrackingConfig):
        raise ValueError("config must be a TrackingConfig")
    items = _validate_detections(detections)
    if not items:
        return TrackingResult(tracklets=[], rejected={})

    rejected: dict[int, str] = {}
    by_frame: dict[int, list[Detection]] = defaultdict(list)
    for detection in items:
        by_frame[detection.frame_index].append(detection)

    surviving: dict[int, list[Detection]] = {}
    for frame_index in sorted(by_frame):
        remaining: list[Detection] = []
        for detection in by_frame[frame_index]:
            if fails_quality(detection, settings):
                rejected[detection.detection_id] = "quality"
            else:
                remaining.append(detection)
        kept, duplicates = select_duplicates(remaining, settings.duplicate_threshold)
        for detection in duplicates:
            rejected[detection.detection_id] = "duplicate"
        occluded = overlapping_ids(kept, settings.overlap_threshold)
        survivors: list[Detection] = []
        for detection in kept:
            if detection.detection_id in occluded:
                rejected[detection.detection_id] = "overlap"
            else:
                survivors.append(detection)
        if survivors:
            surviving[frame_index] = survivors

    return track_detections_from_frames(surviving, settings, rejected)


def track_detections(
    detections: Sequence[Detection],
    config: TrackingConfig | None = None,
) -> TrackingResult:
    """Connect already filtered detections into short tracklets.

    This path does not apply area, aspect-ratio, duplicate or overlap filters.
    """

    settings = TrackingConfig() if config is None else config
    if not isinstance(settings, TrackingConfig):
        raise ValueError("config must be a TrackingConfig")
    items = _validate_detections(detections)
    if not items:
        return TrackingResult(tracklets=[], rejected={})
    by_frame: dict[int, list[Detection]] = defaultdict(list)
    for detection in items:
        by_frame[detection.frame_index].append(detection)
    return track_detections_from_frames(by_frame, settings, {})


def track_detections_from_frames(
    surviving: dict[int, list[Detection]],
    settings: TrackingConfig,
    rejected: dict[int, str],
) -> TrackingResult:
    """Shared centroid tracker used by both legacy and dual-NMS flows."""

    tracklets: list[Tracklet] = []
    next_id = 1
    for frame_index in sorted(surviving):
        unused = {detection.detection_id: detection for detection in surviving[frame_index]}
        for tracklet in tracklets:
            last = tracklet.detections[-1]
            gap = frame_index - last.frame_index
            if gap < 1 or gap > settings.max_frame_gap:
                continue
            best: Detection | None = None
            best_distance: float | None = None
            for detection in unused.values():
                distance = _center_distance(last, detection)
                if distance >= settings.max_distance:
                    continue
                if (
                    best is None
                    or distance < best_distance
                    or (
                        distance == best_distance and detection.detection_id < best.detection_id
                    )
                ):
                    best = detection
                    best_distance = distance
            if best is not None:
                tracklet.detections.append(best)
                del unused[best.detection_id]
        for detection_id in sorted(unused):
            tracklets.append(Tracklet(next_id, [unused[detection_id]]))
            next_id += 1

    kept_tracklets: list[Tracklet] = []
    for tracklet in tracklets:
        if len(tracklet.detections) < settings.min_tracklet_length:
            for detection in tracklet.detections:
                rejected[detection.detection_id] = "too_short"
        else:
            kept_tracklets.append(tracklet)
    return TrackingResult(tracklets=kept_tracklets, rejected=rejected)
