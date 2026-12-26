"""Pairwise overlap scores used for duplicate and occlusion filtering."""

from __future__ import annotations

from track2gallery.structures import BoundingBox, Detection


def intersection_area(a: BoundingBox, b: BoundingBox) -> float:
    """Return the overlapping area of two half-open boxes, or 0 if they only touch."""

    left = max(a.x1, b.x1)
    top = max(a.y1, b.y1)
    right = min(a.x2, b.x2)
    bottom = min(a.y2, b.y2)
    width = right - left
    height = bottom - top
    if width <= 0.0 or height <= 0.0:
        return 0.0
    return width * height


def overlap_score(a: BoundingBox, b: BoundingBox) -> float:
    """Score how strongly two boxes cover each other.

    The score is the mean of the two intersection-over-self ratios. When the
    larger ratio is strictly above 0.4 and the smaller is strictly below 0.2,
    the legacy asymmetric rule assigns 0.7 instead.
    """

    inter = intersection_area(a, b)
    if inter <= 0.0:
        return 0.0
    ratio_a = inter / a.area
    ratio_b = inter / b.area
    larger = max(ratio_a, ratio_b)
    smaller = min(ratio_a, ratio_b)
    if larger > 0.4 and smaller < 0.2:
        return 0.7
    return (ratio_a + ratio_b) / 2.0


def select_duplicates(
    detections: list[Detection], threshold: float
) -> tuple[list[Detection], list[Detection]]:
    """Keep higher-confidence boxes and mark later boxes above the duplicate score."""

    ordered = sorted(detections, key=lambda item: (-item.confidence, item.detection_id))
    kept: list[Detection] = []
    rejected: list[Detection] = []
    for candidate in ordered:
        duplicate = any(
            overlap_score(candidate.bbox, existing.bbox) > threshold for existing in kept
        )
        if duplicate:
            rejected.append(candidate)
        else:
            kept.append(candidate)
    kept.sort(key=lambda item: item.detection_id)
    return kept, rejected


def overlapping_ids(detections: list[Detection], threshold: float) -> set[int]:
    """Return every detection that exceeds the overlap score with another box."""

    marked: set[int] = set()
    count = len(detections)
    for i in range(count):
        for j in range(i + 1, count):
            if overlap_score(detections[i].bbox, detections[j].bbox) > threshold:
                marked.add(detections[i].detection_id)
                marked.add(detections[j].detection_id)
    return marked
