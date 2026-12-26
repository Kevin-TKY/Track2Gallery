"""Unit tests for quality, duplicate and occlusion scores."""

from track2gallery.config import TrackingConfig
from track2gallery.filtering.overlap import overlap_score
from track2gallery.filtering.quality import fails_quality
from track2gallery.structures import BoundingBox, Detection


def _box(x1: float, y1: float, x2: float, y2: float) -> BoundingBox:
    return BoundingBox(x1, y1, x2, y2)


def test_quality_keeps_threshold_area_and_aspect_bounds() -> None:
    config = TrackingConfig()
    kept = Detection(1, 0, _box(0, 0, 100, 240), 0.9)
    assert kept.bbox.area == 24000
    assert not fails_quality(kept, config)
    too_small = Detection(2, 0, _box(0, 0, 40, 80), 0.9)
    assert fails_quality(too_small, config)
    too_square = Detection(3, 0, _box(0, 0, 200, 240), 0.9)
    assert fails_quality(too_square, config)


def test_edge_contact_and_complete_overlap_scores() -> None:
    left = _box(0, 0, 100, 240)
    touching = _box(100, 0, 200, 240)
    assert overlap_score(left, touching) == 0.0
    assert overlap_score(left, left) == 1.0


def test_overlap_score_at_configured_boundaries() -> None:
    base = _box(0, 0, 100, 240)
    quarter = _box(75, 0, 175, 240)
    high = _box(15, 0, 115, 240)
    assert overlap_score(base, quarter) == 0.25
    assert overlap_score(base, high) == 0.85


def test_asymmetric_occlusion_uses_legacy_score() -> None:
    small = _box(0, 0, 100, 240)
    large = _box(0, 0, 200, 610)
    assert overlap_score(small, large) == 0.7
