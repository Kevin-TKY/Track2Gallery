"""Unit tests for centroid tracklet construction."""

from __future__ import annotations

import random

import pytest

from track2gallery.config import TrackingConfig
from track2gallery.structures import BoundingBox, Detection
from track2gallery.tracking.centroid import build_tracklets


def _det(
    detection_id: int,
    frame_index: int,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    confidence: float = 0.9,
) -> Detection:
    return Detection(detection_id, frame_index, BoundingBox(x1, y1, x2, y2), confidence)


def _person(
    detection_id: int, frame_index: int, x: float, confidence: float = 0.9
) -> Detection:
    return _det(detection_id, frame_index, x, 20, x + 100, 260, confidence)


def test_empty_input_returns_empty_result() -> None:
    result = build_tracklets([])
    assert result.tracklets == []
    assert result.rejected == {}


def test_all_boxes_rejected_by_quality() -> None:
    result = build_tracklets([_det(1, 0, 0, 0, 10, 20), _det(2, 1, 0, 0, 10, 20)])
    assert result.tracklets == []
    assert result.rejected == {1: "quality", 2: "quality"}


def test_single_frame_is_too_short() -> None:
    result = build_tracklets([_person(1, 0, 100)])
    assert result.tracklets == []
    assert result.rejected == {1: "too_short"}


def test_last_frame_can_start_or_extend_a_tracklet() -> None:
    started = build_tracklets([_person(1, 8, 100), _person(2, 9, 105)])
    assert [d.detection_id for d in started.tracklets[0].detections] == [1, 2]
    continued = build_tracklets([_person(1, 0, 100), _person(2, 1, 105), _person(3, 4, 110)])
    assert [d.detection_id for d in continued.tracklets[0].detections] == [1, 2, 3]
    assert continued.tracklets[0].end_frame == 4


def test_invalid_inputs_are_rejected() -> None:
    box = BoundingBox(100, 20, 200, 260)
    with pytest.raises(ValueError, match="unique"):
        build_tracklets([Detection(1, 0, box, 0.9), Detection(1, 1, box, 0.8)])
    with pytest.raises(ValueError, match="Detection"):
        build_tracklets(["bad"])  # type: ignore[list-item]


def test_score_equal_to_overlap_threshold_is_kept() -> None:
    result = build_tracklets(
        [
            _det(1, 0, 0, 0, 100, 240),
            _det(2, 0, 75, 0, 175, 240),
            _det(3, 1, 0, 0, 100, 240),
            _det(4, 1, 75, 0, 175, 240),
        ]
    )
    assert result.rejected == {}
    assert len(result.tracklets) == 2


def test_score_equal_to_duplicate_threshold_is_treated_as_overlap() -> None:
    result = build_tracklets(
        [
            _det(1, 0, 0, 0, 100, 240, 0.95),
            _det(2, 0, 15, 0, 115, 240, 0.90),
        ]
    )
    assert result.tracklets == []
    assert result.rejected == {1: "overlap", 2: "overlap"}


def test_complete_overlap_keeps_higher_confidence() -> None:
    result = build_tracklets(
        [
            _person(1, 0, 100, 0.80),
            _person(2, 0, 100, 0.95),
            _person(3, 1, 100, 0.90),
        ]
    )
    assert result.rejected[1] == "duplicate"
    assert [d.detection_id for d in result.tracklets[0].detections] == [2, 3]


def test_equal_confidence_duplicate_keeps_smaller_id() -> None:
    result = build_tracklets(
        [
            _person(2, 0, 100, 0.90),
            _person(1, 0, 100, 0.90),
            _person(3, 1, 102, 0.90),
        ]
    )
    assert result.rejected[2] == "duplicate"
    assert [d.detection_id for d in result.tracklets[0].detections] == [1, 3]


def test_edge_contact_does_not_count_as_overlap() -> None:
    result = build_tracklets(
        [
            _det(1, 0, 0, 0, 100, 240),
            _det(2, 0, 100, 0, 200, 240),
            _det(3, 1, 0, 0, 100, 240),
            _det(4, 1, 100, 0, 200, 240),
        ]
    )
    assert result.rejected == {}
    assert len(result.tracklets) == 2


def test_asymmetric_occlusion_rejects_both_boxes() -> None:
    result = build_tracklets(
        [
            _det(1, 0, 0, 0, 100, 240),
            _det(2, 0, 0, 0, 200, 610),
        ]
    )
    assert result.rejected == {1: "overlap", 2: "overlap"}


def test_chain_occlusion_marks_every_compared_box() -> None:
    result = build_tracklets(
        [
            _det(1, 0, 0, 0, 100, 240),
            _det(2, 0, 60, 0, 160, 240),
            _det(3, 0, 120, 0, 220, 240),
        ]
    )
    assert result.rejected == {1: "overlap", 2: "overlap", 3: "overlap"}


def test_distance_equal_to_limit_does_not_connect() -> None:
    result = build_tracklets(
        [
            _det(1, 0, 50, 20, 150, 260),
            _det(2, 1, 110, 20, 210, 260),
        ]
    )
    assert result.tracklets == []
    assert result.rejected == {1: "too_short", 2: "too_short"}


def test_two_tracklets_competing_for_one_box() -> None:
    result = build_tracklets(
        [
            _person(1, 0, 100),
            _person(2, 0, 250),
            _person(3, 1, 108),
            _person(4, 2, 110),
            _person(5, 2, 255),
        ]
    )
    ids = [[d.detection_id for d in tracklet.detections] for tracklet in result.tracklets]
    assert ids == [[1, 3, 4], [2, 5]]


def test_equal_distance_prefers_smaller_detection_id() -> None:
    result = build_tracklets(
        [
            _person(1, 0, 150),
            _person(3, 1, 205),
            _person(2, 1, 95),
            _person(4, 2, 95),
        ]
    )
    # Centers: first box 200, candidates 145 and 255, both distance 55.
    assert [d.detection_id for d in result.tracklets[0].detections] == [1, 2, 4]
    assert result.rejected[3] == "too_short"


def test_overriding_config_changes_the_result() -> None:
    detections = [_person(1, 0, 100), _person(2, 1, 105)]
    default = build_tracklets(detections)
    relaxed = build_tracklets(detections, TrackingConfig(min_tracklet_length=1))
    assert default.rejected == {}
    assert len(default.tracklets) == 1
    short = build_tracklets([_person(1, 0, 100)], TrackingConfig(min_tracklet_length=1))
    assert len(short.tracklets) == 1
    assert relaxed.tracklets[0].tracklet_id == 1


def test_does_not_mutate_caller_detections() -> None:
    detections = [_person(2, 1, 110), _person(1, 0, 100)]
    snapshot = list(detections)
    build_tracklets(detections)
    assert detections == snapshot


def test_reordered_input_is_stable() -> None:
    detections = [
        _person(1, 0, 100),
        _person(2, 0, 340),
        _person(3, 1, 110),
        _person(5, 1, 330),
        _person(8, 4, 145),
        _person(9, 4, 300),
        _person(11, 8, 145),
        _person(13, 9, 150),
    ]
    expected = build_tracklets(detections)
    reversed_result = build_tracklets(list(reversed(detections)))
    shuffled = list(detections)
    random.Random(7).shuffle(shuffled)
    shuffled_result = build_tracklets(shuffled)
    assert [
        [d.detection_id for d in tracklet.detections] for tracklet in expected.tracklets
    ] == [
        [d.detection_id for d in tracklet.detections] for tracklet in reversed_result.tracklets
    ]
    assert expected.rejected == shuffled_result.rejected
