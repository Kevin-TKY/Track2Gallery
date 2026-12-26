"""Unit tests for greedy tracklet association."""

from __future__ import annotations

import math

import pytest

from track2gallery.association import associate_tracklets
from track2gallery.structures import BoundingBox, Detection, Tracklet


def _tracklet(tracklet_id: int, start: int, end: int, det_base: int | None = None) -> Tracklet:
    base = tracklet_id * 10 if det_base is None else det_base
    box = BoundingBox(100, 20, 200, 260)
    detections = [
        Detection(base, start, box, 0.9),
        Detection(base + 1, end, box, 0.9),
    ]
    if start == end:
        detections = [Detection(base, start, box, 0.9)]
    return Tracklet(tracklet_id, detections)


def test_empty_association() -> None:
    result = associate_tracklets([], lambda _a, _b: 1.0, threshold=0.58)
    assert result.identities == []
    assert result.decisions == []


def test_same_start_frame_creates_separate_identities() -> None:
    result = associate_tracklets(
        [_tracklet(2, 0, 3), _tracklet(1, 0, 2)],
        lambda _a, _b: 0.99,
        threshold=0.58,
    )
    assert [item.label for item in result.identities] == ["0001", "0002"]
    assert [item.reason for item in result.decisions] == ["no_candidate", "no_candidate"]


def test_tail_cannot_be_reused_after_match() -> None:
    scores = {(1, 2): 0.9, (1, 3): 0.95, (2, 3): 0.2}

    def score(previous: Detection, current: Detection) -> float:
        key = (previous.detection_id // 10, current.detection_id // 10)
        if key not in scores:
            raise AssertionError(f"unexpected score lookup {key}")
        return scores[key]

    result = associate_tracklets(
        [_tracklet(1, 0, 1), _tracklet(2, 3, 4), _tracklet(3, 6, 7)],
        score,
        threshold=0.58,
    )
    assert [tracklet.tracklet_id for tracklet in result.identities[0].tracklets] == [1, 2]
    assert result.decisions[2].reason == "below_threshold"
    assert result.decisions[2].best_tail_tracklet_id == 2


def test_skipped_tracklet_ids_are_preserved() -> None:
    result = associate_tracklets(
        [_tracklet(8, 0, 1), _tracklet(3, 4, 5)],
        lambda _a, _b: 0.1,
        threshold=0.58,
    )
    assert [item.tracklets[0].tracklet_id for item in result.identities] == [8, 3]
    assert [item.identity_id for item in result.decisions] == ["0001", "0002"]


def test_invalid_association_inputs() -> None:
    box = BoundingBox(100, 20, 200, 260)
    first = Tracklet(1, [Detection(1, 0, box, 0.9), Detection(2, 2, box, 0.9)])
    duplicate_id = Tracklet(1, [Detection(3, 4, box, 0.9), Detection(4, 5, box, 0.9)])
    reused = Tracklet(2, [Detection(2, 4, box, 0.9), Detection(5, 5, box, 0.9)])
    with pytest.raises(ValueError, match="unique"):
        associate_tracklets([first, duplicate_id], lambda _a, _b: 0.9, threshold=0.58)
    with pytest.raises(ValueError, match="unique"):
        associate_tracklets([first, reused], lambda _a, _b: 0.9, threshold=0.58)
    with pytest.raises(ValueError, match="threshold"):
        associate_tracklets([first], lambda _a, _b: 0.9, threshold=math.nan)
    with pytest.raises(ValueError, match="score"):
        associate_tracklets(
            [first, Tracklet(2, [Detection(8, 4, box, 0.9), Detection(9, 5, box, 0.9)])],
            lambda _a, _b: math.inf,
            threshold=0.58,
        )


def test_does_not_mutate_input_tracklets() -> None:
    tracklets = [_tracklet(1, 0, 1), _tracklet(2, 3, 4)]
    snapshot = [(item.tracklet_id, list(item.detections)) for item in tracklets]
    associate_tracklets(tracklets, lambda _a, _b: 0.9, threshold=0.58)
    assert [(item.tracklet_id, list(item.detections)) for item in tracklets] == snapshot
