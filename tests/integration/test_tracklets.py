"""Fixture-driven acceptance test for Task 01 tracklets."""

from __future__ import annotations

import json
import random
from pathlib import Path

from tests.helpers import filtered_fixture
from track2gallery.config import TrackingConfig
from track2gallery.structures import Detection
from track2gallery.tracking.centroid import track_detections

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "task01.json"


def _assert_fixture_result(detections: list[Detection]) -> None:
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
    result = track_detections(detections, TrackingConfig())
    expected_tracklets = payload["expected"]["tracklets"]
    expected_rejected = {
        int(key): reason for key, reason in payload["expected"]["rejected"].items()
    }
    assert len(detections) == 9
    assert len(result.tracklets) == 3
    kept_ids = [
        detection.detection_id
        for tracklet in result.tracklets
        for detection in tracklet.detections
    ]
    assert len(kept_ids) == 8
    assert [tracklet.tracklet_id for tracklet in result.tracklets] == [1, 2, 4]
    for tracklet, expected in zip(result.tracklets, expected_tracklets, strict=True):
        assert tracklet.tracklet_id == expected["tracklet_id"]
        assert [item.detection_id for item in tracklet.detections] == expected["detection_ids"]
    assert result.tracklets[0].start_frame == 0
    assert result.tracklets[0].end_frame == 4
    assert result.tracklets[1].start_frame == 0
    assert result.tracklets[1].end_frame == 4
    assert result.tracklets[2].start_frame == 8
    assert result.tracklets[2].end_frame == 9
    assert result.rejected == expected_rejected
    seen = set(kept_ids) | set(result.rejected)
    assert seen == {detection.detection_id for detection in detections}
    assert len(kept_ids) + len(result.rejected) == 9


def test_task01_fixture() -> None:
    _assert_fixture_result(filtered_fixture())


def test_task01_fixture_reversed_and_shuffled() -> None:
    detections = filtered_fixture()
    _assert_fixture_result(list(reversed(detections)))
    shuffled = list(detections)
    random.Random(2026).shuffle(shuffled)
    _assert_fixture_result(shuffled)
