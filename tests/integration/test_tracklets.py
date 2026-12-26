"""Fixture-driven acceptance test for Task 01 tracklets."""

from __future__ import annotations

import json
import random
from pathlib import Path

from track2gallery.config import TrackingConfig
from track2gallery.structures import BoundingBox, Detection
from track2gallery.tracking.centroid import build_tracklets

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "task01.json"


def _load_detections() -> list[Detection]:
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
    columns = payload["columns"]
    detections: list[Detection] = []
    for row in payload["detections"]:
        values = dict(zip(columns, row, strict=True))
        detections.append(
            Detection(
                int(values["detection_id"]),
                int(values["frame_index"]),
                BoundingBox(values["x1"], values["y1"], values["x2"], values["y2"]),
                float(values["confidence"]),
            )
        )
    return detections


def _assert_fixture_result(detections: list[Detection]) -> None:
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
    result = build_tracklets(detections, TrackingConfig())
    expected_tracklets = payload["expected"]["tracklets"]
    expected_rejected = {
        int(key): reason for key, reason in payload["expected"]["rejected"].items()
    }
    assert len(detections) == 13
    assert len(result.tracklets) == 3
    kept_ids = [
        detection.detection_id
        for tracklet in result.tracklets
        for detection in tracklet.detections
    ]
    assert len(kept_ids) == 8
    assert [tracklet.tracklet_id for tracklet in result.tracklets] == [1, 2, 3]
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
    assert len(kept_ids) + len(result.rejected) == 13


def test_task01_fixture() -> None:
    _assert_fixture_result(_load_detections())


def test_task01_fixture_reversed_and_shuffled() -> None:
    detections = _load_detections()
    _assert_fixture_result(list(reversed(detections)))
    shuffled = list(detections)
    random.Random(2026).shuffle(shuffled)
    _assert_fixture_result(shuffled)
