"""Fixture-driven acceptance tests for Task 02 association."""

from __future__ import annotations

import json
import random
from pathlib import Path

from track2gallery.association import associate_tracklets
from track2gallery.config import TrackingConfig
from track2gallery.structures import BoundingBox, Detection, Tracklet
from track2gallery.tracking.centroid import build_tracklets

TASK01 = Path(__file__).resolve().parents[1] / "fixtures" / "task01.json"
TASK02 = Path(__file__).resolve().parents[1] / "fixtures" / "task02.json"


def _endpoint_tracklet(tracklet_id: int, start: int, end: int) -> Tracklet:
    box = BoundingBox(100, 20, 200, 260)
    head_id = tracklet_id * 100
    tail_id = head_id + 1
    return Tracklet(
        tracklet_id,
        [
            Detection(head_id, start, box, 0.9),
            Detection(tail_id, end, box, 0.9),
        ],
    )


def _load_task02() -> tuple[list[Tracklet], dict[tuple[int, int], float], float, dict]:
    payload = json.loads(TASK02.read_text(encoding="utf-8"))
    tracklets = [
        _endpoint_tracklet(int(tracklet_id), int(start), int(end))
        for tracklet_id, start, end in payload["tracklets"]
    ]
    scores = {
        (int(previous), int(current)): float(similarity)
        for previous, current, similarity in payload["scores"]
    }
    return tracklets, scores, float(payload["threshold"]), payload["expected"]


def _score_from_table(scores: dict[tuple[int, int], float]):
    def score(previous: Detection, current: Detection) -> float:
        key = (previous.detection_id // 100, current.detection_id // 100)
        if key not in scores:
            raise AssertionError(f"unexpected score lookup {key}")
        return scores[key]

    return score


def _assert_task02(tracklets: list[Tracklet]) -> None:
    loaded, scores, threshold, expected = _load_task02()
    by_id = {item.tracklet_id: item for item in tracklets}
    ordered_input = [by_id[item.tracklet_id] for item in loaded]
    result = associate_tracklets(ordered_input, _score_from_table(scores), threshold=threshold)
    identity_map = {
        identity.label: [tracklet.tracklet_id for tracklet in identity.tracklets]
        for identity in result.identities
    }
    assert identity_map == {key: list(value) for key, value in expected["identities"].items()}
    assert [decision.reason for decision in result.decisions] == expected["reasons"]
    assert [decision.tracklet_id for decision in result.decisions] == [1, 2, 3, 4, 5, 6]
    assert result.decisions[0].best_tail_tracklet_id is None
    assert result.decisions[1].best_score is None
    assert result.decisions[2].reason == "matched"
    assert result.decisions[2].identity_id == "0001"
    assert result.decisions[3].reason == "below_threshold"
    assert result.decisions[3].identity_id == "0003"
    used = [
        tracklet.tracklet_id
        for identity in result.identities
        for tracklet in identity.tracklets
    ]
    assert sorted(used) == [1, 2, 3, 4, 5, 6]


def test_task02_fixture() -> None:
    tracklets, _scores, _threshold, _expected = _load_task02()
    _assert_task02(tracklets)


def test_task02_reordered_input() -> None:
    tracklets, _scores, _threshold, _expected = _load_task02()
    shuffled = list(tracklets)
    random.Random(11).shuffle(shuffled)
    _assert_task02(shuffled)
    _assert_task02(list(reversed(tracklets)))


def test_task01_tracklets_associate_into_two_identities() -> None:
    payload = json.loads(TASK01.read_text(encoding="utf-8"))
    detections = []
    for row in payload["detections"]:
        detection_id, frame_index, x1, y1, x2, y2, confidence = row
        detections.append(
            Detection(
                int(detection_id),
                int(frame_index),
                BoundingBox(x1, y1, x2, y2),
                float(confidence),
            )
        )
    tracking = build_tracklets(detections, TrackingConfig())
    scores = {(1, 3): 0.90, (2, 3): 0.10}

    def score(previous: Detection, current: Detection) -> float:
        tail_tracklet = next(
            tracklet.tracklet_id
            for tracklet in tracking.tracklets
            if tracklet.detections[-1].detection_id == previous.detection_id
        )
        head_tracklet = next(
            tracklet.tracklet_id
            for tracklet in tracking.tracklets
            if tracklet.detections[0].detection_id == current.detection_id
        )
        key = (tail_tracklet, head_tracklet)
        if key not in scores:
            raise AssertionError(f"unexpected score lookup {key}")
        return scores[key]

    result = associate_tracklets(tracking.tracklets, score, threshold=0.58)
    assert len(result.identities) == 2
    counts = [
        sum(len(tracklet.detections) for tracklet in identity.tracklets)
        for identity in result.identities
    ]
    assert counts == [5, 3]
    assert [tracklet.tracklet_id for tracklet in result.identities[0].tracklets] == [1, 3]
    assert [tracklet.tracklet_id for tracklet in result.identities[1].tracklets] == [2]
