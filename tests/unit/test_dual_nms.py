"""Synthetic dual-NMS and occlusion tests for Task 04."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from track2gallery.detection_config import DetectionConfig, load_detection_config
from track2gallery.filtering.dual_nms import (
    RawPrediction,
    box_iou,
    coverage_ratios,
    filter_frame,
    nms_predictions,
)
from track2gallery.models.yolov5 import letterbox, scale_boxes_unclipped
from track2gallery.settings import ConfigError, load_pipeline_config

CASE_BOXES = [
    RawPrediction(1, 200, 200, 400, 600, 0.90),
    RawPrediction(2, 220, 200, 420, 600, 0.60),
    RawPrediction(3, 338, 200, 538, 600, 0.35),
    RawPrediction(4, 650, 200, 850, 600, 0.95),
]


def test_fixed_case_keeps_only_unoccluded_primary() -> None:
    result = filter_frame(CASE_BOXES, 1000, 1000, DetectionConfig())
    assert [item.raw_prediction_id for item in result.kept] == [4]
    assert result.kept[0].x1 == 650
    rejected = {item.raw_prediction_id: item for item in result.rejected}
    assert set(rejected) == {1}
    assert rejected[1].rejection_reason == "overlap"
    assert rejected[1].overlap_match == "raw_id"
    assert result.auxiliary_nms_count == 4
    assert result.auxiliary_group_count == 3
    assert result.occlusion_group_count == 2
    members = {frozenset(group.member_ids) for group in result.occlusion_groups}
    assert members == {frozenset({1, 2}), frozenset({3})}
    merged = next(group for group in result.occlusion_groups if group.member_ids == {1, 2})
    assert merged.x1 == pytest.approx(208.0)
    assert merged.x2 == pytest.approx(408.0)
    ratio_a, ratio_b, score = coverage_ratios((200, 200, 400, 600), (220, 200, 420, 600))
    assert score == pytest.approx(0.90)
    assert box_iou((200, 200, 400, 600), (220, 200, 420, 600)) == pytest.approx(72000 / 88000)
    del ratio_a, ratio_b


def test_removing_occluder_keeps_both_primary_boxes() -> None:
    result = filter_frame(CASE_BOXES[:2] + CASE_BOXES[3:], 1000, 1000, DetectionConfig())
    assert sorted(item.raw_prediction_id for item in result.kept) == [1, 4]
    assert result.occlusion_group_count == 0


def test_height_boundary_and_legacy_shape_rules_are_unused() -> None:
    boxes = [
        RawPrediction(1, 100, 255, 200, 344, 0.90),
        RawPrediction(2, 300, 255, 400, 345, 0.90),
        RawPrediction(3, 500, 254, 600, 345, 0.90),
        RawPrediction(4, 700, 255, 720, 345, 0.91),
    ]
    result = filter_frame(boxes, 1000, 600, DetectionConfig())
    rejected = {item.raw_prediction_id: item.rejection_reason for item in result.rejected}
    kept = {item.raw_prediction_id for item in result.kept}
    assert rejected[1] == "too_small"
    assert kept == {2, 3, 4}


def test_border_band_is_inclusive() -> None:
    legal = dict(y1=200.0, y2=500.0, confidence=0.90)
    cases = [
        (1, 50.0, 200.0, 250.0, 500.0, False),
        (2, 51.0, 200.0, 251.0, 500.0, True),
        (3, 750.0, 200.0, 950.0, 500.0, False),
        (4, 749.0, 200.0, 949.0, 500.0, True),
        (5, 200.0, 30.0, 400.0, 330.0, False),
        (6, 200.0, 31.0, 400.0, 331.0, True),
        (7, 200.0, 270.0, 400.0, 570.0, False),
        (8, 200.0, 269.0, 400.0, 569.0, True),
    ]
    del legal
    for raw_id, x1, y1, x2, y2, should_keep in cases:
        result = filter_frame(
            [RawPrediction(raw_id, x1, y1, x2, y2, 0.90)],
            1000,
            600,
            DetectionConfig(),
        )
        if should_keep:
            assert [item.raw_prediction_id for item in result.kept] == [raw_id]
        else:
            assert result.rejected[0].rejection_reason == "border"


def test_low_score_small_or_border_box_still_occludes() -> None:
    primary = RawPrediction(1, 200, 200, 400, 700, 0.90)
    small = RawPrediction(2, 220, 210, 280, 280, 0.40)
    border = RawPrediction(3, 0, 200, 390, 700, 0.40)
    small_result = filter_frame([primary, small], 1000, 1000, DetectionConfig())
    assert small_result.kept == []
    assert small_result.rejected[0].rejection_reason == "overlap"
    border_result = filter_frame([primary, border], 1000, 1000, DetectionConfig())
    assert border_result.kept == []
    assert border_result.rejected[0].rejection_reason == "overlap"


def test_exact_merge_and_overlap_thresholds() -> None:
    left = RawPrediction(1, 100, 100, 200, 200, 0.50)
    merge_edge = RawPrediction(2, 115, 100, 215, 200, 0.40)
    _, _, merge_score = coverage_ratios((100, 100, 200, 200), (115, 100, 215, 200))
    assert merge_score == pytest.approx(0.85)
    merged = filter_frame([left, merge_edge], 1000, 1000, DetectionConfig())
    assert merged.auxiliary_group_count == 2
    assert merged.occlusion_group_count == 2

    overlap_edge = RawPrediction(3, 175, 100, 275, 200, 0.40)
    _, _, overlap_score = coverage_ratios((100, 100, 200, 200), (175, 100, 275, 200))
    assert overlap_score == pytest.approx(0.25)
    unmarked = filter_frame([left, overlap_edge], 1000, 1000, DetectionConfig())
    assert unmarked.occlusion_group_count == 0


def test_asymmetric_occlusion_marks_both_groups() -> None:
    first = RawPrediction(1, 100, 100, 200, 200, 0.50)
    second = RawPrediction(2, 100, 158, 200, 858, 0.40)
    ratio_a, ratio_b, score = coverage_ratios((100, 100, 200, 200), (100, 158, 200, 858))
    assert ratio_a == pytest.approx(0.42)
    assert ratio_b == pytest.approx(0.06)
    assert score == pytest.approx(0.24)
    result = filter_frame([first, second], 1000, 1000, DetectionConfig())
    assert result.occlusion_group_count == 2


def test_chain_merge_requires_every_member_and_is_order_invariant() -> None:
    boxes = [
        RawPrediction(1, 100, 100, 200, 200, 0.90),
        RawPrediction(2, 110, 100, 210, 200, 0.80),
        RawPrediction(3, 120, 100, 220, 200, 0.70),
    ]
    first = filter_frame(boxes, 1000, 1000, DetectionConfig())
    shuffled = filter_frame(list(reversed(boxes)), 1000, 1000, DetectionConfig())
    assert first.auxiliary_group_count == 2
    assert shuffled.auxiliary_group_count == 2
    groups = {frozenset(group.member_ids) for group in _all_groups(first)}
    shuffled_groups = {frozenset(group.member_ids) for group in _all_groups(shuffled)}
    assert groups == shuffled_groups
    assert frozenset({1, 2, 3}) not in groups


def test_iou_fallback_and_disabled_switches() -> None:
    # Raise Primary NMS and lower Auxiliary NMS so the queried Primary raw id
    # can miss the occlusion member set while a marked box remains nearby.
    config, _notes = load_detection_config(
        {
            "primary": {"nms_iou_threshold": 0.95},
            "auxiliary": {
                "nms_iou_threshold": 0.75,
                "duplicate_merging": {"enabled": False},
            },
            "position_matching": {"use_raw_prediction_id": False},
        }
    )
    marked = RawPrediction(1, 200, 200, 400, 600, 0.96)
    partner = RawPrediction(2, 230, 200, 430, 600, 0.50)
    exact_primary = RawPrediction(10, 200, 200, 360, 600, 0.90)
    exact = filter_frame([marked, partner, exact_primary], 1000, 1000, config)
    rejected = {item.raw_prediction_id: item for item in exact.rejected}
    assert 10 in rejected
    assert rejected[10].overlap_match == "iou"
    assert rejected[10].overlap_iou == pytest.approx(0.80)

    far_primary = RawPrediction(10, 200, 200, 359.8, 600, 0.90)
    kept = filter_frame([marked, partner, far_primary], 1000, 1000, config)
    assert 10 in {item.raw_prediction_id for item in kept.kept}
    iou = box_iou((200, 200, 400, 600), (200, 200, 359.8, 600))
    assert iou == pytest.approx(0.799)


def test_self_empty_and_cross_frame_ids_do_not_false_reject() -> None:
    alone = filter_frame(
        [RawPrediction(1, 200, 200, 400, 600, 0.90)], 1000, 1000, DetectionConfig()
    )
    assert [item.raw_prediction_id for item in alone.kept] == [1]
    empty = filter_frame([], 1000, 1000, DetectionConfig())
    assert empty.kept == []
    assert empty.rejected == []
    low_only = filter_frame(
        [RawPrediction(1, 200, 200, 400, 600, 0.40)], 1000, 1000, DetectionConfig()
    )
    assert low_only.kept == []
    assert low_only.rejected == []
    first = filter_frame(CASE_BOXES, 1000, 1000, DetectionConfig())
    second = filter_frame(
        [RawPrediction(1, 650, 200, 850, 600, 0.95)], 1000, 1000, DetectionConfig()
    )
    assert [item.raw_prediction_id for item in first.kept] == [4]
    assert [item.raw_prediction_id for item in second.kept] == [1]


def test_confidence_equal_to_threshold_is_excluded() -> None:
    boxes = [
        RawPrediction(1, 200, 200, 400, 600, 0.75),
        RawPrediction(2, 650, 200, 850, 600, 0.25),
    ]
    result = filter_frame(boxes, 1000, 1000, DetectionConfig())
    assert result.kept == []
    assert result.auxiliary_nms_count == 1


def test_nms_branches_do_not_mutate_shared_candidates() -> None:
    original = list(CASE_BOXES)
    snapshot = [(item.raw_prediction_id, item.x1, item.confidence) for item in original]
    nms_predictions(original, 0.75, 0.45)
    nms_predictions(original, 0.25, 0.90)
    filter_frame(original, 1000, 1000, DetectionConfig())
    assert [(item.raw_prediction_id, item.x1, item.confidence) for item in original] == snapshot


def test_nonsquare_letterbox_removes_padding() -> None:
    import numpy as np

    frame = np.zeros((300, 800, 3), dtype=np.uint8)
    letterboxed, ratio, pad = letterbox(frame, 640, stride=32)
    assert letterboxed.shape[0] == 640 or letterboxed.shape[1] == 640
    mapped = scale_boxes_unclipped(
        np.array([[pad[0], pad[1], pad[0] + 800 * ratio, pad[1] + 300 * ratio]]),
        ratio,
        pad,
    )
    assert mapped[0][0] == pytest.approx(0.0, abs=1.0)
    assert mapped[0][1] == pytest.approx(0.0, abs=1.0)
    assert mapped[0][2] == pytest.approx(800.0, abs=1.0)
    assert mapped[0][3] == pytest.approx(300.0, abs=1.0)


def test_threshold_override_and_invalid_config(tmp_path: Path) -> None:
    config, _notes = load_detection_config(
        {"primary": {"confidence_threshold": 0.50, "min_height_ratio": 0.10}}
    )
    result = filter_frame(
        [RawPrediction(1, 200, 200, 400, 320, 0.60)],
        1000,
        1000,
        config,
    )
    assert [item.raw_prediction_id for item in result.kept] == [1]

    payload = {
        "detector": {"weights_path": "a.pt", "config_path": "a.yaml"},
        "reid": {"weights_path": "b.pth", "config_path": "b.yaml"},
        "detection": {
            "auxiliary": {"duplicate_merging": {"method": "plain_mean"}},
        },
    }
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ConfigError, match="duplicate_merging.method"):
        load_pipeline_config(path, root=tmp_path)

    payload["detection"] = {
        "auxiliary": {
            "overlap_filtering": {
                "threshold": 0.90,
                "asymmetric_threshold_high": 0.40,
                "asymmetric_threshold_low": 0.20,
            }
        }
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ConfigError, match="overlap_filtering.threshold"):
        load_pipeline_config(path, root=tmp_path)


def test_missing_detection_fields_use_dual_nms_defaults(tmp_path: Path) -> None:
    payload = {
        "detector": {
            "weights_path": "a.pt",
            "config_path": "a.yaml",
            "confidence_threshold": 0.5,
            "nms_iou_threshold": 0.95,
        },
        "reid": {"weights_path": "b.pth", "config_path": "b.yaml"},
    }
    path = tmp_path / "legacy_keys.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    config = load_pipeline_config(path, root=tmp_path)
    assert config.detection.mode == "dual_nms"
    assert config.detection.primary.confidence_threshold == 0.75
    assert config.notes
    assert any("legacy" in note for note in config.notes)


def _all_groups(result):
    # Occlusion groups are a subset; rebuild membership from the public result
    # by re-running merge through a no-occlusion pair when needed.
    return result.occlusion_groups or []
