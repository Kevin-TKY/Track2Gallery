"""Dual-NMS primary filtering and auxiliary occlusion matching."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from track2gallery.detection_config import DetectionConfig
from track2gallery.structures import BoundingBox


@dataclass(frozen=True)
class RawPrediction:
    """One pre-NMS person candidate in original-frame coordinates."""

    raw_prediction_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float


@dataclass
class AuxiliaryGroup:
    """Merged auxiliary representative used only for occlusion matching."""

    group_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    member_ids: frozenset[int]


@dataclass
class PrimaryCandidate:
    """One Primary NMS survivor and its optional rejection details."""

    raw_prediction_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    rejection_reason: str = ""
    overlap_match: str = ""
    overlap_group: str = ""
    overlap_iou: float | None = None

    @property
    def bbox(self) -> BoundingBox:
        return BoundingBox(self.x1, self.y1, self.x2, self.y2)


@dataclass
class FrameFilterResult:
    """Per-frame dual-NMS outcome."""

    kept: list[PrimaryCandidate]
    rejected: list[PrimaryCandidate]
    auxiliary_nms_count: int
    auxiliary_group_count: int
    occlusion_group_count: int
    occlusion_groups: list[AuxiliaryGroup] = field(default_factory=list)


def box_iou(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    """Return standard IoU of two half-open boxes."""

    inter = _intersection(a, b)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def coverage_ratios(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> tuple[float, float, float]:
    """Return rA, rB and their mean S. Touching edges yield zeros."""

    inter = _intersection(a, b)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    if inter <= 0.0 or area_a <= 0.0 or area_b <= 0.0:
        return 0.0, 0.0, 0.0
    ratio_a = inter / area_a
    ratio_b = inter / area_b
    return ratio_a, ratio_b, (ratio_a + ratio_b) / 2.0


def nms_predictions(
    predictions: list[RawPrediction],
    confidence_threshold: float,
    iou_threshold: float,
) -> list[RawPrediction]:
    """Keep scores strictly above the threshold, then apply standard NMS."""

    selected = [item for item in predictions if item.confidence > confidence_threshold]
    ordered = sorted(selected, key=lambda item: (-item.confidence, item.raw_prediction_id))
    kept: list[RawPrediction] = []
    for candidate in ordered:
        suppressed = False
        for existing in kept:
            iou = box_iou(
                (candidate.x1, candidate.y1, candidate.x2, candidate.y2),
                (existing.x1, existing.y1, existing.x2, existing.y2),
            )
            if iou > iou_threshold:
                suppressed = True
                break
        if not suppressed:
            kept.append(candidate)
    return kept


def filter_frame(
    predictions: list[RawPrediction],
    frame_width: int,
    frame_height: int,
    config: DetectionConfig,
) -> FrameFilterResult:
    """Run independent Primary and Auxiliary NMS, then match occlusion."""

    predictions = [
        item
        for item in predictions
        if all(
            math.isfinite(value)
            for value in (item.x1, item.y1, item.x2, item.y2, item.confidence)
        )
    ]
    primary_nms = nms_predictions(
        predictions,
        config.primary.confidence_threshold,
        config.primary.nms_iou_threshold,
    )
    auxiliary_nms = nms_predictions(
        predictions,
        config.auxiliary.confidence_threshold,
        config.auxiliary.nms_iou_threshold,
    )
    primary_valid = [
        item
        for item in (_clip_prediction(pred, frame_width, frame_height) for pred in primary_nms)
        if item is not None
    ]
    auxiliary_valid = [
        item
        for item in (
            _clip_prediction(pred, frame_width, frame_height) for pred in auxiliary_nms
        )
        if item is not None
    ]
    groups = _merge_auxiliary(auxiliary_valid, config)
    occluded = _mark_occlusion(groups, config)
    kept: list[PrimaryCandidate] = []
    rejected: list[PrimaryCandidate] = []
    for prediction in primary_valid:
        candidate = PrimaryCandidate(
            raw_prediction_id=prediction.raw_prediction_id,
            x1=prediction.x1,
            y1=prediction.y1,
            x2=prediction.x2,
            y2=prediction.y2,
            confidence=prediction.confidence,
        )
        reason = _primary_geometry_reason(candidate, frame_width, frame_height, config)
        if reason:
            candidate.rejection_reason = reason
            rejected.append(candidate)
            continue
        match = _match_occlusion(candidate, occluded, config)
        if match is not None:
            candidate.rejection_reason = "overlap"
            candidate.overlap_match = match[0]
            candidate.overlap_group = match[1]
            candidate.overlap_iou = match[2]
            rejected.append(candidate)
        else:
            kept.append(candidate)
    return FrameFilterResult(
        kept=kept,
        rejected=rejected,
        auxiliary_nms_count=len(auxiliary_valid),
        auxiliary_group_count=len(groups),
        occlusion_group_count=len(occluded),
        occlusion_groups=occluded,
    )


def _intersection(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    left = max(a[0], b[0])
    top = max(a[1], b[1])
    right = min(a[2], b[2])
    bottom = min(a[3], b[3])
    width = right - left
    height = bottom - top
    if width <= 0.0 or height <= 0.0:
        return 0.0
    return width * height


def _clip_prediction(
    prediction: RawPrediction, frame_width: int, frame_height: int
) -> RawPrediction | None:
    values = (
        prediction.x1,
        prediction.y1,
        prediction.x2,
        prediction.y2,
        prediction.confidence,
    )
    if not all(math.isfinite(value) for value in values):
        return None
    x1 = min(max(prediction.x1, 0.0), float(frame_width))
    y1 = min(max(prediction.y1, 0.0), float(frame_height))
    x2 = min(max(prediction.x2, 0.0), float(frame_width))
    y2 = min(max(prediction.y2, 0.0), float(frame_height))
    if x2 <= x1 or y2 <= y1:
        return None
    return RawPrediction(prediction.raw_prediction_id, x1, y1, x2, y2, prediction.confidence)


def _primary_geometry_reason(
    candidate: PrimaryCandidate,
    frame_width: int,
    frame_height: int,
    config: DetectionConfig,
) -> str:
    height = candidate.y2 - candidate.y1
    if height < config.primary.min_height_ratio * frame_height:
        return "too_small"
    margin_x = config.primary.border_margin_ratio * frame_width
    margin_y = config.primary.border_margin_ratio * frame_height
    if (
        candidate.x1 <= margin_x
        or candidate.x2 >= frame_width - margin_x
        or candidate.y1 <= margin_y
        or candidate.y2 >= frame_height - margin_y
    ):
        return "border"
    return ""


def _merge_auxiliary(
    predictions: list[RawPrediction], config: DetectionConfig
) -> list[AuxiliaryGroup]:
    ordered = sorted(predictions, key=lambda item: (-item.confidence, item.raw_prediction_id))
    groups: list[list[RawPrediction]] = []
    merging = config.auxiliary.duplicate_merging
    for candidate in ordered:
        placed = False
        if merging.enabled:
            for group in groups:
                if all(
                    coverage_ratios(
                        (candidate.x1, candidate.y1, candidate.x2, candidate.y2),
                        (member.x1, member.y1, member.x2, member.y2),
                    )[2]
                    > merging.threshold
                    for member in group
                ):
                    group.append(candidate)
                    placed = True
                    break
        if not placed:
            groups.append([candidate])
    merged: list[AuxiliaryGroup] = []
    for index, group in enumerate(groups, start=1):
        if len(group) == 1 or not merging.enabled:
            member = group[0]
            merged.append(
                AuxiliaryGroup(
                    index,
                    member.x1,
                    member.y1,
                    member.x2,
                    member.y2,
                    frozenset(item.raw_prediction_id for item in group),
                )
            )
            continue
        weight = sum(item.confidence for item in group)
        merged.append(
            AuxiliaryGroup(
                index,
                sum(item.confidence * item.x1 for item in group) / weight,
                sum(item.confidence * item.y1 for item in group) / weight,
                sum(item.confidence * item.x2 for item in group) / weight,
                sum(item.confidence * item.y2 for item in group) / weight,
                frozenset(item.raw_prediction_id for item in group),
            )
        )
    return merged


def _mark_occlusion(
    groups: list[AuxiliaryGroup], config: DetectionConfig
) -> list[AuxiliaryGroup]:
    marked: set[int] = set()
    overlap = config.auxiliary.overlap_filtering
    for i, left in enumerate(groups):
        for right in groups[i + 1 :]:
            ratio_a, ratio_b, score = coverage_ratios(
                (left.x1, left.y1, left.x2, left.y2),
                (right.x1, right.y1, right.x2, right.y2),
            )
            asymmetric = (
                max(ratio_a, ratio_b) > overlap.asymmetric_threshold_high
                and min(ratio_a, ratio_b) < overlap.asymmetric_threshold_low
            )
            if score > overlap.threshold or asymmetric:
                marked.add(left.group_id)
                marked.add(right.group_id)
    return [group for group in groups if group.group_id in marked]


def _match_occlusion(
    candidate: PrimaryCandidate,
    occluded: list[AuxiliaryGroup],
    config: DetectionConfig,
) -> tuple[str, str, float | None] | None:
    if not occluded:
        return None
    if config.position_matching.use_raw_prediction_id:
        for group in occluded:
            if candidate.raw_prediction_id in group.member_ids:
                return "raw_id", str(group.group_id), None
    best_iou = -1.0
    best_group: AuxiliaryGroup | None = None
    box = (candidate.x1, candidate.y1, candidate.x2, candidate.y2)
    for group in occluded:
        iou = box_iou(box, (group.x1, group.y1, group.x2, group.y2))
        if iou > best_iou:
            best_iou = iou
            best_group = group
    if best_group is not None and best_iou >= config.position_matching.iou_threshold:
        return "iou", str(best_group.group_id), best_iou
    return None
