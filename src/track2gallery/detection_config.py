"""Dual-NMS detection settings and validation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


class DetectionConfigError(ValueError):
    """Raised when dual-NMS settings are missing required constraints."""


def _ratio(value: object, key: str, *, upper_exclusive: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DetectionConfigError(f"{key} must be a finite number")
    number = float(value)
    if not math.isfinite(number) or number < 0.0 or number > 1.0:
        raise DetectionConfigError(f"{key} must be between 0 and 1")
    if upper_exclusive is not None and number >= upper_exclusive:
        raise DetectionConfigError(f"{key} must be less than {upper_exclusive}")
    return number


def _flag(value: object, key: str) -> bool:
    if not isinstance(value, bool):
        raise DetectionConfigError(f"{key} must be a boolean")
    return value


@dataclass(frozen=True)
class PrimaryDetectionConfig:
    """Primary branch thresholds for tracking and Re-ID candidates."""

    confidence_threshold: float = 0.75
    nms_iou_threshold: float = 0.45
    min_height_ratio: float = 0.15
    border_margin_ratio: float = 0.05


@dataclass(frozen=True)
class DuplicateMergingConfig:
    """Auxiliary duplicate-box merging settings."""

    enabled: bool = True
    threshold: float = 0.85
    method: str = "confidence_weighted_mean"


@dataclass(frozen=True)
class OverlapFilteringConfig:
    """Auxiliary occlusion thresholds using bidirectional coverage."""

    threshold: float = 0.25
    asymmetric_threshold_high: float = 0.40
    asymmetric_threshold_low: float = 0.20


@dataclass(frozen=True)
class AuxiliaryDetectionConfig:
    """Auxiliary branch used only to build the occlusion list."""

    confidence_threshold: float = 0.25
    nms_iou_threshold: float = 0.90
    duplicate_merging: DuplicateMergingConfig = DuplicateMergingConfig()
    overlap_filtering: OverlapFilteringConfig = OverlapFilteringConfig()


@dataclass(frozen=True)
class PositionMatchingConfig:
    """How Primary boxes query the occlusion list."""

    iou_threshold: float = 0.80
    use_raw_prediction_id: bool = True


@dataclass(frozen=True)
class DetectionConfig:
    """Production detection mode and dual-NMS parameters."""

    mode: str = "dual_nms"
    primary: PrimaryDetectionConfig = PrimaryDetectionConfig()
    auxiliary: AuxiliaryDetectionConfig = AuxiliaryDetectionConfig()
    position_matching: PositionMatchingConfig = PositionMatchingConfig()


def load_detection_config(payload: dict[str, Any] | None) -> tuple[DetectionConfig, list[str]]:
    """Parse detection settings, filling dual-NMS defaults when fields are absent."""

    notes: list[str] = []
    data = payload or {}
    if not isinstance(data, dict):
        raise DetectionConfigError("detection must be an object")
    mode = data.get("mode", "dual_nms")
    if mode not in {"dual_nms", "legacy"}:
        raise DetectionConfigError("detection.mode must be 'dual_nms' or 'legacy'")
    if payload is None:
        notes.append(
            "detection settings were missing; dual-NMS defaults were applied and "
            "legacy single-threshold detector.confidence_threshold / "
            "detector.nms_iou_threshold are not used by the new flow"
        )
    primary_raw = data.get("primary") or {}
    auxiliary_raw = data.get("auxiliary") or {}
    matching_raw = data.get("position_matching") or {}
    merging_raw = auxiliary_raw.get("duplicate_merging") or {}
    overlap_raw = auxiliary_raw.get("overlap_filtering") or {}
    if not all(
        isinstance(item, dict)
        for item in (primary_raw, auxiliary_raw, matching_raw, merging_raw, overlap_raw)
    ):
        raise DetectionConfigError("detection nested settings must be objects")

    primary = PrimaryDetectionConfig(
        confidence_threshold=_ratio(
            primary_raw.get("confidence_threshold", 0.75),
            "detection.primary.confidence_threshold",
        ),
        nms_iou_threshold=_ratio(
            primary_raw.get("nms_iou_threshold", 0.45),
            "detection.primary.nms_iou_threshold",
        ),
        min_height_ratio=_ratio(
            primary_raw.get("min_height_ratio", 0.15),
            "detection.primary.min_height_ratio",
        ),
        border_margin_ratio=_ratio(
            primary_raw.get("border_margin_ratio", 0.05),
            "detection.primary.border_margin_ratio",
            upper_exclusive=0.5,
        ),
    )
    method = merging_raw.get("method", "confidence_weighted_mean")
    if method != "confidence_weighted_mean":
        raise DetectionConfigError(
            "detection.auxiliary.duplicate_merging.method must be 'confidence_weighted_mean'"
        )
    merging = DuplicateMergingConfig(
        enabled=_flag(
            merging_raw.get("enabled", True),
            "detection.auxiliary.duplicate_merging.enabled",
        ),
        threshold=_ratio(
            merging_raw.get("threshold", 0.85),
            "detection.auxiliary.duplicate_merging.threshold",
        ),
        method=method,
    )
    overlap = OverlapFilteringConfig(
        threshold=_ratio(
            overlap_raw.get("threshold", 0.25),
            "detection.auxiliary.overlap_filtering.threshold",
        ),
        asymmetric_threshold_high=_ratio(
            overlap_raw.get("asymmetric_threshold_high", 0.40),
            "detection.auxiliary.overlap_filtering.asymmetric_threshold_high",
        ),
        asymmetric_threshold_low=_ratio(
            overlap_raw.get("asymmetric_threshold_low", 0.20),
            "detection.auxiliary.overlap_filtering.asymmetric_threshold_low",
        ),
    )
    if overlap.asymmetric_threshold_low >= overlap.asymmetric_threshold_high:
        raise DetectionConfigError(
            "detection.auxiliary.overlap_filtering.asymmetric_threshold_low "
            "must be less than asymmetric_threshold_high"
        )
    if overlap.threshold >= merging.threshold:
        raise DetectionConfigError(
            "detection.auxiliary.overlap_filtering.threshold must be less than "
            "detection.auxiliary.duplicate_merging.threshold"
        )
    auxiliary = AuxiliaryDetectionConfig(
        confidence_threshold=_ratio(
            auxiliary_raw.get("confidence_threshold", 0.25),
            "detection.auxiliary.confidence_threshold",
        ),
        nms_iou_threshold=_ratio(
            auxiliary_raw.get("nms_iou_threshold", 0.90),
            "detection.auxiliary.nms_iou_threshold",
        ),
        duplicate_merging=merging,
        overlap_filtering=overlap,
    )
    matching = PositionMatchingConfig(
        iou_threshold=_ratio(
            matching_raw.get("iou_threshold", 0.80),
            "detection.position_matching.iou_threshold",
        ),
        use_raw_prediction_id=_flag(
            matching_raw.get("use_raw_prediction_id", True),
            "detection.position_matching.use_raw_prediction_id",
        ),
    )
    return (
        DetectionConfig(
            mode=mode,
            primary=primary,
            auxiliary=auxiliary,
            position_matching=matching,
        ),
        notes,
    )
