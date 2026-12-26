"""Load and validate the local pipeline configuration."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from track2gallery.config import TrackingConfig
from track2gallery.detection_config import (
    DetectionConfig,
    DetectionConfigError,
    load_detection_config,
)


class ConfigError(ValueError):
    """Raised when a pipeline configuration file is missing or invalid."""


@dataclass(frozen=True)
class ModelAsset:
    """One local weight file and its optional integrity metadata."""

    weights_path: Path
    config_path: Path | None
    bytes: int | None
    sha256: str | None


@dataclass(frozen=True)
class PipelineConfig:
    """Runtime settings for detection, tracking, association and export."""

    root: Path
    device: str
    camera_id: str
    detector: ModelAsset
    reid: ModelAsset
    imgsz: int
    confidence_threshold: float
    nms_iou_threshold: float
    classes: tuple[int, ...]
    tracking: TrackingConfig
    association_threshold: float
    score_method: str
    detection: DetectionConfig
    notes: tuple[str, ...]


def load_pipeline_config(path: Path, root: Path | None = None) -> PipelineConfig:
    """Read a JSON config and resolve weight paths relative to the repository root."""

    if not path.is_file():
        raise ConfigError(f"config file does not exist: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"config file is not valid JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise ConfigError("config root must be an object")
    base = root if root is not None else Path.cwd()
    detector = _asset(payload.get("detector"), base, "detector")
    reid = _asset(payload.get("reid"), base, "reid")
    detector_cfg = payload.get("detector") or {}
    association = payload.get("association") or {}
    tracking_cfg = payload.get("tracking") or {}
    try:
        tracking = TrackingConfig(**tracking_cfg) if tracking_cfg else TrackingConfig()
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"invalid tracking settings: {exc}") from exc
    threshold = association.get("threshold", 0.58)
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ConfigError("association.threshold must be a finite number")
    score_method = association.get("score_method", "cosine_from_l2_normalized_dot")
    if not isinstance(score_method, str) or not score_method:
        raise ConfigError("association.score_method must be a non-empty string")
    classes = detector_cfg.get("classes", [0])
    if not isinstance(classes, list) or not all(isinstance(item, int) for item in classes):
        raise ConfigError("detector.classes must be a list of integers")
    try:
        detection, notes = load_detection_config(payload.get("detection"))
    except DetectionConfigError as exc:
        raise ConfigError(str(exc)) from exc
    if (
        detection.mode == "dual_nms"
        and ("confidence_threshold" in detector_cfg or "nms_iou_threshold" in detector_cfg)
        and "detection" not in payload
    ):
        notes.append(
            "legacy detector.confidence_threshold and detector.nms_iou_threshold "
            "are ignored by the dual-NMS flow"
        )
    elif detection.mode == "dual_nms" and (
        "confidence_threshold" in detector_cfg or "nms_iou_threshold" in detector_cfg
    ):
        notes.append(
            "legacy detector.confidence_threshold and detector.nms_iou_threshold "
            "apply only when detection.mode is 'legacy'"
        )
    return PipelineConfig(
        root=base,
        device=str(payload.get("device", "cpu")),
        camera_id=str(payload.get("camera_id", "")),
        detector=detector,
        reid=reid,
        imgsz=int(detector_cfg.get("imgsz", 640)),
        confidence_threshold=float(detector_cfg.get("confidence_threshold", 0.5)),
        nms_iou_threshold=float(detector_cfg.get("nms_iou_threshold", 0.95)),
        classes=tuple(classes),
        tracking=tracking,
        association_threshold=float(threshold),
        score_method=score_method,
        detection=detection,
        notes=tuple(notes),
    )


def _asset(payload: Any, root: Path, role: str) -> ModelAsset:
    if not isinstance(payload, dict):
        raise ConfigError(f"{role} settings must be an object")
    weights = payload.get("weights_path")
    if not isinstance(weights, str) or not weights:
        raise ConfigError(f"{role}.weights_path is required")
    config_path = payload.get("config_path")
    resolved_config = None
    if config_path is not None:
        if not isinstance(config_path, str) or not config_path:
            raise ConfigError(f"{role}.config_path must be a relative path")
        resolved_config = (root / config_path).resolve()
    bytes_value = payload.get("bytes")
    sha_value = payload.get("sha256")
    return ModelAsset(
        weights_path=(root / weights).resolve(),
        config_path=resolved_config,
        bytes=int(bytes_value) if bytes_value is not None else None,
        sha256=str(sha_value) if sha_value is not None else None,
    )
