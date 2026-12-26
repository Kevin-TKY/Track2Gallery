"""Load and validate the local pipeline configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from track2gallery.config import TrackingConfig
from track2gallery.config_io import ConfigIOError, load_mapping
from track2gallery.detection_config import (
    DetectionConfig,
    DetectionConfigError,
    load_detection_config,
)
from track2gallery.device import DeviceError, DeviceSelection, resolve_selection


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
    seed: int = 0
    precision: str = "float32"
    payload: dict[str, Any] | None = None
    devices: DeviceSelection | None = None
    detector_device: str = "cpu"
    reid_device: str = "cpu"
    reid_batch_size: int = 32


def load_pipeline_config(path: Path, root: Path | None = None) -> PipelineConfig:
    """Read a JSON or YAML config and resolve weight paths."""

    try:
        payload = load_mapping(path)
    except ConfigIOError as exc:
        raise ConfigError(str(exc)) from exc
    snapshot_root = payload.get("path_root")
    if root is None and isinstance(snapshot_root, str) and snapshot_root:
        base = Path(snapshot_root)
    else:
        base = root if root is not None else Path.cwd()
    return pipeline_config_from_payload(payload, base)


def pipeline_config_from_payload(payload: dict[str, Any], root: Path) -> PipelineConfig:
    """Validate an already loaded mapping and resolve model paths."""

    if not isinstance(payload, dict):
        raise ConfigError("config root must be an object")
    detector = _asset(payload.get("detector"), root, "detector")
    reid = _asset(payload.get("reid"), root, "reid")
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
    seed = payload.get("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ConfigError("seed must be an integer")
    runtime = payload.get("runtime") or {}
    if runtime and not isinstance(runtime, dict):
        raise ConfigError("runtime must be an object")
    precision = runtime.get("precision", payload.get("precision", "float32"))
    if not isinstance(precision, str) or not precision:
        raise ConfigError("precision must be a non-empty string")
    global_device = runtime.get("device", payload.get("device"))
    if global_device is not None and not isinstance(global_device, str):
        raise ConfigError("device must be a string")
    detection_cfg = payload.get("detection") or {}
    detector_device = detector_cfg.get("device")
    if detector_device is None and isinstance(detection_cfg, dict):
        detector_device = detection_cfg.get("device")
    reid_cfg = payload.get("reid") or {}
    reid_device = reid_cfg.get("device") if isinstance(reid_cfg, dict) else None
    reid_batch_size = 32
    if isinstance(reid_cfg, dict) and "batch_size" in reid_cfg:
        reid_batch_size = reid_cfg.get("batch_size")
    try:
        devices = resolve_selection(
            global_config=None if global_device is None else str(global_device),
            detector_config=None if detector_device is None else str(detector_device),
            reid_config=None if reid_device is None else str(reid_device),
            precision=str(precision),
            reid_batch_size=int(reid_batch_size)
            if not isinstance(reid_batch_size, bool)
            else -1,
        )
    except (DeviceError, TypeError, ValueError) as exc:
        raise ConfigError(str(exc)) from exc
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
        root=root,
        device=devices.global_requested,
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
        seed=seed,
        precision=devices.precision,
        payload=payload,
        devices=devices,
        detector_device=devices.detector_resolved,
        reid_device=devices.reid_resolved,
        reid_batch_size=devices.reid_batch_size,
    )


def apply_cli_devices(
    config: PipelineConfig,
    *,
    global_cli: str | None = None,
    detector_cli: str | None = None,
    reid_cli: str | None = None,
    reid_batch_size: int | None = None,
) -> PipelineConfig:
    """Re-resolve devices after CLI overrides."""

    payload = dict(config.payload or {})
    runtime = dict(payload.get("runtime") or {})
    detector = dict(payload.get("detector") or {})
    reid = dict(payload.get("reid") or {})
    detection = dict(payload.get("detection") or {})
    global_config = runtime.get("device", payload.get("device"))
    detector_config = detector.get("device", detection.get("device"))
    try:
        devices = resolve_selection(
            global_config=None if global_config is None else str(global_config),
            detector_config=None if detector_config is None else str(detector_config),
            reid_config=None if reid.get("device") is None else str(reid.get("device")),
            precision=config.precision,
            reid_batch_size=config.reid_batch_size
            if reid_batch_size is None
            else reid_batch_size,
            global_cli=global_cli,
            detector_cli=detector_cli,
            reid_cli=reid_cli,
        )
    except DeviceError as exc:
        raise ConfigError(str(exc)) from exc
    return PipelineConfig(
        root=config.root,
        device=devices.global_requested,
        camera_id=config.camera_id,
        detector=config.detector,
        reid=config.reid,
        imgsz=config.imgsz,
        confidence_threshold=config.confidence_threshold,
        nms_iou_threshold=config.nms_iou_threshold,
        classes=config.classes,
        tracking=config.tracking,
        association_threshold=config.association_threshold,
        score_method=config.score_method,
        detection=config.detection,
        notes=config.notes,
        seed=config.seed,
        precision=devices.precision,
        payload=payload,
        devices=devices,
        detector_device=devices.detector_resolved,
        reid_device=devices.reid_resolved,
        reid_batch_size=devices.reid_batch_size,
    )


def expand_config_payload(config: PipelineConfig) -> dict[str, Any]:
    """Return a complete replayable snapshot of the effective settings."""

    tracking = config.tracking
    detection = config.detection
    source = dict(config.payload or {})
    snapshot = {
        "path_root": str(config.root.resolve()),
        "device": config.device,
        "camera_id": config.camera_id,
        "seed": config.seed,
        "precision": config.precision,
        "runtime": {
            "device": config.device,
            "precision": config.precision,
        },
        "detector": {
            **{
                key: value
                for key, value in (source.get("detector") or {}).items()
                if key
                not in {
                    "weights_path",
                    "config_path",
                    "bytes",
                    "sha256",
                    "imgsz",
                    "confidence_threshold",
                    "nms_iou_threshold",
                    "classes",
                }
            },
            "weights_path": _relative_or_absolute(config.detector.weights_path, config.root),
            "config_path": (
                None
                if config.detector.config_path is None
                else _relative_or_absolute(config.detector.config_path, config.root)
            ),
            "bytes": config.detector.bytes,
            "sha256": config.detector.sha256,
            "imgsz": config.imgsz,
            "confidence_threshold": config.confidence_threshold,
            "nms_iou_threshold": config.nms_iou_threshold,
            "classes": list(config.classes),
            "device": (
                config.devices.detector_requested
                if config.devices is not None
                else config.device
            ),
        },
        "reid": {
            **{
                key: value
                for key, value in (source.get("reid") or {}).items()
                if key not in {"weights_path", "config_path", "bytes", "sha256"}
            },
            "weights_path": _relative_or_absolute(config.reid.weights_path, config.root),
            "config_path": (
                None
                if config.reid.config_path is None
                else _relative_or_absolute(config.reid.config_path, config.root)
            ),
            "bytes": config.reid.bytes,
            "sha256": config.reid.sha256,
            "device": config.devices.reid_requested
            if config.devices is not None
            else config.device,
            "batch_size": config.reid_batch_size,
        },
        "tracking": {
            "min_area": tracking.min_area,
            "min_aspect_ratio": tracking.min_aspect_ratio,
            "max_aspect_ratio": tracking.max_aspect_ratio,
            "duplicate_threshold": tracking.duplicate_threshold,
            "overlap_threshold": tracking.overlap_threshold,
            "max_distance": tracking.max_distance,
            "max_frame_gap": tracking.max_frame_gap,
            "min_tracklet_length": tracking.min_tracklet_length,
        },
        "association": {
            "threshold": config.association_threshold,
            "score_method": config.score_method,
        },
        "detection": {
            "mode": detection.mode,
            "primary": {
                "confidence_threshold": detection.primary.confidence_threshold,
                "nms_iou_threshold": detection.primary.nms_iou_threshold,
                "min_height_ratio": detection.primary.min_height_ratio,
                "border_margin_ratio": detection.primary.border_margin_ratio,
            },
            "auxiliary": {
                "confidence_threshold": detection.auxiliary.confidence_threshold,
                "nms_iou_threshold": detection.auxiliary.nms_iou_threshold,
                "duplicate_merging": {
                    "enabled": detection.auxiliary.duplicate_merging.enabled,
                    "threshold": detection.auxiliary.duplicate_merging.threshold,
                    "method": detection.auxiliary.duplicate_merging.method,
                },
                "overlap_filtering": {
                    "threshold": detection.auxiliary.overlap_filtering.threshold,
                    "asymmetric_threshold_high": (
                        detection.auxiliary.overlap_filtering.asymmetric_threshold_high
                    ),
                    "asymmetric_threshold_low": (
                        detection.auxiliary.overlap_filtering.asymmetric_threshold_low
                    ),
                },
            },
            "position_matching": {
                "iou_threshold": detection.position_matching.iou_threshold,
                "use_raw_prediction_id": detection.position_matching.use_raw_prediction_id,
            },
        },
    }
    return snapshot


def compute_config_payload(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Drop operational fields that must not affect config_hash."""

    payload = dict(snapshot)
    for key in (
        "name",
        "output",
        "cache_mode",
        "cache_dir",
        "run_id",
        "experiment",
        "replay_video_sha256",
        "replay_detector_sha256",
        "replay_reid_sha256",
    ):
        payload.pop(key, None)
    return payload


def _relative_or_absolute(path: Path, root: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(root.resolve()))
    except ValueError:
        return str(resolved)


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
        resolved_config = Path(config_path)
        if not resolved_config.is_absolute():
            resolved_config = (root / resolved_config).resolve()
    bytes_value = payload.get("bytes")
    sha_value = payload.get("sha256")
    weights_path = Path(weights)
    if not weights_path.is_absolute():
        weights_path = (root / weights_path).resolve()
    return ModelAsset(
        weights_path=weights_path,
        config_path=resolved_config,
        bytes=int(bytes_value) if bytes_value is not None else None,
        sha256=str(sha_value) if sha_value is not None else None,
    )
