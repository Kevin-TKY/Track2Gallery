"""Load JSON or YAML mappings and merge experiment overrides."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any


class ConfigIOError(ValueError):
    """Raised when a configuration file cannot be read or merged."""


def load_mapping(path: Path) -> dict[str, Any]:
    """Read a JSON or YAML object from disk."""

    if not path.is_file():
        raise ConfigIOError(f"config file does not exist: {path}")
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8")
    if suffix == ".json":
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ConfigIOError(f"config file is not valid JSON: {path}") from exc
    elif suffix in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as exc:
            raise ConfigIOError("PyYAML is required to read YAML configuration files") from exc
        try:
            payload = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ConfigIOError(f"config file is not valid YAML: {path}") from exc
    else:
        raise ConfigIOError(f"unsupported config format: {path}")
    if not isinstance(payload, dict):
        raise ConfigIOError("config root must be an object")
    return payload


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge mappings. Arrays are replaced. False and 0 are kept."""

    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def canonical_dumps(payload: Any) -> str:
    """Serialize a value as sorted compact JSON."""

    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def canonical_hash(payload: Any) -> str:
    """Return the SHA-256 hex digest of the canonical JSON form."""

    return hashlib.sha256(canonical_dumps(payload).encode("utf-8")).hexdigest()


def load_experiment(path: Path) -> tuple[str, dict[str, Any]]:
    """Read an experiment file with a name and override mapping."""

    payload = load_mapping(path)
    name = payload.get("name")
    if not isinstance(name, str) or not name:
        raise ConfigIOError(f"{path}: experiment name must be a non-empty string")
    overrides = payload.get("overrides", {})
    if overrides is None:
        overrides = {}
    if not isinstance(overrides, dict):
        raise ConfigIOError(f"{name}: overrides must be an object")
    unknown = set(payload) - {"name", "overrides"}
    if unknown:
        field = sorted(unknown)[0]
        raise ConfigIOError(f"{name}: unknown field {field}")
    return name, overrides


ALLOWED_OVERRIDE_PATHS = {
    "device",
    "runtime",
    "runtime.device",
    "runtime.precision",
    "camera_id",
    "seed",
    "precision",
    "detector",
    "detector.weights_path",
    "detector.config_path",
    "detector.bytes",
    "detector.sha256",
    "detector.imgsz",
    "detector.confidence_threshold",
    "detector.nms_iou_threshold",
    "detector.classes",
    "detector.architecture",
    "detector.device",
    "reid",
    "reid.weights_path",
    "reid.config_path",
    "reid.bytes",
    "reid.sha256",
    "reid.architecture",
    "reid.device",
    "reid.batch_size",
    "tracking",
    "tracking.min_area",
    "tracking.min_aspect_ratio",
    "tracking.max_aspect_ratio",
    "tracking.duplicate_threshold",
    "tracking.overlap_threshold",
    "tracking.max_distance",
    "tracking.max_frame_gap",
    "tracking.min_tracklet_length",
    "association",
    "association.threshold",
    "association.score_method",
    "detection",
    "detection.mode",
    "detection.device",
    "detection.primary",
    "detection.primary.confidence_threshold",
    "detection.primary.nms_iou_threshold",
    "detection.primary.min_height_ratio",
    "detection.primary.border_margin_ratio",
    "detection.auxiliary",
    "detection.auxiliary.confidence_threshold",
    "detection.auxiliary.nms_iou_threshold",
    "detection.auxiliary.duplicate_merging",
    "detection.auxiliary.duplicate_merging.enabled",
    "detection.auxiliary.duplicate_merging.threshold",
    "detection.auxiliary.duplicate_merging.method",
    "detection.auxiliary.overlap_filtering",
    "detection.auxiliary.overlap_filtering.threshold",
    "detection.auxiliary.overlap_filtering.asymmetric_threshold_high",
    "detection.auxiliary.overlap_filtering.asymmetric_threshold_low",
    "detection.position_matching",
    "detection.position_matching.iou_threshold",
    "detection.position_matching.use_raw_prediction_id",
}


def validate_override_paths(
    overrides: dict[str, Any], experiment: str, prefix: str = ""
) -> None:
    """Reject unknown override keys and report the experiment and field path."""

    for key, value in overrides.items():
        path = f"{prefix}.{key}" if prefix else key
        if path not in ALLOWED_OVERRIDE_PATHS:
            raise ConfigIOError(f"{experiment}: unknown field {path}")
        if isinstance(value, dict):
            validate_override_paths(value, experiment, path)
