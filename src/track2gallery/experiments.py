"""Experiment snapshots, cached runs and sequential benchmarks."""

from __future__ import annotations

import csv
import json
import platform
import secrets
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from track2gallery.cache_store import YoloCacheReader, YoloCacheWriter, yolo_cache_available
from track2gallery.config_io import (
    ConfigIOError,
    canonical_hash,
    deep_merge,
    load_experiment,
    load_mapping,
    validate_override_paths,
)
from track2gallery.decoded import DecodedFrame
from track2gallery.device import runtime_report
from track2gallery.models.safe_load import sha256_file
from track2gallery.pipeline import (
    Detector,
    Encoder,
    GalleryBuilder,
    PipelineError,
    _load_detector,
    build_detector_cache_id,
)
from track2gallery.settings import (
    ConfigError,
    PipelineConfig,
    compute_config_payload,
    expand_config_payload,
    load_pipeline_config,
    pipeline_config_from_payload,
)
from track2gallery.video import VideoError, iter_frames


class ExperimentError(RuntimeError):
    """Raised when an experiment cannot be prepared or completed."""


def new_run_id() -> str:
    """Return a unique UTC run identifier."""

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{secrets.token_hex(3)}"


def resolve_experiment_config(
    shared_path: Path,
    experiment_path: Path | None = None,
    *,
    root: Path | None = None,
    cli_overrides: dict[str, Any] | None = None,
) -> tuple[str, PipelineConfig, dict[str, Any], dict[str, Any]]:
    """Merge defaults, shared settings, experiment overrides and CLI values."""

    base_root = root if root is not None else Path.cwd()
    try:
        shared = load_mapping(shared_path)
    except ConfigIOError as exc:
        raise ExperimentError(str(exc)) from exc
    name = "shared"
    overrides: dict[str, Any] = {}
    if experiment_path is not None:
        try:
            name, overrides = load_experiment(experiment_path)
            validate_override_paths(overrides, name)
        except ConfigIOError as exc:
            raise ExperimentError(str(exc)) from exc
    merged = deep_merge(shared, overrides)
    if cli_overrides:
        merged = deep_merge(merged, cli_overrides)
    snapshot_root = merged.get("path_root")
    config_root = Path(snapshot_root) if isinstance(snapshot_root, str) else base_root
    try:
        config = pipeline_config_from_payload(merged, config_root)
    except ConfigError as exc:
        raise ExperimentError(f"{name}: {exc}") from exc
    snapshot = expand_config_payload(config)
    return name, config, snapshot, overrides


def attach_replay_hashes(
    snapshot: dict[str, Any], source: Path, config: PipelineConfig
) -> None:
    """Record input hashes so a later replay can refuse incompatible files."""

    snapshot["replay_video_sha256"] = sha256_file(source)
    if config.detector.weights_path.is_file():
        snapshot["replay_detector_sha256"] = sha256_file(config.detector.weights_path)
    elif config.detector.sha256:
        snapshot["replay_detector_sha256"] = config.detector.sha256
    if config.reid.weights_path.is_file():
        snapshot["replay_reid_sha256"] = sha256_file(config.reid.weights_path)
    elif config.reid.sha256:
        snapshot["replay_reid_sha256"] = config.reid.sha256


def precompute_detector_cache(
    source: Path,
    config: PipelineConfig,
    cache_dir: Path,
    detector: Detector | None = None,
) -> dict[str, int | str]:
    """Ensure the YOLO cache exists without running Re-ID or writing a gallery."""

    cache_id = build_detector_cache_id(source, config, detector)
    if yolo_cache_available(cache_dir, cache_id):
        reader = YoloCacheReader(cache_dir, cache_id)
        return {
            "detector_cache_id": cache_id,
            "frames_processed": reader.frame_count,
            "yolo_frames_inferred": 0,
            "yolo_cache_hits": reader.frame_count,
        }
    detector = detector or _load_detector(config)
    infer_decoded = getattr(detector, "infer_decoded", None)
    if infer_decoded is None:
        raise ExperimentError("cache requires a detector that exposes infer_decoded")
    writer = YoloCacheWriter(cache_dir, cache_id)
    frames = 0
    try:
        for frame in iter_frames(source):
            decoded = infer_decoded(frame.image, frame.frame_index)
            height, width = frame.image.shape[:2]
            writer.add(
                DecodedFrame(
                    frame_index=frame.frame_index,
                    timestamp_ms=frame.timestamp_ms,
                    time_source=frame.time_source,
                    width=width,
                    height=height,
                    ratio=decoded.ratio,
                    pad=decoded.pad,
                    predictions=decoded.predictions,
                )
            )
            frames += 1
        writer.finalize()
    except (VideoError, Exception):
        writer.abort()
        raise
    inferred = int(getattr(detector, "frames_inferred", frames))
    return {
        "detector_cache_id": cache_id,
        "frames_processed": frames,
        "yolo_frames_inferred": inferred if inferred else frames,
        "yolo_cache_hits": 0,
    }


def run_experiment(
    *,
    source: Path,
    shared_config: Path,
    experiment: Path | None = None,
    output_root: Path = Path("outputs"),
    cache_dir: Path = Path("cache"),
    cache_mode: str = "auto",
    detector: Detector | None = None,
    encoder: Encoder | None = None,
    root: Path | None = None,
    cli_overrides: dict[str, Any] | None = None,
) -> Path:
    """Create a new run directory, snapshot the config and build a gallery."""

    if cache_mode not in {"auto", "readonly", "off"}:
        raise ExperimentError("cache_mode must be auto, readonly or off")
    name, config, snapshot, overrides = resolve_experiment_config(
        shared_config, experiment, root=root, cli_overrides=cli_overrides
    )
    run_id = new_run_id()
    run_dir = output_root / run_id
    if run_dir.exists():
        raise ExperimentError(f"run directory already exists: {run_dir}")
    run_dir.mkdir(parents=True)
    attach_replay_hashes(snapshot, source, config)
    _write_json(run_dir / "config.json", snapshot)
    started = datetime.now(UTC)
    metadata = _base_metadata(
        name=name,
        run_id=run_id,
        snapshot=snapshot,
        source=source,
        config=config,
        cache_mode=cache_mode,
        cache_dir=cache_dir,
        started=started,
        overrides=overrides,
    )
    metadata["status"] = "running"
    _write_json(run_dir / "metadata.json", metadata)
    timer = time.perf_counter()
    try:
        _check_replay_inputs(shared_config, source, config)
        builder = GalleryBuilder(
            config,
            detector=detector,
            encoder=encoder,
            cache_mode=cache_mode,
            cache_dir=cache_dir,
        )
        builder.run(source, run_dir / "gallery")
        elapsed = time.perf_counter() - timer
        metrics = _metrics_from_stats(builder.last_stats, elapsed, cache_mode)
        _write_json(run_dir / "metrics.json", metrics)
        metadata.update(
            {
                "status": "succeeded",
                "finished_utc": datetime.now(UTC).isoformat(),
                "detector_cache_id": builder.last_stats.detector_cache_id,
                "failure_reason": "",
            }
        )
        _write_json(run_dir / "metadata.json", metadata)
    except (ExperimentError, PipelineError, ConfigError, OSError, ValueError) as exc:
        metadata.update(
            {
                "status": "failed",
                "finished_utc": datetime.now(UTC).isoformat(),
                "failure_reason": str(exc),
            }
        )
        _write_json(run_dir / "metadata.json", metadata)
        raise ExperimentError(str(exc)) from exc
    return run_dir


def run_benchmark(
    *,
    source: Path,
    shared_config: Path,
    experiments_dir: Path,
    output_root: Path = Path("outputs"),
    cache_dir: Path = Path("cache"),
    cache_mode: str = "auto",
    detector: Detector | None = None,
    encoder: Encoder | None = None,
    root: Path | None = None,
    cli_overrides: dict[str, Any] | None = None,
) -> tuple[Path, int]:
    """Run experiment files in filename order and write a comparison CSV."""

    files = sorted(
        [
            path
            for path in experiments_dir.iterdir()
            if path.suffix.lower() in {".yaml", ".yml", ".json"}
        ]
    )
    if not files:
        raise ExperimentError(f"no experiment files in {experiments_dir}")
    batch_id = new_run_id()
    batch_dir = output_root / "benchmarks" / batch_id
    batch_dir.mkdir(parents=True)
    rows: list[dict[str, object]] = []
    failures: list[str] = []
    for path in files:
        row: dict[str, object] = {
            "experiment": path.stem,
            "config_diff": "",
            "status": "failed",
            "run_id": "",
            "result_path": "",
        }
        try:
            name, _config, _snapshot, overrides = resolve_experiment_config(
                shared_config, path, root=root, cli_overrides=cli_overrides
            )
            row["experiment"] = name
            row["config_diff"] = json.dumps(overrides, sort_keys=True)
            run_dir = run_experiment(
                source=source,
                shared_config=shared_config,
                experiment=path,
                output_root=output_root,
                cache_dir=cache_dir,
                cache_mode=cache_mode,
                detector=detector,
                encoder=encoder,
                root=root,
                cli_overrides=cli_overrides,
            )
            metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
            row.update(
                {
                    "status": "succeeded",
                    "run_id": run_dir.name,
                    "result_path": str(run_dir.relative_to(output_root)),
                    "yolo_frames_inferred": metrics["yolo_frames_inferred"],
                    "reid_computed": metrics["reid_computed"],
                    "primary_candidates": metrics.get("primary_candidates"),
                    "rejected_too_small": metrics.get("rejected_too_small"),
                    "rejected_border": metrics.get("rejected_border"),
                    "rejected_overlap": metrics.get("rejected_overlap"),
                    "images": metrics.get("images"),
                    "elapsed_seconds": metrics.get("elapsed_seconds"),
                    "cache_mode": cache_mode,
                }
            )
        except (ExperimentError, ConfigIOError, OSError, ValueError) as exc:
            row["status"] = "failed"
            row["failure_reason"] = str(exc)
            failures.append(f"{path.name}: {exc}")
        rows.append(row)
    summary = batch_dir / "summary.csv"
    fieldnames = [
        "experiment",
        "config_diff",
        "status",
        "run_id",
        "result_path",
        "yolo_frames_inferred",
        "reid_computed",
        "primary_candidates",
        "rejected_too_small",
        "rejected_border",
        "rejected_overlap",
        "images",
        "elapsed_seconds",
        "cache_mode",
        "failure_reason",
    ]
    with summary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})
    if failures:
        (batch_dir / "failures.txt").write_text("\n".join(failures) + "\n", encoding="utf-8")
        return summary, 1
    return summary, 0


def _check_replay_inputs(shared_config: Path, source: Path, config: PipelineConfig) -> None:
    payload = config.payload or {}
    if not payload and shared_config.is_file():
        try:
            payload = load_mapping(shared_config)
        except ConfigIOError:
            payload = {}
    recorded_video = payload.get("replay_video_sha256")
    if isinstance(recorded_video, str) and recorded_video:
        actual = sha256_file(source)
        if actual != recorded_video:
            raise ExperimentError("replay refused: video hash does not match the snapshot")
    for name, asset in (("detector", config.detector), ("reid", config.reid)):
        recorded = payload.get(f"replay_{name}_sha256")
        if not isinstance(recorded, str) or not recorded:
            continue
        actual = (
            sha256_file(asset.weights_path) if asset.weights_path.is_file() else asset.sha256
        )
        if actual != recorded:
            raise ExperimentError(f"replay refused: {name} hash does not match the snapshot")


def _base_metadata(
    *,
    name: str,
    run_id: str,
    snapshot: dict[str, Any],
    source: Path,
    config: PipelineConfig,
    cache_mode: str,
    cache_dir: Path,
    started: datetime,
    overrides: dict[str, Any],
) -> dict[str, Any]:
    git_sha, dirty = _git_state()
    snapshot_for_hash = compute_config_payload(snapshot)
    return {
        "experiment": name,
        "run_id": run_id,
        "config_hash": canonical_hash(snapshot_for_hash),
        "started_utc": started.isoformat(),
        "finished_utc": "",
        "status": "running",
        "git_sha": git_sha,
        "git_dirty": dirty,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "seed": config.seed,
        "device": config.device,
        "detector_device": config.detector_device,
        "reid_device": config.reid_device,
        "reid_batch_size": config.reid_batch_size,
        "precision": config.precision,
        "runtime": runtime_report(),
        "video_sha256": sha256_file(source) if source.is_file() else "",
        "detector_sha256": (
            sha256_file(config.detector.weights_path)
            if config.detector.weights_path.is_file()
            else config.detector.sha256
        ),
        "reid_sha256": (
            sha256_file(config.reid.weights_path)
            if config.reid.weights_path.is_file()
            else config.reid.sha256
        ),
        "cache_mode": cache_mode,
        "cache_dir": str(cache_dir),
        "overrides": overrides,
        "failure_reason": "",
    }


def _metrics_from_stats(stats: Any, elapsed: float, cache_mode: str) -> dict[str, Any]:
    payload = {
        "frames_processed": stats.frames_processed,
        "yolo_frames_inferred": stats.yolo_frames_inferred,
        "yolo_forward_calls": stats.yolo_forward_calls,
        "yolo_cache_hits": stats.yolo_cache_hits,
        "reid_requests": stats.reid_requests,
        "reid_unique_keys": stats.reid_unique_keys,
        "reid_cache_hits": stats.reid_cache_hits,
        "reid_computed": stats.reid_computed,
        "elapsed_seconds": elapsed,
        "cache_mode": cache_mode,
        "detector_cache_id": stats.detector_cache_id,
    }
    payload.update(stats.extra)
    return payload


def _git_state() -> tuple[str, bool]:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--short"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        return sha, dirty
    except (OSError, subprocess.CalledProcessError):
        return "", True


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_shared_config(path: Path, root: Path | None = None) -> PipelineConfig:
    """Load a shared or snapshot configuration file."""

    return load_pipeline_config(path, root=root)
