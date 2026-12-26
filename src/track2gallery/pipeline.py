"""End-to-end gallery construction for one video."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol

import numpy as np

from track2gallery.association import associate_tracklets
from track2gallery.cache_store import (
    CacheError,
    ReidCache,
    YoloCacheReader,
    YoloCacheWriter,
    detector_cache_id,
    reid_feature_key,
)
from track2gallery.decoded import (
    CACHE_FORMAT_VERSION,
    DECODE_VERSION,
    DecodedFrame,
    raw_predictions_from_decoded,
)
from track2gallery.export import DetectionTrace, stage_crop, write_gallery
from track2gallery.filtering.dual_nms import RawPrediction, filter_frame
from track2gallery.models.reid import crop_detection
from track2gallery.models.safe_load import ModelLoadError, sha256_file
from track2gallery.settings import PipelineConfig
from track2gallery.structures import Detection, TrackingResult
from track2gallery.tracking.centroid import track_detections
from track2gallery.video import VideoError, iter_frames


class Detector(Protocol):
    def predict_raw(self, frame_bgr: np.ndarray, frame_index: int) -> list[RawPrediction]:
        """Return original-frame predictions before NMS."""


class Encoder(Protocol):
    def encode(self, frame_bgr: np.ndarray, detection: Detection) -> np.ndarray:
        """Return an appearance vector for one detection."""


class PipelineError(RuntimeError):
    """Raised when gallery construction cannot continue."""


@dataclass
class InferenceStats:
    """Counters collected while building one gallery."""

    frames_processed: int = 0
    yolo_frames_inferred: int = 0
    yolo_forward_calls: int = 0
    yolo_cache_hits: int = 0
    reid_requests: int = 0
    reid_unique_keys: int = 0
    reid_cache_hits: int = 0
    reid_computed: int = 0
    detector_cache_id: str = ""
    extra: dict[str, object] = field(default_factory=dict)


def cosine_score(left: np.ndarray, right: np.ndarray) -> float:
    """Return the dot product of two L2-normalized vectors."""

    return float(np.dot(left, right))


class GalleryBuilder:
    """Run detection, tracking, association and gallery export."""

    def __init__(
        self,
        config: PipelineConfig,
        detector: Detector | None = None,
        encoder: Encoder | None = None,
        *,
        cache_mode: str = "off",
        cache_dir: Path | None = None,
    ) -> None:
        if cache_mode not in {"auto", "readonly", "off"}:
            raise PipelineError("cache_mode must be auto, readonly or off")
        self.config = config
        self.detector = detector
        self.encoder = encoder
        self.cache_mode = cache_mode
        self.cache_dir = Path(cache_dir) if cache_dir is not None else Path("cache")
        self.last_stats = InferenceStats()

    def run(self, source: str | Path, output_dir: str | Path) -> Path:
        source_path = Path(source)
        destination = Path(output_dir)
        if not source_path.is_file():
            raise PipelineError(f"source video does not exist: {source_path}")
        _prepare_output(destination)
        stats = InferenceStats()
        detector = self.detector
        encoder = self.encoder
        cache_id = ""
        cached_iter = None
        writer: YoloCacheWriter | None = None

        if self.cache_mode != "off":
            cache_id = build_detector_cache_id(source_path, self.config, detector)
            stats.detector_cache_id = cache_id
            try:
                cached_iter = YoloCacheReader(self.cache_dir, cache_id).iter_frames()
            except CacheError as exc:
                if self.cache_mode == "readonly":
                    raise PipelineError(
                        f"yolo cache: missing compatible detector cache ({exc})"
                    ) from exc
                detector = detector or _load_detector(self.config)
                writer = YoloCacheWriter(self.cache_dir, cache_id)
        else:
            detector = detector or _load_detector(self.config)

        detections: list[Detection] = []
        traces: dict[int, DetectionTrace] = {}
        timestamps: dict[int, tuple[float | None, str]] = {}
        next_id = 1
        filter_rejected: dict[int, str] = {}
        primary_candidates = 0
        rejected_too_small = 0
        rejected_border = 0
        rejected_overlap = 0
        sent_to_tracking = 0
        auxiliary_nms = 0
        auxiliary_groups = 0
        occlusion_groups = 0
        tracking_inputs: list[Detection] = []
        try:
            for frame in iter_frames(source_path):
                stats.frames_processed += 1
                height, width = frame.image.shape[:2]
                raw_items = _frame_raw_predictions(
                    frame.image,
                    frame.frame_index,
                    frame.timestamp_ms,
                    frame.time_source,
                    width,
                    height,
                    self.config,
                    detector,
                    cached_iter,
                    writer,
                    stats,
                )
                filtered = filter_frame(raw_items, width, height, self.config.detection)
                primary_candidates += len(filtered.kept) + len(filtered.rejected)
                auxiliary_nms += filtered.auxiliary_nms_count
                auxiliary_groups += filtered.auxiliary_group_count
                occlusion_groups += filtered.occlusion_group_count
                frame_candidates = [*filtered.kept, *filtered.rejected]
                if frame_candidates:
                    timestamps[frame.frame_index] = (frame.timestamp_ms, frame.time_source)
                for candidate in frame_candidates:
                    detection = Detection(
                        next_id,
                        frame.frame_index,
                        candidate.bbox,
                        candidate.confidence,
                    )
                    detections.append(detection)
                    traces[next_id] = DetectionTrace(
                        raw_prediction_id=candidate.raw_prediction_id,
                        overlap_match=candidate.overlap_match,
                        overlap_group=candidate.overlap_group,
                        overlap_iou=candidate.overlap_iou,
                    )
                    if candidate.rejection_reason:
                        filter_rejected[next_id] = candidate.rejection_reason
                        if candidate.rejection_reason == "too_small":
                            rejected_too_small += 1
                        elif candidate.rejection_reason == "border":
                            rejected_border += 1
                        elif candidate.rejection_reason == "overlap":
                            rejected_overlap += 1
                    else:
                        tracking_inputs.append(detection)
                        sent_to_tracking += 1
                    next_id += 1
            if cached_iter is not None and next(cached_iter, None) is not None:
                raise PipelineError("yolo cache has extra frames")
            if writer is not None:
                writer.finalize()
        except (VideoError, CacheError) as exc:
            if writer is not None:
                writer.abort()
            raise PipelineError(str(exc)) from exc
        except Exception:
            if writer is not None:
                writer.abort()
            raise

        del cached_iter
        tracking = track_detections(tracking_inputs, self.config.tracking)
        tracking = TrackingResult(
            tracklets=tracking.tracklets, rejected=filter_rejected | tracking.rejected
        )

        with TemporaryDirectory(dir=destination, prefix=".crops-") as temporary:
            staged = Path(temporary)
            bounds: dict[int, tuple[int, int, int, int]] = {}
            endpoints = _stage_crops(
                source_path, tracking, staged, bounds, stats.frames_processed
            )
            features = _encode_endpoints(
                endpoints, encoder, self.config, self.cache_mode, self.cache_dir, stats
            )

            def score(previous: Detection, current: Detection) -> float:
                return cosine_score(
                    features[previous.detection_id], features[current.detection_id]
                )

            association = associate_tracklets(
                tracking.tracklets, score, threshold=self.config.association_threshold
            )
            kept = sum(len(tracklet.detections) for tracklet in tracking.tracklets)
            too_short = sum(1 for reason in tracking.rejected.values() if reason == "too_short")
            retention = None if primary_candidates == 0 else kept / primary_candidates
            summary = {
                "source_id": source_path.name,
                "detections": len(detections),
                "rejected": len(tracking.rejected),
                "tracklets": len(tracking.tracklets),
                "identities": len(association.identities),
                "images": kept,
                "reid_images": stats.reid_requests,
                "association_threshold": self.config.association_threshold,
                "score_method": self.config.score_method,
                "device": self.config.device,
                "detector_device": self.config.detector_device,
                "reid_device": self.config.reid_device,
                "reid_batch_size": self.config.reid_batch_size,
                "precision": self.config.precision,
                "detector_weights": str(self.config.detector.weights_path.name),
                "reid_weights": str(self.config.reid.weights_path.name),
                "detection_mode": "dual_nms",
                "primary_candidates": primary_candidates,
                "rejected_too_small": rejected_too_small,
                "rejected_border": rejected_border,
                "rejected_overlap": rejected_overlap,
                "sent_to_tracking": sent_to_tracking,
                "auxiliary_nms": auxiliary_nms,
                "auxiliary_groups": auxiliary_groups,
                "occlusion_groups": occlusion_groups,
                "too_short": too_short,
                "retention": retention,
            }
            write_gallery(
                destination,
                source_id=source_path.name,
                camera_id=self.config.camera_id,
                detections=detections,
                staged=staged,
                bounds=bounds,
                timestamps=timestamps,
                tracking=tracking,
                association=association,
                summary=summary,
                traces=traces,
            )
        stats.extra = {
            **{
                key: summary[key]
                for key in (
                    "primary_candidates",
                    "rejected_too_small",
                    "rejected_border",
                    "rejected_overlap",
                    "sent_to_tracking",
                    "auxiliary_nms",
                    "auxiliary_groups",
                    "occlusion_groups",
                    "too_short",
                    "tracklets",
                    "identities",
                    "images",
                    "retention",
                )
            },
            "detector_requested": (
                self.config.devices.detector_requested
                if self.config.devices
                else self.config.device
            ),
            "reid_requested": (
                self.config.devices.reid_requested
                if self.config.devices
                else self.config.device
            ),
            "detector_resolved": self.config.detector_device,
            "reid_resolved": self.config.reid_device,
            "detector_forward_device": getattr(detector, "forward_device", "")
            if stats.yolo_frames_inferred
            else "",
            "reid_forward_device": stats.extra.get("reid_forward_device", "")
            if stats.reid_computed
            else "",
            "detector_forward_executed": stats.yolo_frames_inferred > 0,
            "reid_forward_executed": stats.reid_computed > 0,
            "reid_batch_size": self.config.reid_batch_size,
            "precision": self.config.precision,
            "fallback": False,
        }
        self.last_stats = stats
        return destination


def build_detector_cache_id(
    source: Path, config: PipelineConfig, detector: Detector | None = None
) -> str:
    """Build the YOLO cache key from video, weights and preprocess settings."""

    weights_hash = _digest_or_fallback(config.detector.weights_path, config.detector.sha256)
    architecture = "injected-detector"
    if detector is not None:
        architecture = getattr(detector, "architecture", architecture)
    elif config.payload and isinstance(config.payload.get("detector"), dict):
        architecture = str(config.payload["detector"].get("architecture", "YOLOv5"))
    return detector_cache_id(
        {
            "video_sha256": sha256_file(source),
            "frame_start": 0,
            "frame_end": None,
            "frame_stride": 1,
            "decode": "opencv-sequential",
            "preprocess": "letterbox-stride-rgb-div255",
            "architecture": architecture,
            "weights_sha256": weights_hash,
            "imgsz": config.imgsz,
            "backend": config.detector_device,
            "precision": config.precision,
            "seed": config.seed,
            "decode_version": DECODE_VERSION,
            "format_version": CACHE_FORMAT_VERSION,
        }
    )


def _frame_raw_predictions(
    image: np.ndarray,
    frame_index: int,
    timestamp_ms: float | None,
    time_source: str,
    width: int,
    height: int,
    config: PipelineConfig,
    detector: Detector | None,
    cached_iter,
    writer: YoloCacheWriter | None,
    stats: InferenceStats,
) -> list[RawPrediction]:
    if cached_iter is not None:
        try:
            decoded = next(cached_iter)
        except StopIteration as exc:
            raise CacheError(f"yolo cache is missing frame {frame_index}") from exc
        if decoded.frame_index != frame_index:
            raise CacheError(
                f"yolo cache frame order mismatch: expected {frame_index}, "
                f"found {decoded.frame_index}"
            )
        stats.yolo_cache_hits += 1
        return raw_predictions_from_decoded(decoded, config.classes)

    if detector is None:
        raise PipelineError("detector is required when the YOLO cache is missing")
    infer_decoded = getattr(detector, "infer_decoded", None)
    if infer_decoded is not None:
        decoded = infer_decoded(image, frame_index)
        decoded = DecodedFrame(
            frame_index=frame_index,
            timestamp_ms=timestamp_ms,
            time_source=time_source,
            width=width,
            height=height,
            ratio=decoded.ratio,
            pad=decoded.pad,
            predictions=np.array(decoded.predictions, copy=True),
        )
        stats.yolo_frames_inferred += 1
        stats.yolo_forward_calls += 1
        if writer is not None:
            writer.add(decoded)
        return raw_predictions_from_decoded(decoded, config.classes)

    predict_raw = getattr(detector, "predict_raw", None)
    if predict_raw is None:
        raise PipelineError("dual-NMS mode requires a detector that exposes predict_raw")
    raw_items = [
        item if isinstance(item, RawPrediction) else RawPrediction(*item)
        for item in predict_raw(image, frame_index)
    ]
    stats.yolo_frames_inferred += 1
    stats.yolo_forward_calls += 1
    if writer is not None:
        writer.add(
            _decoded_from_raw(raw_items, frame_index, timestamp_ms, time_source, width, height)
        )
    return raw_items


def _decoded_from_raw(
    items: list[RawPrediction],
    frame_index: int,
    timestamp_ms: float | None,
    time_source: str,
    width: int,
    height: int,
) -> DecodedFrame:
    from track2gallery.decoded import encode_test_boxes

    packed = [
        (item.raw_prediction_id, item.confidence, item.x1, item.y1, item.x2, item.y2)
        for item in items
    ]
    return DecodedFrame(
        frame_index=frame_index,
        timestamp_ms=timestamp_ms,
        time_source=time_source,
        width=width,
        height=height,
        ratio=1.0,
        pad=(0.0, 0.0),
        predictions=encode_test_boxes(packed),
    )


def _stage_crops(
    source: Path,
    tracking: TrackingResult,
    staged: Path,
    bounds: dict[int, tuple[int, int, int, int]],
    frame_count: int,
) -> Iterator[tuple[np.ndarray, Detection]]:
    """Stream kept JPEGs to disk and yield lossless endpoint inputs in frame order."""

    if not tracking.tracklets:
        return
    by_frame: dict[int, list[Detection]] = defaultdict(list)
    endpoints: dict[int, int] = defaultdict(int)
    for tracklet in tracking.tracklets:
        for item in tracklet.detections:
            by_frame[item.frame_index].append(item)
        for endpoint in (tracklet.detections[0], tracklet.detections[-1]):
            endpoints[endpoint.detection_id] += 1

    count = 0
    try:
        for frame in iter_frames(source):
            count += 1
            for item in by_frame.pop(frame.frame_index, []):
                bounds[item.detection_id] = stage_crop(staged, frame.image, item)
                for _ in range(endpoints.get(item.detection_id, 0)):
                    yield frame.image, item
    except VideoError as exc:
        raise PipelineError(str(exc)) from exc
    if by_frame or count != frame_count:
        raise PipelineError("video frame count changed during gallery export")


def _encode_endpoints(
    requests: Iterable[tuple[np.ndarray, Detection]],
    encoder: Encoder | None,
    config: PipelineConfig,
    cache_mode: str,
    cache_dir: Path,
    stats: InferenceStats,
) -> dict[int, np.ndarray]:
    """Keep at most one Re-ID batch of input frames and deduplicate across batches."""

    key_encoder = encoder
    key_parts = None
    feature_dim = int(getattr(encoder, "feature_dim", 0) or 0)
    cache = None if cache_mode == "off" else ReidCache(cache_dir)
    resolved: dict[str, np.ndarray] = {}
    features: dict[int, np.ndarray] = {}
    items = iter(requests)
    while batch := list(islice(items, config.reid_batch_size)):
        stats.reid_requests += len(batch)
        if key_parts is None:
            key_parts = _reid_key_parts(config, key_encoder)
        pending: dict[str, tuple[np.ndarray, Detection]] = {}
        keys: dict[int, str] = {}
        for frame, detection in batch:
            tensor = _preprocess_for_key(frame, detection, key_encoder)
            key = reid_feature_key(key_parts, tensor)
            keys[detection.detection_id] = key
            if key in resolved or key in pending:
                continue
            try:
                cached = cache.get(key, feature_dim) if cache is not None else None
            except CacheError as exc:
                if cache_mode == "readonly":
                    raise PipelineError(f"reid cache: damaged embedding for {key}") from exc
                cached = None
            if cached is not None:
                resolved[key] = cached
                stats.reid_cache_hits += 1
            elif cache_mode == "readonly":
                raise PipelineError("reid cache: missing embedding")
            else:
                pending[key] = (frame, detection)
        if pending:
            encoder = encoder or _load_encoder(config)
            feature_dim = int(getattr(encoder, "feature_dim", 0) or feature_dim)
            encode_batch = getattr(encoder, "encode_batch", None)
            vectors = (
                encode_batch(list(pending.values()))
                if encode_batch is not None
                else [encoder.encode(*pair) for pair in pending.values()]
            )
            for key, vector in zip(pending, vectors, strict=True):
                array = np.asarray(vector, dtype=np.float32)
                if not feature_dim and array.ndim == 1:
                    feature_dim = array.shape[0]
                if (
                    not feature_dim
                    or array.shape != (feature_dim,)
                    or not np.isfinite(array).all()
                ):
                    raise PipelineError("Re-ID produced an invalid feature vector")
                resolved[key] = array
                stats.reid_computed += 1
                if cache is not None:
                    cache.put(key, array, feature_dim)
            stats.extra["reid_forward_device"] = getattr(encoder, "forward_device", "")
            stats.extra["reid_forward_calls"] = int(getattr(encoder, "forward_calls", 0) or 0)
        features.update({item: resolved[key] for item, key in keys.items()})
        del batch, pending, frame, tensor
    stats.reid_unique_keys = len(resolved)
    return features


def _preprocess_for_key(
    frame: np.ndarray, detection: Detection, encoder: Encoder | None
) -> np.ndarray:
    preprocess = getattr(encoder, "preprocess_tensor", None) if encoder is not None else None
    if preprocess is not None:
        return np.asarray(preprocess(frame, detection))
    crop = crop_detection(frame, detection.bbox)
    return np.ascontiguousarray(crop)


def _reid_key_parts(config: PipelineConfig, encoder: Encoder | None) -> dict[str, object]:
    architecture = "injected-encoder"
    if encoder is not None:
        architecture = getattr(encoder, "architecture", architecture)
    elif config.payload and isinstance(config.payload.get("reid"), dict):
        architecture = str(config.payload["reid"].get("architecture", "swin"))
    return {
        "architecture": architecture,
        "weights_sha256": _digest_or_fallback(config.reid.weights_path, config.reid.sha256),
        "preprocess": "crop-bicubic-224-imagenet",
        "feature_layer": "classifier-bottleneck",
        "normalize": "l2",
        "precision": config.precision,
        "backend": config.reid_device,
        "format_version": CACHE_FORMAT_VERSION,
    }


def _digest_or_fallback(path: Path, configured: str | None) -> str:
    if path.is_file():
        return sha256_file(path)
    if configured:
        return configured
    return f"missing:{path.name}"


def _prepare_output(destination: Path) -> None:
    if destination.exists():
        if not destination.is_dir():
            raise PipelineError(f"output path exists and is not a directory: {destination}")
        if any(destination.iterdir()):
            raise PipelineError(f"output directory is not empty: {destination}")
    else:
        destination.mkdir(parents=True)


def _load_detector(config: PipelineConfig) -> Detector:
    from track2gallery.models.yolov5 import YOLOv5Detector

    if config.detector.config_path is None:
        raise PipelineError("detector.config_path is required for real inference")
    try:
        return YOLOv5Detector(
            config.detector.weights_path,
            config.detector.config_path,
            expected_bytes=config.detector.bytes,
            expected_sha256=config.detector.sha256,
            imgsz=config.imgsz,
            classes=config.classes,
            device=config.detector_device,
        )
    except ModelLoadError as exc:
        raise PipelineError(str(exc)) from exc


def _load_encoder(config: PipelineConfig) -> Encoder:
    from track2gallery.models.reid import SwinReIDEncoder

    if config.reid.config_path is None:
        raise PipelineError("reid.config_path is required for real inference")
    try:
        return SwinReIDEncoder(
            config.reid.weights_path,
            config.reid.config_path,
            expected_bytes=config.reid.bytes,
            expected_sha256=config.reid.sha256,
            device=config.reid_device,
            batch_size=config.reid_batch_size,
        )
    except ModelLoadError as exc:
        raise PipelineError(str(exc)) from exc
