"""End-to-end gallery construction for one video."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import numpy as np

from track2gallery.association import associate_tracklets
from track2gallery.export import DetectionTrace, write_gallery
from track2gallery.filtering.dual_nms import RawPrediction, filter_frame
from track2gallery.models.safe_load import ModelLoadError
from track2gallery.settings import PipelineConfig
from track2gallery.structures import BoundingBox, Detection, TrackingResult
from track2gallery.tracking.centroid import build_tracklets, track_detections
from track2gallery.video import VideoError, iter_frames


class Detector(Protocol):
    def detect(
        self, frame_bgr: np.ndarray, frame_index: int
    ) -> list[tuple[BoundingBox, float]]:
        """Return person boxes for one frame."""


class Encoder(Protocol):
    def encode(self, frame_bgr: np.ndarray, detection: Detection) -> np.ndarray:
        """Return an appearance vector for one detection."""


class PipelineError(RuntimeError):
    """Raised when gallery construction cannot continue."""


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
    ) -> None:
        self.config = config
        self.detector = detector
        self.encoder = encoder

    def run(self, source: str | Path, output_dir: str | Path) -> Path:
        source_path = Path(source)
        destination = Path(output_dir)
        if not source_path.is_file():
            raise PipelineError(f"source video does not exist: {source_path}")
        _prepare_output(destination)
        detector = self.detector or _load_detector(self.config)
        encoder = self.encoder or _load_encoder(self.config)

        detections: list[Detection] = []
        traces: dict[int, DetectionTrace] = {}
        frames: dict[int, np.ndarray] = {}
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
                timestamps[frame.frame_index] = (frame.timestamp_ms, frame.time_source)
                height, width = frame.image.shape[:2]
                if self.config.detection.mode == "legacy":
                    found = detector.detect(frame.image, frame.frame_index)
                    if found:
                        frames[frame.frame_index] = frame.image
                    for box, confidence in found:
                        detection = Detection(next_id, frame.frame_index, box, confidence)
                        detections.append(detection)
                        tracking_inputs.append(detection)
                        next_id += 1
                    continue

                predict_raw = getattr(detector, "predict_raw", None)
                if predict_raw is None:
                    raise PipelineError(
                        "dual-NMS mode requires a detector that exposes predict_raw"
                    )
                raw_items = [
                    item if isinstance(item, RawPrediction) else RawPrediction(*item)
                    for item in predict_raw(frame.image, frame.frame_index)
                ]
                filtered = filter_frame(raw_items, width, height, self.config.detection)
                primary_candidates += len(filtered.kept) + len(filtered.rejected)
                auxiliary_nms += filtered.auxiliary_nms_count
                auxiliary_groups += filtered.auxiliary_group_count
                occlusion_groups += filtered.occlusion_group_count
                frame_candidates = [*filtered.kept, *filtered.rejected]
                if filtered.kept:
                    frames[frame.frame_index] = frame.image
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
        except VideoError as exc:
            raise PipelineError(str(exc)) from exc

        if self.config.detection.mode == "legacy":
            tracking = build_tracklets(detections, self.config.tracking)
        else:
            tracking = track_detections(tracking_inputs, self.config.tracking)
            merged_rejected = dict(filter_rejected)
            merged_rejected.update(tracking.rejected)
            tracking = TrackingResult(tracklets=tracking.tracklets, rejected=merged_rejected)

        features: dict[int, np.ndarray] = {}
        reid_images = 0
        for tracklet in tracking.tracklets:
            for endpoint in (tracklet.detections[0], tracklet.detections[-1]):
                if endpoint.detection_id not in features:
                    features[endpoint.detection_id] = encoder.encode(
                        frames[endpoint.frame_index], endpoint
                    )
                    reid_images += 1

        def score(previous: Detection, current: Detection) -> float:
            return cosine_score(features[previous.detection_id], features[current.detection_id])

        association = associate_tracklets(
            tracking.tracklets, score, threshold=self.config.association_threshold
        )
        kept = sum(len(tracklet.detections) for tracklet in tracking.tracklets)
        summary = {
            "source_id": source_path.name,
            "detections": len(detections),
            "rejected": len(tracking.rejected),
            "tracklets": len(tracking.tracklets),
            "identities": len(association.identities),
            "images": kept,
            "reid_images": reid_images,
            "association_threshold": self.config.association_threshold,
            "score_method": self.config.score_method,
            "device": self.config.device,
            "detector_weights": str(self.config.detector.weights_path.name),
            "reid_weights": str(self.config.reid.weights_path.name),
            "detection_mode": self.config.detection.mode,
        }
        if self.config.detection.mode == "dual_nms":
            summary.update(
                {
                    "primary_candidates": primary_candidates,
                    "rejected_too_small": rejected_too_small,
                    "rejected_border": rejected_border,
                    "rejected_overlap": rejected_overlap,
                    "sent_to_tracking": sent_to_tracking,
                    "auxiliary_nms": auxiliary_nms,
                    "auxiliary_groups": auxiliary_groups,
                    "occlusion_groups": occlusion_groups,
                }
            )
        write_gallery(
            destination,
            source_id=source_path.name,
            camera_id=self.config.camera_id,
            detections=detections,
            frames=frames,
            timestamps=timestamps,
            tracking=tracking,
            association=association,
            summary=summary,
            traces=traces,
        )
        return destination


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
            confidence_threshold=config.confidence_threshold,
            nms_iou_threshold=config.nms_iou_threshold,
            classes=config.classes,
            device=config.device,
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
            device=config.device,
        )
    except ModelLoadError as exc:
        raise PipelineError(str(exc)) from exc


DetectorFactory = Callable[[PipelineConfig], Detector]
EncoderFactory = Callable[[PipelineConfig], Encoder]
