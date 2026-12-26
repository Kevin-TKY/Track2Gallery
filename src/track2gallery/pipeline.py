"""End-to-end gallery construction for one video."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import numpy as np

from track2gallery.association import associate_tracklets
from track2gallery.export import write_gallery
from track2gallery.models.safe_load import ModelLoadError
from track2gallery.settings import PipelineConfig
from track2gallery.structures import BoundingBox, Detection
from track2gallery.tracking.centroid import build_tracklets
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
        frames: dict[int, np.ndarray] = {}
        timestamps: dict[int, tuple[float | None, str]] = {}
        next_id = 1
        try:
            for frame in iter_frames(source_path):
                timestamps[frame.frame_index] = (frame.timestamp_ms, frame.time_source)
                found = detector.detect(frame.image, frame.frame_index)
                if found:
                    frames[frame.frame_index] = frame.image
                for box, confidence in found:
                    detections.append(Detection(next_id, frame.frame_index, box, confidence))
                    next_id += 1
        except VideoError as exc:
            raise PipelineError(str(exc)) from exc

        tracking = build_tracklets(detections, self.config.tracking)
        features: dict[int, np.ndarray] = {}
        for tracklet in tracking.tracklets:
            for endpoint in (tracklet.detections[0], tracklet.detections[-1]):
                if endpoint.detection_id not in features:
                    features[endpoint.detection_id] = encoder.encode(
                        frames[endpoint.frame_index], endpoint
                    )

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
            "association_threshold": self.config.association_threshold,
            "score_method": self.config.score_method,
            "device": self.config.device,
            "detector_weights": str(self.config.detector.weights_path.name),
            "reid_weights": str(self.config.reid.weights_path.name),
        }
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
