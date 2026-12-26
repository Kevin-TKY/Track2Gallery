"""Shared helpers for synthetic video and injected models."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from track2gallery.detection_config import DetectionConfig
from track2gallery.filtering.dual_nms import RawPrediction, filter_frame
from track2gallery.structures import BoundingBox, Detection

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "task01.json"


def write_video(path: Path, frames: list[np.ndarray], fps: float = 5.0) -> None:
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError("failed to create synthetic video")
    for frame in frames:
        writer.write(frame)
    writer.release()


def fixture_detections() -> list[tuple[int, int, BoundingBox, float]]:
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
    rows = []
    for detection_id, frame_index, x1, y1, x2, y2, confidence in payload["detections"]:
        rows.append(
            (
                int(detection_id),
                int(frame_index),
                BoundingBox(x1, y1, x2, y2),
                float(confidence),
            )
        )
    return rows


def filtered_fixture() -> list[Detection]:
    """Apply production filtering and preserve fixture IDs to verify tracker membership."""

    frames: dict[int, list[RawPrediction]] = {}
    for raw_id, index, box, score in fixture_detections():
        frames.setdefault(index, []).append(
            RawPrediction(raw_id, box.x1, box.y1, box.x2, box.y2, score)
        )
    return [
        Detection(item.raw_prediction_id, index, item.bbox, item.confidence)
        for index, raw in frames.items()
        for item in filter_frame(raw, 800, 300, DetectionConfig()).kept
    ]


def color_for(detection_id: int) -> tuple[int, int, int]:
    return (
        (40 + detection_id * 15) % 256,
        (80 + detection_id * 9) % 256,
        (120 + detection_id * 5) % 256,
    )


def painted_frames(width: int = 800, height: int = 300, count: int = 10) -> list[np.ndarray]:
    frames = [np.zeros((height, width, 3), dtype=np.uint8) for _ in range(count)]
    for detection_id, frame_index, box, _confidence in fixture_detections():
        if frame_index >= count:
            continue
        color = color_for(detection_id)
        x1, y1, x2, y2 = int(box.x1), int(box.y1), int(box.x2), int(box.y2)
        frames[frame_index][y1:y2, x1:x2] = color
        frames[frame_index][0:8, 0:8] = (frame_index * 20, 30, 200)
    return frames


class FixtureDetector:
    """Return the Task 01 fixture boxes for the matching frame."""

    def predict_raw(self, frame_bgr: np.ndarray, frame_index: int) -> list[RawPrediction]:
        del frame_bgr
        return [
            RawPrediction(raw_id, box.x1, box.y1, box.x2, box.y2, confidence)
            for raw_id, frame, box, confidence in fixture_detections()
            if frame == frame_index
        ]


class TableEncoder:
    """Return vectors whose cosine scores match the Task 02 chain fixture."""

    def __init__(self) -> None:
        head = np.array([0.90, np.sqrt(1.0 - 0.90**2)], dtype=np.float32)
        perpendicular = np.array([-head[1], head[0]], dtype=np.float32)
        second = 0.10 * head + np.sqrt(1.0 - 0.10**2) * perpendicular
        self.vectors = {
            7: np.array([1.0, 0.0], dtype=np.float32),
            8: second.astype(np.float32),
            10: head.astype(np.float32),
        }

    def encode(self, frame_bgr: np.ndarray, detection: Detection) -> np.ndarray:
        del frame_bgr
        if detection.detection_id in self.vectors:
            return self.vectors[detection.detection_id]
        vector = np.zeros(2, dtype=np.float32)
        vector[detection.detection_id % 2] = 1.0
        return vector
