"""End-to-end dual-NMS gallery tests with injected pre-NMS boxes."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from tests.helpers import write_video
from track2gallery.filtering.dual_nms import RawPrediction
from track2gallery.pipeline import GalleryBuilder
from track2gallery.settings import load_pipeline_config
from track2gallery.structures import Detection

CASE = [
    (1, 0.90, 200.0, 200.0, 400.0, 600.0),
    (2, 0.60, 220.0, 200.0, 420.0, 600.0),
    (3, 0.35, 338.0, 200.0, 538.0, 600.0),
    (4, 0.95, 650.0, 200.0, 850.0, 600.0),
]


class CountingRawDetector:
    """Inject pre-NMS boxes and count inference calls."""

    def __init__(self, boxes: list[tuple[int, float, float, float, float, float]]) -> None:
        self.boxes = boxes
        self.calls = 0

    def predict_raw(self, frame_bgr, frame_index):
        del frame_bgr, frame_index
        self.calls += 1
        return [
            RawPrediction(raw_id, x1, y1, x2, y2, confidence)
            for raw_id, confidence, x1, y1, x2, y2 in self.boxes
        ]

    def detect(self, frame_bgr, frame_index):
        raise AssertionError("dual-NMS flow must not call detect()")


class RecordingEncoder:
    def __init__(self) -> None:
        self.boxes: list[tuple[float, float, float, float]] = []

    def encode(self, frame_bgr: np.ndarray, detection: Detection) -> np.ndarray:
        del frame_bgr
        self.boxes.append(
            (detection.bbox.x1, detection.bbox.y1, detection.bbox.x2, detection.bbox.y2)
        )
        vector = np.zeros(2, dtype=np.float32)
        vector[0] = 1.0
        return vector


def _config(tmp_path: Path) -> Path:
    payload = {
        "device": "cpu",
        "camera_id": "cam-dual",
        "detector": {
            "weights_path": "missing-detector.pt",
            "config_path": "missing-detector.yaml",
        },
        "reid": {
            "weights_path": "missing-reid.pth",
            "config_path": "missing-reid.yaml",
        },
        "tracking": {"min_tracklet_length": 2, "max_distance": 60.0, "max_frame_gap": 3},
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_dual_nms_pipeline_keeps_only_box_four(tmp_path: Path) -> None:
    frames = [np.zeros((1000, 1000, 3), dtype=np.uint8) for _ in range(3)]
    for frame in frames:
        frame[200:600, 650:850] = (20, 40, 80)
    video = tmp_path / "dual.mp4"
    write_video(video, frames)
    config = load_pipeline_config(_config(tmp_path), root=tmp_path)
    detector = CountingRawDetector(CASE)
    encoder = RecordingEncoder()
    output = tmp_path / "gallery"
    GalleryBuilder(config, detector=detector, encoder=encoder).run(video, output)

    assert detector.calls == 3
    rows = _read_csv(output / "metadata" / "detections.csv")
    kept = [row for row in rows if not row["rejection_reason"]]
    assert kept
    assert {row["raw_prediction_id"] for row in kept} == {"4"}
    assert all(row["x1"] == "650.0" and row["x2"] == "850.0" for row in kept)
    rejected = [row for row in rows if row["raw_prediction_id"] == "1"]
    assert rejected and all(row["rejection_reason"] == "overlap" for row in rejected)
    assert all(row["overlap_match"] == "raw_id" for row in rejected)
    images = list(output.glob("*/*.jpg"))
    assert len(images) == 3
    assert encoder.boxes
    assert all(box == (650.0, 200.0, 850.0, 600.0) for box in encoder.boxes)
    summary = json.loads((output / "metadata" / "summary.json").read_text(encoding="utf-8"))
    assert summary["primary_candidates"] == 6
    assert summary["rejected_overlap"] == 3
    assert summary["sent_to_tracking"] == 3
    assert summary["images"] == 3
    assert (
        summary["primary_candidates"]
        == summary["rejected_too_small"]
        + summary["rejected_border"]
        + summary["rejected_overlap"]
        + summary["sent_to_tracking"]
    )


def test_dual_nms_without_occluder_keeps_both_primaries(tmp_path: Path) -> None:
    frames = [np.zeros((1000, 1000, 3), dtype=np.uint8) for _ in range(2)]
    video = tmp_path / "pair.mp4"
    write_video(video, frames)
    config = load_pipeline_config(_config(tmp_path), root=tmp_path)
    detector = CountingRawDetector(CASE[:2] + CASE[3:])
    output = tmp_path / "pair_out"
    GalleryBuilder(config, detector=detector, encoder=RecordingEncoder()).run(video, output)
    rows = _read_csv(output / "metadata" / "detections.csv")
    kept_ids = {row["raw_prediction_id"] for row in rows if not row["rejection_reason"]}
    assert kept_ids == {"1", "4"}
    assert detector.calls == 2
