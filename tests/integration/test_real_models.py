"""Optional real-model checks. These stay out of default CI."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from track2gallery.models.safe_load import ModelLoadError, load_tensor_checkpoint, verify_file
from track2gallery.structures import BoundingBox, Detection

ROOT = Path(__file__).resolve().parents[2]
ENABLED = os.environ.get("TRACK2GALLERY_REAL_MODELS") == "1"


pytestmark = pytest.mark.skipif(not ENABLED, reason="set TRACK2GALLERY_REAL_MODELS=1")


def test_reid_checkpoint_loads_and_encodes() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("timm")
    from track2gallery.models.reid import SwinReIDEncoder

    weights = ROOT / "weights" / "reid" / "net_last.pth"
    config = ROOT / "weights" / "reid" / "opts.yaml"
    if not weights.is_file():
        pytest.skip("local Re-ID weights are not present")
    encoder = SwinReIDEncoder(
        weights,
        config,
        expected_bytes=350757299,
        expected_sha256="9b84cf50d7b7e2ace6e49a6ce3970c0b76f0a519a88e574636e08c84c651f03b",
        device="cpu",
    )
    frame = np.zeros((260, 200, 3), dtype=np.uint8)
    frame[20:260, 40:140] = (30, 80, 160)
    detection = Detection(1, 0, BoundingBox(40, 20, 140, 260), 0.9)
    vector = encoder.encode(frame, detection)
    assert vector.shape == (512,)
    assert np.isfinite(vector).all()
    assert abs(float(np.linalg.norm(vector)) - 1.0) < 1e-4
    again = encoder.encode(frame, detection)
    assert float(np.dot(vector, again)) > 0.999


def test_original_yolov5_checkpoint_is_not_loaded_unsafely() -> None:
    pytest.importorskip("torch")
    weights = ROOT / "weights" / "detector" / "yolov5x.pt"
    if not weights.is_file():
        pytest.skip("local detector weights are not present")
    verify_file(
        weights,
        174114333,
        "9f27a794fa0308e2606f90565164571d6f0a0ba18a3ce2e5e5d323b71c157859",
    )
    with pytest.raises(ModelLoadError, match="weights_only"):
        load_tensor_checkpoint(weights)


def test_converted_yolov5_safetensors_loads_and_runs() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from track2gallery.models.yolov5 import YOLOv5Detector

    weights = ROOT / "weights" / "detector" / "yolov5x.safetensors"
    config = ROOT / "weights" / "detector" / "yolov5x.yaml"
    if not weights.is_file():
        pytest.skip("converted detector weights are not present")
    detector = YOLOv5Detector(
        weights,
        config,
        expected_bytes=347425236,
        expected_sha256="42d93bb6628b5aa40d06d336197e98478caaffe73cb59c0d579d854dda7c8337",
        device="cpu",
    )
    frame = np.zeros((300, 800, 3), dtype=np.uint8)
    frame[20:260, 100:200] = (40, 80, 160)
    from track2gallery.detection_config import DetectionConfig
    from track2gallery.filtering.dual_nms import filter_frame

    detections = filter_frame(detector.predict_raw(frame, 0), 800, 300, DetectionConfig()).kept
    assert isinstance(detections, list)
    for box in detections:
        assert 0.75 < box.confidence <= 1.0
        assert box.x2 > box.x1 and box.y2 > box.y1
