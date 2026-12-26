"""Opt-in MPS checks. These stay out of default CI."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from track2gallery.device import mps_available
from track2gallery.structures import BoundingBox, Detection

ROOT = Path(__file__).resolve().parents[2]
ENABLED = os.environ.get("TRACK2GALLERY_REAL_MODELS") == "1"

pytestmark = pytest.mark.skipif(
    not ENABLED or not mps_available(),
    reason="set TRACK2GALLERY_REAL_MODELS=1 on a machine with MPS",
)


def test_yolo_and_reid_run_on_mps() -> None:
    pytest.importorskip("torch")
    from track2gallery.models.reid import SwinReIDEncoder
    from track2gallery.models.yolov5 import YOLOv5Detector

    detector_weights = ROOT / "weights" / "detector" / "yolov5x.safetensors"
    detector_config = ROOT / "weights" / "detector" / "yolov5x.yaml"
    reid_weights = ROOT / "weights" / "reid" / "net_last.pth"
    reid_config = ROOT / "weights" / "reid" / "opts.yaml"
    if not detector_weights.is_file() or not reid_weights.is_file():
        pytest.skip("local model weights are not present")

    detector = YOLOv5Detector(
        detector_weights,
        detector_config,
        expected_bytes=347425236,
        expected_sha256="42d93bb6628b5aa40d06d336197e98478caaffe73cb59c0d579d854dda7c8337",
        device="mps",
    )
    frame = np.zeros((300, 800, 3), dtype=np.uint8)
    frame[20:260, 100:200] = (40, 80, 160)
    decoded = detector.infer_decoded(frame, 0)
    assert detector.forward_device == "mps"
    assert decoded.predictions.dtype == np.float32
    assert np.isfinite(decoded.predictions).all()

    encoder = SwinReIDEncoder(
        reid_weights,
        reid_config,
        expected_bytes=350757299,
        expected_sha256="9b84cf50d7b7e2ace6e49a6ce3970c0b76f0a519a88e574636e08c84c651f03b",
        device="mps",
        batch_size=2,
    )
    detection = Detection(1, 0, BoundingBox(100, 20, 200, 260), 0.9)
    vectors = encoder.encode_batch([(frame, detection), (frame, detection)])
    assert encoder.forward_device == "mps"
    assert len(vectors) == 2
    assert vectors[0].shape == (512,)
    assert float(np.dot(vectors[0], vectors[1])) > 0.999
