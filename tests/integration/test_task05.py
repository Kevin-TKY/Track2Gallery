"""Task 05 cache, snapshot and experiment acceptance tests."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.helpers import write_video
from track2gallery.cache_store import YoloCacheReader
from track2gallery.decoded import DecodedFrame, encode_test_boxes, raw_predictions_from_decoded
from track2gallery.experiments import (
    ExperimentError,
    run_benchmark,
    run_experiment,
)
from track2gallery.pipeline import _encode_endpoints
from track2gallery.settings import load_pipeline_config
from track2gallery.structures import Detection, TrackingResult, Tracklet

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ROOT / "configs" / "experiments"


class CountingDetector:
    """Decoded-frame test double that counts actual inference."""

    architecture = "test-detector"

    def __init__(self, boxes_by_frame: dict[int, list[tuple]] | None = None) -> None:
        self.boxes_by_frame = boxes_by_frame or {}
        self.frames_inferred = 0
        self.inference_calls = 0

    def infer_decoded(self, frame_bgr: np.ndarray, frame_index: int) -> DecodedFrame:
        self.frames_inferred += 1
        self.inference_calls += 1
        height, width = frame_bgr.shape[:2]
        boxes = self.boxes_by_frame.get(frame_index, self.boxes_by_frame.get(-1, []))
        return DecodedFrame(
            frame_index,
            None,
            "unknown",
            width,
            height,
            1.0,
            (0.0, 0.0),
            encode_test_boxes(boxes),
        )

    def predict_raw(self, frame_bgr: np.ndarray, frame_index: int):
        return raw_predictions_from_decoded(self.infer_decoded(frame_bgr, frame_index), (0,))


class CountingEncoder:
    """Deterministic encoder keyed by crop geometry."""

    architecture = "test-encoder"
    feature_dim = 2

    def __init__(self) -> None:
        self.encode_calls = 0

    def preprocess_tensor(self, frame_bgr: np.ndarray, detection: Detection) -> np.ndarray:
        del frame_bgr
        return np.array(
            [detection.bbox.x1, detection.bbox.y1, detection.bbox.x2, detection.bbox.y2],
            dtype=np.float32,
        )

    def encode(self, frame_bgr: np.ndarray, detection: Detection) -> np.ndarray:
        del frame_bgr
        self.encode_calls += 1
        vector = np.zeros(2, dtype=np.float32)
        vector[int(detection.bbox.x1) % 2] = 1.0
        return vector


def _shared_config(tmp_path: Path) -> Path:
    payload = {
        "device": "cpu",
        "camera_id": "cam-task05",
        "seed": 0,
        "precision": "float32",
        "detector": {
            "weights_path": "missing-detector.pt",
            "config_path": "missing-detector.yaml",
            "imgsz": 640,
            "classes": [0],
        },
        "reid": {
            "weights_path": "missing-reid.pth",
            "config_path": "missing-reid.yaml",
        },
        "tracking": {"min_tracklet_length": 2, "max_distance": 80.0, "max_frame_gap": 3},
    }
    path = tmp_path / "shared.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _video(tmp_path: Path, frames: int = 10, size: tuple[int, int] = (1000, 1000)) -> Path:
    width, height = size
    images = [np.zeros((height, width, 3), dtype=np.uint8) for _ in range(frames)]
    path = tmp_path / "clip.mp4"
    write_video(path, images)
    return path


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _kept_raw_ids(run_dir: Path) -> set[str]:
    rows = _read_csv(run_dir / "gallery" / "metadata" / "detections.csv")
    return {row["raw_prediction_id"] for row in rows if not row["rejection_reason"]}


def test_three_experiments_infer_yolo_once(tmp_path: Path) -> None:
    video = _video(tmp_path, 10)
    shared = _shared_config(tmp_path)
    cache_dir = tmp_path / "cache"
    detector = CountingDetector()
    encoder = CountingEncoder()
    inferred = []
    for name in ("exp01_baseline.yaml", "exp02_no_merge.yaml", "exp03_overlap_035.yaml"):
        before = detector.frames_inferred
        run_experiment(
            source=video,
            shared_config=shared,
            experiment=EXPERIMENTS / name,
            output_root=tmp_path / "outputs",
            cache_dir=cache_dir,
            cache_mode="auto",
            detector=detector,
            encoder=encoder,
            root=tmp_path,
        )
        inferred.append(detector.frames_inferred - before)
    assert inferred == [10, 0, 0]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + str(ROOT)
    script = f"""
from pathlib import Path
from tests.integration.test_task05 import CountingDetector, CountingEncoder
from track2gallery.experiments import run_experiment
detector = CountingDetector()
run_experiment(
    source=Path({str(video)!r}),
    shared_config=Path({str(shared)!r}),
    experiment=Path({str(EXPERIMENTS / "exp01_baseline.yaml")!r}),
    output_root=Path({str(tmp_path / "outputs")!r}),
    cache_dir=Path({str(cache_dir)!r}),
    cache_mode="auto",
    detector=detector,
    encoder=CountingEncoder(),
    root=Path({str(tmp_path)!r}),
)
print(detector.frames_inferred)
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "0"


def test_overlap_and_merge_thresholds_are_recomputed(tmp_path: Path) -> None:
    boxes = [
        (1, 0.95, 200.0, 200.0, 400.0, 600.0),
        (2, 0.35, 340.0, 200.0, 540.0, 600.0),
    ]
    video = _video(tmp_path, 3)
    shared = _shared_config(tmp_path)
    cache_dir = tmp_path / "cache"
    detector = CountingDetector({-1: boxes})
    encoder = CountingEncoder()
    baseline = run_experiment(
        source=video,
        shared_config=shared,
        experiment=EXPERIMENTS / "exp01_baseline.yaml",
        output_root=tmp_path / "out_base",
        cache_dir=cache_dir,
        detector=detector,
        encoder=encoder,
        root=tmp_path,
    )
    assert "1" not in _kept_raw_ids(baseline)
    exp03 = run_experiment(
        source=video,
        shared_config=shared,
        experiment=EXPERIMENTS / "exp03_overlap_035.yaml",
        output_root=tmp_path / "out_exp03",
        cache_dir=cache_dir,
        detector=detector,
        encoder=encoder,
        root=tmp_path,
    )
    assert "1" in _kept_raw_ids(exp03)
    high = tmp_path / "aux_high.yaml"
    high.write_text(
        "name: aux_high\noverrides:\n  detection:\n    auxiliary:\n"
        "      confidence_threshold: 0.40\n",
        encoding="utf-8",
    )
    before = detector.frames_inferred
    high_run = run_experiment(
        source=video,
        shared_config=shared,
        experiment=high,
        output_root=tmp_path / "out_high",
        cache_dir=cache_dir,
        detector=detector,
        encoder=encoder,
        root=tmp_path,
    )
    assert detector.frames_inferred == before
    assert "1" in _kept_raw_ids(high_run)
    restored = run_experiment(
        source=video,
        shared_config=shared,
        experiment=EXPERIMENTS / "exp01_baseline.yaml",
        output_root=tmp_path / "out_restored",
        cache_dir=cache_dir,
        detector=detector,
        encoder=encoder,
        root=tmp_path,
    )
    assert detector.frames_inferred == before
    assert "1" not in _kept_raw_ids(restored)

    merge_boxes = [
        (1, 0.90, 200.0, 200.0, 400.0, 600.0),
        (2, 0.60, 220.0, 200.0, 420.0, 600.0),
    ]
    merge_detector = CountingDetector({-1: merge_boxes})
    merged = run_experiment(
        source=video,
        shared_config=shared,
        experiment=EXPERIMENTS / "exp01_baseline.yaml",
        output_root=tmp_path / "out_merge_on",
        cache_dir=tmp_path / "cache_merge",
        detector=merge_detector,
        encoder=encoder,
        root=tmp_path,
    )
    unmerged = run_experiment(
        source=video,
        shared_config=shared,
        experiment=EXPERIMENTS / "exp02_no_merge.yaml",
        output_root=tmp_path / "out_merge_off",
        cache_dir=tmp_path / "cache_merge",
        detector=merge_detector,
        encoder=encoder,
        root=tmp_path,
    )
    assert "1" in _kept_raw_ids(merged)
    assert "1" not in _kept_raw_ids(unmerged)


def test_reid_incremental_cache(tmp_path: Path) -> None:
    encoder = CountingEncoder()
    cache_dir = tmp_path / "cache"
    config = load_pipeline_config(_shared_config(tmp_path), root=tmp_path)
    frame = np.zeros((40, 40, 3), dtype=np.uint8)

    def requests(result):
        return [
            (frame, endpoint)
            for tracklet in result.tracklets
            for endpoint in (tracklet.detections[0], tracklet.detections[-1])
        ]

    def detection(detection_id: int, frame_index: int, x1: float) -> Detection:
        from track2gallery.structures import BoundingBox

        return Detection(detection_id, frame_index, BoundingBox(x1, 1.0, x1 + 5.0, 10.0), 0.9)

    a = detection(1, 0, 1.0)
    b = detection(2, 1, 8.0)
    c = detection(3, 2, 16.0)
    tracking = TrackingResult(
        tracklets=[Tracklet(1, [a, b]), Tracklet(2, [detection(4, 2, 1.0)])],
        rejected={},
    )
    from track2gallery.pipeline import InferenceStats

    stats = InferenceStats()
    _encode_endpoints(requests(tracking), encoder, config, "auto", cache_dir, stats)
    assert stats.reid_computed == 2
    assert encoder.encode_calls == 2

    tracking2 = TrackingResult(tracklets=[Tracklet(1, [b, c])], rejected={})
    stats2 = InferenceStats()
    encoder2 = CountingEncoder()
    _encode_endpoints(requests(tracking2), encoder2, config, "auto", cache_dir, stats2)
    assert stats2.reid_computed == 1
    assert encoder2.encode_calls == 1

    stats3 = InferenceStats()
    encoder3 = CountingEncoder()
    _encode_endpoints(requests(tracking2), encoder3, config, "auto", cache_dir, stats3)
    assert stats3.reid_computed == 0
    assert encoder3.encode_calls == 0

    payload = json.loads(_shared_config(tmp_path).read_text(encoding="utf-8"))
    other = tmp_path / "other_reid.bin"
    other.write_bytes(b"changed-reid-weights")
    payload["reid"]["weights_path"] = other.name
    changed = tmp_path / "changed.json"
    changed.write_text(json.dumps(payload), encoding="utf-8")
    changed_config = load_pipeline_config(changed, root=tmp_path)
    stats4 = InferenceStats()
    encoder4 = CountingEncoder()
    _encode_endpoints(requests(tracking2), encoder4, changed_config, "auto", cache_dir, stats4)
    assert stats4.reid_computed == 2


def test_cache_modes_match_gallery(tmp_path: Path) -> None:
    boxes = [(4, 0.95, 650.0, 200.0, 850.0, 600.0)]
    video = _video(tmp_path, 3)
    shared = _shared_config(tmp_path)
    detector = CountingDetector({-1: boxes})
    encoder = CountingEncoder()
    runs = {}
    for mode in ("off", "auto", "readonly"):
        if mode == "readonly":
            run_experiment(
                source=video,
                shared_config=shared,
                experiment=EXPERIMENTS / "exp01_baseline.yaml",
                output_root=tmp_path / "warmup",
                cache_dir=tmp_path / "cache",
                cache_mode="auto",
                detector=detector,
                encoder=encoder,
                root=tmp_path,
            )
        runs[mode] = run_experiment(
            source=video,
            shared_config=shared,
            experiment=EXPERIMENTS / "exp01_baseline.yaml",
            output_root=tmp_path / f"out_{mode}",
            cache_dir=tmp_path / "cache",
            cache_mode=mode,
            detector=detector,
            encoder=encoder,
            root=tmp_path,
        )
    tables = {
        mode: _read_csv(path / "gallery" / "metadata" / "detections.csv")
        for mode, path in runs.items()
    }
    keys = [
        "frame_index",
        "raw_prediction_id",
        "rejection_reason",
        "tracklet_id",
        "identity_id",
        "image_path",
    ]
    for mode in ("auto", "readonly"):
        assert [{key: row[key] for key in keys} for row in tables[mode]] == [
            {key: row[key] for key in keys} for row in tables["off"]
        ]
        for left, right in zip(tables["off"], tables[mode], strict=True):
            assert abs(float(left["x1"]) - float(right["x1"])) <= 1e-5
    off_images = sorted((runs["off"] / "gallery").glob("*/*.jpg"))
    auto_images = sorted((runs["auto"] / "gallery").glob("*/*.jpg"))
    assert [path.name for path in off_images] == [path.name for path in auto_images]
    from PIL import Image

    for left, right in zip(off_images, auto_images, strict=True):
        assert np.array_equal(np.asarray(Image.open(left)), np.asarray(Image.open(right)))


def test_cache_invalidation_and_failures(tmp_path: Path) -> None:
    video = _video(tmp_path, 2)
    shared = _shared_config(tmp_path)
    cache_dir = tmp_path / "cache"
    detector = CountingDetector()
    encoder = CountingEncoder()
    run_experiment(
        source=video,
        shared_config=shared,
        experiment=EXPERIMENTS / "exp01_baseline.yaml",
        output_root=tmp_path / "first",
        cache_dir=cache_dir,
        detector=detector,
        encoder=encoder,
        root=tmp_path,
    )
    assert detector.frames_inferred == 2
    other = tmp_path / "other.mp4"
    write_video(other, [np.ones((1000, 1000, 3), dtype=np.uint8) for _ in range(2)])
    run_experiment(
        source=other,
        shared_config=shared,
        experiment=EXPERIMENTS / "exp01_baseline.yaml",
        output_root=tmp_path / "other_video",
        cache_dir=cache_dir,
        detector=detector,
        encoder=encoder,
        root=tmp_path,
    )
    assert detector.frames_inferred == 4

    payload = json.loads(shared.read_text(encoding="utf-8"))
    payload["detector"]["imgsz"] = 320
    resized = tmp_path / "resized.json"
    resized.write_text(json.dumps(payload), encoding="utf-8")
    run_experiment(
        source=video,
        shared_config=resized,
        experiment=EXPERIMENTS / "exp01_baseline.yaml",
        output_root=tmp_path / "resized_out",
        cache_dir=cache_dir,
        detector=detector,
        encoder=encoder,
        root=tmp_path,
    )
    assert detector.frames_inferred == 6

    first_metrics = json.loads(
        next((tmp_path / "first").glob("*/metrics.json")).read_text(encoding="utf-8")
    )
    chunk = next((cache_dir / "yolo" / first_metrics["detector_cache_id"]).glob("chunk_*.npz"))
    chunk.write_bytes(chunk.read_bytes()[:20])
    with pytest.raises(ExperimentError, match="yolo cache"):
        run_experiment(
            source=video,
            shared_config=shared,
            experiment=EXPERIMENTS / "exp01_baseline.yaml",
            output_root=tmp_path / "readonly_bad",
            cache_dir=cache_dir,
            cache_mode="readonly",
            detector=detector,
            encoder=encoder,
            root=tmp_path,
        )
    before = detector.frames_inferred
    run_experiment(
        source=video,
        shared_config=shared,
        experiment=EXPERIMENTS / "exp01_baseline.yaml",
        output_root=tmp_path / "auto_repair",
        cache_dir=cache_dir,
        cache_mode="auto",
        detector=detector,
        encoder=encoder,
        root=tmp_path,
    )
    assert detector.frames_inferred > before

    empty_cache = tmp_path / "empty_cache"
    with pytest.raises(ExperimentError, match="yolo cache"):
        run_experiment(
            source=video,
            shared_config=shared,
            experiment=EXPERIMENTS / "exp01_baseline.yaml",
            output_root=tmp_path / "readonly_missing",
            cache_dir=empty_cache,
            cache_mode="readonly",
            detector=CountingDetector(),
            encoder=encoder,
            root=tmp_path,
        )

    off_cache = tmp_path / "off_cache"
    run_experiment(
        source=video,
        shared_config=shared,
        experiment=EXPERIMENTS / "exp01_baseline.yaml",
        output_root=tmp_path / "off_out",
        cache_dir=off_cache,
        cache_mode="off",
        detector=CountingDetector(),
        encoder=encoder,
        root=tmp_path,
    )
    assert not off_cache.exists()

    boxed = CountingDetector({-1: [(4, 0.95, 650.0, 200.0, 850.0, 600.0)]})
    boxed_cache = tmp_path / "boxed_cache"
    run_experiment(
        source=video,
        shared_config=shared,
        experiment=EXPERIMENTS / "exp01_baseline.yaml",
        output_root=tmp_path / "boxed",
        cache_dir=boxed_cache,
        detector=boxed,
        encoder=encoder,
        root=tmp_path,
    )
    reid_file = next((boxed_cache / "reid").glob("*.npz"))
    reid_file.write_bytes(b"broken")
    with pytest.raises(ExperimentError, match="reid cache"):
        run_experiment(
            source=video,
            shared_config=shared,
            experiment=EXPERIMENTS / "exp01_baseline.yaml",
            output_root=tmp_path / "bad_reid",
            cache_dir=boxed_cache,
            cache_mode="readonly",
            detector=boxed,
            encoder=encoder,
            root=tmp_path,
        )


def test_snapshot_isolation_and_benchmark_failure(tmp_path: Path) -> None:
    video = _video(tmp_path, 3)
    shared = _shared_config(tmp_path)
    detector = CountingDetector(
        {
            -1: [
                (1, 0.90, 200.0, 200.0, 400.0, 600.0),
                (2, 0.60, 220.0, 200.0, 420.0, 600.0),
            ]
        }
    )
    encoder = CountingEncoder()
    experiments = tmp_path / "experiments"
    experiments.mkdir()
    for name in ("exp01_baseline.yaml", "exp02_no_merge.yaml", "exp03_overlap_035.yaml"):
        (experiments / name).write_text((EXPERIMENTS / name).read_text(encoding="utf-8"))
    first = run_experiment(
        source=video,
        shared_config=shared,
        experiment=experiments / "exp02_no_merge.yaml",
        output_root=tmp_path / "iso",
        cache_dir=tmp_path / "cache",
        detector=detector,
        encoder=encoder,
        root=tmp_path,
    )
    snapshot = json.loads((first / "config.json").read_text(encoding="utf-8"))
    assert snapshot["detection"]["auxiliary"]["duplicate_merging"]["enabled"] is False
    (experiments / "exp02_no_merge.yaml").unlink()
    replay = run_experiment(
        source=video,
        shared_config=first / "config.json",
        output_root=tmp_path / "replay",
        cache_dir=tmp_path / "cache",
        cache_mode="readonly",
        detector=detector,
        encoder=encoder,
        root=tmp_path,
    )
    assert replay.name != first.name
    first_hash = json.loads((first / "metadata.json").read_text())["config_hash"]
    replay_hash = json.loads((replay / "metadata.json").read_text())["config_hash"]
    assert first_hash == replay_hash
    third = run_experiment(
        source=video,
        shared_config=shared,
        experiment=experiments / "exp03_overlap_035.yaml",
        output_root=tmp_path / "iso",
        cache_dir=tmp_path / "cache",
        detector=detector,
        encoder=encoder,
        root=tmp_path,
    )
    third_snapshot = json.loads((third / "config.json").read_text(encoding="utf-8"))
    assert third_snapshot["detection"]["auxiliary"]["duplicate_merging"]["enabled"] is True
    changed = tmp_path / "changed.yaml"
    changed.write_text(
        "name: changed\noverrides:\n  detection:\n    auxiliary:\n"
        "      overlap_filtering:\n        threshold: 0.35\n",
        encoding="utf-8",
    )
    changed_run = run_experiment(
        source=video,
        shared_config=shared,
        experiment=changed,
        output_root=tmp_path / "changed_out",
        cache_dir=tmp_path / "cache",
        detector=detector,
        encoder=encoder,
        root=tmp_path,
    )
    baseline = run_experiment(
        source=video,
        shared_config=shared,
        experiment=experiments / "exp01_baseline.yaml",
        output_root=tmp_path / "iso",
        cache_dir=tmp_path / "cache",
        detector=detector,
        encoder=encoder,
        root=tmp_path,
    )
    base_meta = json.loads((baseline / "metadata.json").read_text())
    changed_meta = json.loads((changed_run / "metadata.json").read_text())
    assert base_meta["config_hash"] != changed_meta["config_hash"]
    assert base_meta["detector_cache_id"] == changed_meta["detector_cache_id"]

    bad = experiments / "zz_bad.yaml"
    bad.write_text("name: zz_bad\noverrides:\n  detection:\n    unknown: 1\n", encoding="utf-8")
    summary, code = run_benchmark(
        source=video,
        shared_config=shared,
        experiments_dir=experiments,
        output_root=tmp_path / "bench",
        cache_dir=tmp_path / "cache",
        detector=detector,
        encoder=encoder,
        root=tmp_path,
    )
    assert code == 1
    rows = list(csv.DictReader(summary.open(encoding="utf-8")))
    assert any(row["status"] == "failed" for row in rows)
    assert any(row["status"] == "succeeded" for row in rows)


def test_empty_frames_and_cache_roundtrip(tmp_path: Path) -> None:
    video = _video(tmp_path, 2)
    shared = _shared_config(tmp_path)
    detector = CountingDetector()
    run_dir = run_experiment(
        source=video,
        shared_config=shared,
        experiment=EXPERIMENTS / "exp01_baseline.yaml",
        output_root=tmp_path / "empty",
        cache_dir=tmp_path / "cache",
        detector=detector,
        encoder=CountingEncoder(),
        root=tmp_path,
    )
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["frames_processed"] == 2
    assert metrics["yolo_frames_inferred"] == 2
    cache_id = metrics["detector_cache_id"]
    reader = YoloCacheReader(tmp_path / "cache", cache_id)
    frames = list(reader.iter_frames())
    assert [frame.frame_index for frame in frames] == [0, 1]
    assert frames[0].predictions.shape[0] == 0
