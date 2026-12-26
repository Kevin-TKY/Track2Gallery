"""Acceptance checks for the single detection path and streamed gallery export."""

from __future__ import annotations

import json
import weakref
from pathlib import Path

import numpy as np
import pytest

from tests.helpers import FixtureDetector, TableEncoder, painted_frames, write_video
from track2gallery.cli import main
from track2gallery.experiments import ExperimentError, resolve_experiment_config, run_experiment
from track2gallery.filtering.dual_nms import RawPrediction
from track2gallery.pipeline import GalleryBuilder, PipelineError
from track2gallery.settings import ConfigError, pipeline_config_from_payload
from track2gallery.video import VideoFrame

ROOT = Path(__file__).resolve().parents[2]


def settings() -> dict:
    return {
        "runtime": {"device": "cpu"},
        "detector": {"weights_path": "a.pt"},
        "reid": {"weights_path": "b.pth", "batch_size": 3},
    }


@pytest.mark.parametrize("name", ["local", "mps"])
def test_examples_and_experiments_use_half(name, monkeypatch):
    monkeypatch.setattr("track2gallery.device.mps_available", lambda: True)
    shared = ROOT / f"configs/models.{name}.example.json"
    experiments = list((ROOT / "configs/experiments").glob("exp0[123]_*.yaml"))
    assert len(experiments) == 3
    for experiment in [None, *experiments]:
        _, config, snapshot, _ = resolve_experiment_config(shared, experiment, root=ROOT)
        assert config.association_threshold == snapshot["association"]["threshold"] == 0.5
        assert "confidence_threshold" not in snapshot["detector"]
        assert "legacy_threshold" not in snapshot["reid"]


@pytest.mark.parametrize(
    "section, field, value",
    [
        ("detection", "mode", "legacy"),
        ("detector", "confidence_threshold", 0.6),
        ("detector", "nms_iou_threshold", 0.9),
        ("reid", "legacy_threshold", 0.7),
        ("tracking", "min_area", 1),
        ("tracking", "duplicate_threshold", 0.9),
        ("association", "threshold", float("nan")),
    ],
)
def test_invalid_settings_fail_before_inference(section, field, value, tmp_path):
    payload = settings()
    payload.setdefault(section, {})[field] = value
    with pytest.raises(ConfigError, match=field):
        pipeline_config_from_payload(payload, tmp_path)


def test_bare_video_command_is_rejected():
    with pytest.raises(SystemExit) as result:
        main(["--source", "video.mp4", "--output", "gallery"])
    assert result.value.code == 2


def test_replay_rejects_changed_reid_weights(tmp_path):
    shared = tmp_path / "settings.json"
    shared.write_text(json.dumps(settings()))
    video = tmp_path / "video.mp4"
    write_video(video, painted_frames())
    weights = tmp_path / "b.pth"
    weights.write_bytes(b"initial")
    kwargs = dict(
        source=video,
        root=tmp_path,
        output_root=tmp_path / "out",
        cache_mode="off",
        detector=FixtureDetector(),
        encoder=TableEncoder(),
    )
    run = run_experiment(shared_config=shared, **kwargs)
    weights.write_bytes(b"changed")
    with pytest.raises(ExperimentError, match="reid hash"):
        run_experiment(shared_config=run / "config.json", **kwargs)


def test_auto_rebuilds_empty_detector_cache(tmp_path):
    video = tmp_path / "video.mp4"
    write_video(video, painted_frames())
    config = pipeline_config_from_payload(settings(), tmp_path)
    builder = GalleryBuilder(
        config,
        FixtureDetector(),
        TableEncoder(),
        cache_mode="auto",
        cache_dir=tmp_path / "cache",
    )
    builder.run(video, tmp_path / "first")
    (manifest,) = (tmp_path / "cache/yolo").glob("*/manifest.json")
    broken = dict(json.loads(manifest.read_text()), chunks=[], frame_count=0)
    manifest.write_text(json.dumps(broken))
    builder.run(video, tmp_path / "second")
    assert builder.last_stats.yolo_frames_inferred == 10
    assert json.loads(manifest.read_text())["frame_count"] == 10


@pytest.mark.parametrize("truncated", [False, True])
def test_streaming_bounds_frames_and_cleans_temporary_files(tmp_path, monkeypatch, truncated):
    video = tmp_path / "source.mp4"
    video.touch()
    config = pipeline_config_from_payload(settings(), tmp_path)
    reads = 0
    live = weakref.WeakValueDictionary()
    batches = []

    def decode(path):
        nonlocal reads
        reads += 1
        count = 59 if truncated and reads == 2 else 60
        assert path == video
        for index in range(count):
            image = np.full((80, 80, 3), index, dtype=np.uint8)
            live[reads, index] = image
            # The decoder and previous loop iteration can each hold a frame.
            assert len(live) <= config.reid_batch_size + 2
            yield VideoFrame(index, image, index * 200, "pts")

    class Detector:
        def predict_raw(self, image, index):
            # Two visible frames, then a gap long enough for a new tracklet.
            return [RawPrediction(1, 10, 10, 50, 70, 0.95)] if index % 6 < 2 else []

    class Encoder:
        def encode_batch(self, items):
            batches.append(len(items))
            for image, detection in items:
                assert image[20, 20, 0] == detection.frame_index
            return [np.array([1.0, 0.0], dtype=np.float32) for _ in items]

    monkeypatch.setattr("track2gallery.pipeline.iter_frames", decode)
    builder = GalleryBuilder(config, Detector(), Encoder())
    output = tmp_path / "gallery"
    if truncated:
        with pytest.raises(PipelineError, match="frame count"):
            builder.run(video, output)
        assert not list(output.iterdir())
    else:
        builder.run(video, output)
        assert builder.last_stats.yolo_frames_inferred == 60
        assert len(list((output / "0001").glob("*.jpg"))) == 20
        assert sum(batches) == 20 and max(batches) == 3
    assert reads == 2
    assert not list(output.glob(".crops-*"))
