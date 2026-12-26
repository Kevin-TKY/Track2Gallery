"""Synthetic end-to-end gallery tests for Task 03."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tests.helpers import (
    FixtureDetector,
    TableEncoder,
    color_for,
    painted_frames,
    write_video,
)
from track2gallery.cli import main
from track2gallery.pipeline import GalleryBuilder, PipelineError
from track2gallery.settings import load_pipeline_config
from track2gallery.structures import BoundingBox


def _config(tmp_path: Path) -> Path:
    payload = {
        "device": "cpu",
        "camera_id": "cam-test",
        "detector": {
            "weights_path": "missing-detector.pt",
            "config_path": "missing-detector.yaml",
        },
        "reid": {
            "weights_path": "missing-reid.pth",
            "config_path": "missing-reid.yaml",
        },
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_cli_synthetic_gallery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video = tmp_path / "sample.mp4"
    write_video(video, painted_frames())
    output = tmp_path / "gallery"
    config_path = _config(tmp_path)
    monkeypatch.setattr(
        "track2gallery.pipeline._load_detector", lambda _config: FixtureDetector()
    )
    monkeypatch.setattr("track2gallery.pipeline._load_encoder", lambda _config: TableEncoder())
    monkeypatch.chdir(tmp_path)
    assert (
        main(
            [
                "run",
                "--source",
                str(video),
                "--output-root",
                str(output),
                "--config",
                str(config_path),
                "--cache-mode",
                "off",
            ]
        )
        == 0
    )

    (run,) = output.iterdir()
    output = run / "gallery"
    rows = _read_csv(output / "metadata" / "detections.csv")
    # Primary NMS suppresses raw prediction 4 before the CSV is built.
    assert len(rows) == 12
    assert "4" not in {row["raw_prediction_id"] for row in rows}
    rejected = [row for row in rows if row["rejection_reason"]]
    assert {row["raw_prediction_id"]: row["rejection_reason"] for row in rejected} == {
        "6": "overlap",
        "7": "overlap",
        "10": "too_short",
        "12": "border",
    }
    kept = [row for row in rows if not row["rejection_reason"]]
    assert len(kept) == 8
    images = sorted(output.glob("*/*.jpg"))
    assert len(images) == 8
    identity_frames = {
        "0001": [0, 1, 4, 8, 9],
        "0002": [0, 1, 4],
    }
    for identity, frames in identity_frames.items():
        found = sorted(
            int(row["frame_index"]) for row in kept if row["identity_id"] == identity
        )
        assert found == frames
    frame9 = next(row for row in kept if row["frame_index"] == "9")
    assert abs(float(frame9["timestamp_ms"]) - 1800.0) <= 40.0
    sample = next(row for row in kept if row["detection_id"] == "1")
    image = np.asarray(Image.open(output / sample["image_path"]))
    assert image.shape[0] == 240
    assert image.shape[1] == 100
    expected = np.array(color_for(1)[::-1], dtype=np.int16)
    observed = image.mean(axis=(0, 1))
    assert np.max(np.abs(observed - expected)) < 20
    summary = json.loads((output / "metadata" / "summary.json").read_text(encoding="utf-8"))
    assert summary["identities"] == 2
    assert summary["images"] == 8
    assert summary["association_threshold"] == 0.5
    tracklets = json.loads((output / "metadata" / "tracklets.json").read_text(encoding="utf-8"))
    assert len(tracklets["tracklets"]) == 3
    identities = json.loads(
        (output / "metadata" / "identities.json").read_text(encoding="utf-8")
    )
    assert [item["identity_id"] for item in identities["identities"]] == ["0001", "0002"]
    for row in kept:
        assert (output / row["image_path"]).is_file()


def test_empty_video_writes_empty_metadata(tmp_path: Path) -> None:
    video = tmp_path / "empty_people.mp4"
    frames = [np.zeros((300, 800, 3), dtype=np.uint8) for _ in range(4)]
    write_video(video, frames)
    config = load_pipeline_config(_config(tmp_path), root=tmp_path)

    class _NoDetector:
        def predict_raw(self, frame_bgr, frame_index):
            del frame_bgr, frame_index
            return []

    class _NoEncoder:
        def encode(self, frame_bgr, detection):
            raise AssertionError("encoder should not run")

    output = tmp_path / "empty_out"
    GalleryBuilder(config, detector=_NoDetector(), encoder=_NoEncoder()).run(video, output)
    rows = _read_csv(output / "metadata" / "detections.csv")
    assert rows == []
    summary = json.loads((output / "metadata" / "summary.json").read_text(encoding="utf-8"))
    assert summary["images"] == 0
    assert summary["identities"] == 0


def test_damaged_input_and_nonempty_output(tmp_path: Path) -> None:
    config = load_pipeline_config(_config(tmp_path), root=tmp_path)
    builder = GalleryBuilder(config, detector=FixtureDetector(), encoder=TableEncoder())
    damaged = tmp_path / "broken.mp4"
    damaged.write_text("not a video", encoding="utf-8")
    with pytest.raises(PipelineError, match="decoded|cannot"):
        builder.run(damaged, tmp_path / "bad_out")
    video = tmp_path / "ok.mp4"
    write_video(video, painted_frames())
    occupied = tmp_path / "occupied"
    occupied.mkdir()
    (occupied / "keep.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(PipelineError, match="not empty"):
        builder.run(video, occupied)
    assert (occupied / "keep.txt").read_text(encoding="utf-8") == "keep"


def test_duplicate_write_is_rejected(tmp_path: Path) -> None:
    video = tmp_path / "sample.mp4"
    write_video(video, painted_frames())
    config = load_pipeline_config(_config(tmp_path), root=tmp_path)
    builder = GalleryBuilder(config, detector=FixtureDetector(), encoder=TableEncoder())
    output = tmp_path / "once"
    builder.run(video, output)
    with pytest.raises(PipelineError, match="not empty"):
        builder.run(video, output)


def test_exports_501_crops(tmp_path: Path) -> None:
    frames = []
    detections_by_frame: dict[int, list[RawPrediction]] = {}
    from track2gallery.filtering.dual_nms import RawPrediction

    for frame_index in range(2):
        image = np.zeros((80, 80, 3), dtype=np.uint8)
        boxes = []
        # Use a grid of disjoint small boxes with relaxed height and border rules.
        count = 251 if frame_index == 0 else 250
        for i in range(count):
            x1 = float((i % 20) * 3 + 6)
            y1 = float((i // 20) * 3 + 6)
            box = BoundingBox(x1, y1, x1 + 2, y1 + 2)
            image[int(box.y1) : int(box.y2), int(box.x1) : int(box.x2)] = (10, 20, 30)
            boxes.append(RawPrediction(i, box.x1, box.y1, box.x2, box.y2, 0.9))
        frames.append(image)
        detections_by_frame[frame_index] = boxes
    video = tmp_path / "many.mp4"
    write_video(video, frames, fps=5.0)
    payload = json.loads(_config(tmp_path).read_text(encoding="utf-8"))
    payload["detection"] = {"primary": {"min_height_ratio": 0.01, "border_margin_ratio": 0.0}}
    payload["tracking"] = {
        "max_distance": 5.0,
        "max_frame_gap": 3,
        "min_tracklet_length": 1,
    }
    config_path = tmp_path / "many.json"
    config_path.write_text(json.dumps(payload), encoding="utf-8")
    config = load_pipeline_config(config_path, root=tmp_path)

    class _Many:
        def predict_raw(self, frame_bgr, frame_index):
            del frame_bgr
            return detections_by_frame[frame_index]

    class _Const:
        def encode(self, frame_bgr, detection):
            del frame_bgr, detection
            return np.array([1.0, 0.0], dtype=np.float32)

    output = tmp_path / "many_out"
    GalleryBuilder(config, detector=_Many(), encoder=_Const()).run(video, output)
    images = list(output.glob("*/*.jpg"))
    assert len(images) == 501
    rows = _read_csv(output / "metadata" / "detections.csv")
    assert len(rows) == 501
    assert all(row["image_path"] for row in rows)


def test_cli_reports_missing_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    config_path = _config(tmp_path)
    monkeypatch.setattr(
        "track2gallery.pipeline._load_detector", lambda _config: FixtureDetector()
    )
    monkeypatch.setattr("track2gallery.pipeline._load_encoder", lambda _config: TableEncoder())
    code = main(
        [
            "run",
            "--source",
            str(tmp_path / "missing.mp4"),
            "--output-root",
            str(tmp_path / "out"),
            "--config",
            str(config_path),
        ]
    )
    assert code == 1


def test_nonuniform_timestamps(tmp_path: Path) -> None:
    frames = painted_frames(count=3)
    video = tmp_path / "vfr.mp4"
    listing = tmp_path / "concat.txt"
    image_paths = []
    for index, frame in enumerate(frames):
        image_path = tmp_path / f"f{index}.png"
        # OpenCV writes BGR; PNG via OpenCV keeps the painted colors.
        import cv2

        cv2.imwrite(str(image_path), frame)
        image_paths.append(image_path)
    listing.write_text(
        "\n".join(
            [
                f"file '{image_paths[0].name}'",
                "duration 0.20",
                f"file '{image_paths[1].name}'",
                "duration 0.50",
                f"file '{image_paths[2].name}'",
                "duration 0.20",
                f"file '{image_paths[2].name}'",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    import shutil
    import subprocess

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is required to write a variable-rate synthetic video")
    command = [
        "ffmpeg",
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(listing),
        "-pix_fmt",
        "yuv420p",
        str(video),
    ]
    result = subprocess.run(command, capture_output=True, cwd=tmp_path)
    if result.returncode != 0:
        command = [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(listing),
            "-fps_mode",
            "vfr",
            "-pix_fmt",
            "yuv420p",
            str(video),
        ]
        subprocess.run(command, check=True, capture_output=True, cwd=tmp_path)
    from track2gallery.video import iter_frames

    stamps = [frame.timestamp_ms for frame in iter_frames(video)]
    assert stamps[0] == 0 or stamps[0] is not None
    deltas = [
        stamps[i] - stamps[i - 1]
        for i in range(1, len(stamps))
        if stamps[i] is not None and stamps[i - 1] is not None
    ]
    if len(deltas) >= 2:
        assert max(deltas) - min(deltas) > 20
