"""Decode one video into frames with timestamps relative to the start."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


class VideoError(RuntimeError):
    """Raised when a source video cannot be opened or decoded."""


@dataclass(frozen=True)
class VideoFrame:
    """One decoded frame and its timeline metadata."""

    frame_index: int
    image: np.ndarray
    timestamp_ms: float | None
    time_source: str


@dataclass(frozen=True)
class VideoInfo:
    """Container properties observed while opening a video."""

    path: Path
    width: int
    height: int
    fps: float | None
    frame_count_hint: int | None


def open_video(path: Path) -> tuple[cv2.VideoCapture, VideoInfo]:
    """Open a video file or raise VideoError."""

    if not path.is_file():
        raise VideoError(f"source video does not exist: {path}")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise VideoError(f"source video cannot be decoded: {path}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps_value = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    fps = fps_value if fps_value > 0 else None
    count_value = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    info = VideoInfo(
        path=path,
        width=width,
        height=height,
        fps=fps,
        frame_count_hint=count_value if count_value > 0 else None,
    )
    return capture, info


def iter_frames(path: Path) -> Iterator[VideoFrame]:
    """Yield frames in decode order with timestamps relative to the first frame."""

    capture, info = open_video(path)
    origin_ms: float | None = None
    previous_ms: float | None = None
    use_pts = True
    index = 0
    try:
        while True:
            ok, image = capture.read()
            if not ok:
                break
            if image is None or image.size == 0:
                raise VideoError(f"decoded an empty frame at index {index}")
            raw_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            if origin_ms is None:
                origin_ms = raw_ms
            relative = raw_ms - origin_ms
            if index > 0 and (
                relative < 0 or (previous_ms is not None and relative < previous_ms)
            ):
                use_pts = False
            previous_ms = relative
            if use_pts and (index == 0 or relative > 0 or info.fps is None):
                timestamp = relative
                source = "pts"
            elif info.fps is not None:
                timestamp = index * 1000.0 / info.fps
                source = "fps"
            else:
                timestamp = None
                source = "unknown"
            yield VideoFrame(index, image, timestamp, source)
            index += 1
    finally:
        capture.release()
    if index == 0:
        raise VideoError(f"source video contains no frames: {path}")
