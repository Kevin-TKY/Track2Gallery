"""Atomic on-disk caches for decoded YOLO frames and Re-ID embeddings."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from track2gallery.config_io import canonical_hash
from track2gallery.decoded import CACHE_FORMAT_VERSION, DECODE_VERSION, DecodedFrame
from track2gallery.models.safe_load import sha256_file

TIME_SOURCE_TO_CODE = {"pts": 0, "fps": 1, "unknown": 2}
CODE_TO_TIME_SOURCE = {value: key for key, value in TIME_SOURCE_TO_CODE.items()}
YOLO_CHUNK_FRAMES = 32


class CacheError(RuntimeError):
    """Raised when a cache entry is missing, damaged or incompatible."""


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write bytes to a temporary file and replace the destination."""

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON through a temporary file."""

    atomic_write_bytes(path, (json.dumps(payload, indent=2) + "\n").encode("utf-8"))


def detector_cache_id(parts: dict[str, Any]) -> str:
    """Hash the inputs that change decoded detector output."""

    required = {
        "video_sha256",
        "frame_start",
        "frame_end",
        "frame_stride",
        "decode",
        "preprocess",
        "architecture",
        "weights_sha256",
        "imgsz",
        "backend",
        "precision",
        "seed",
        "decode_version",
        "format_version",
    }
    missing = required - set(parts)
    if missing:
        raise CacheError(f"detector cache key is missing {sorted(missing)[0]}")
    return canonical_hash({key: parts[key] for key in sorted(parts)})


def reid_feature_key(parts: dict[str, Any], tensor: np.ndarray) -> str:
    """Hash one preprocessed Re-ID tensor and the model rules that consume it."""

    array = np.ascontiguousarray(tensor)
    digest = canonical_hash(
        {
            **parts,
            "shape": list(array.shape),
            "dtype": str(array.dtype),
            "tensor_sha256": hashlib.sha256(array.tobytes()).hexdigest(),
        }
    )
    return digest


class YoloCacheWriter:
    """Write decoded frames in chunks and publish the cache atomically."""

    def __init__(self, cache_root: Path, cache_id: str, chunk_frames: int = YOLO_CHUNK_FRAMES):
        self.cache_root = cache_root
        self.cache_id = cache_id
        self.chunk_frames = chunk_frames
        yolo_root = cache_root / "yolo"
        yolo_root.mkdir(parents=True, exist_ok=True)
        self.final_dir = yolo_root / cache_id
        self.tmp_dir = Path(tempfile.mkdtemp(prefix=f".{cache_id}.", dir=yolo_root))
        self._frames: list[DecodedFrame] = []
        self._chunks: list[dict[str, Any]] = []
        self._closed = False

    def add(self, frame: DecodedFrame) -> None:
        self._frames.append(frame)
        if len(self._frames) >= self.chunk_frames:
            self._flush_chunk()

    def finalize(self, extra: dict[str, Any] | None = None) -> Path:
        if self._frames:
            self._flush_chunk()
        manifest = {
            "format_version": CACHE_FORMAT_VERSION,
            "decode_version": DECODE_VERSION,
            "score_semantics": "objectness_and_class_scores_separate",
            "detector_cache_id": self.cache_id,
            "complete": True,
            "frame_count": sum(chunk["end"] - chunk["start"] for chunk in self._chunks),
            "chunks": self._chunks,
        }
        if extra:
            manifest.update(extra)
        atomic_write_json(self.tmp_dir / "manifest.json", manifest)
        if self.final_dir.exists():
            shutil.rmtree(self.final_dir)
        os.replace(self.tmp_dir, self.final_dir)
        self._closed = True
        return self.final_dir

    def abort(self) -> None:
        if not self._closed and self.tmp_dir.exists():
            shutil.rmtree(self.tmp_dir, ignore_errors=True)
        self._closed = True

    def _flush_chunk(self) -> None:
        frames = self._frames
        self._frames = []
        start = frames[0].frame_index
        end = frames[-1].frame_index + 1
        offsets = [0]
        rows: list[np.ndarray] = []
        for frame in frames:
            predictions = np.asarray(frame.predictions, dtype=np.float32)
            if predictions.ndim != 2:
                raise CacheError("decoded predictions must be a 2-d numeric array")
            rows.append(predictions)
            offsets.append(offsets[-1] + len(predictions))
        stacked = (
            np.concatenate(rows, axis=0)
            if rows and offsets[-1]
            else np.zeros((0, 6), dtype=np.float32)
        )
        name = f"chunk_{len(self._chunks):05d}.npz"
        path = self.tmp_dir / name
        np.savez(
            path,
            frame_index=np.array([frame.frame_index for frame in frames], dtype=np.int32),
            timestamp_ms=np.array(
                [
                    np.nan if frame.timestamp_ms is None else frame.timestamp_ms
                    for frame in frames
                ],
                dtype=np.float64,
            ),
            time_source=np.array(
                [TIME_SOURCE_TO_CODE.get(frame.time_source, 2) for frame in frames],
                dtype=np.int8,
            ),
            width=np.array([frame.width for frame in frames], dtype=np.int32),
            height=np.array([frame.height for frame in frames], dtype=np.int32),
            ratio=np.array([frame.ratio for frame in frames], dtype=np.float64),
            pad=np.array([frame.pad for frame in frames], dtype=np.float64),
            offsets=np.array(offsets, dtype=np.int32),
            predictions=stacked,
        )
        self._chunks.append(
            {
                "name": name,
                "start": start,
                "end": end,
                "sha256": sha256_file(path),
                "shapes": {
                    "predictions": list(stacked.shape),
                    "offsets": [len(offsets)],
                },
                "dtypes": {"predictions": "float32", "offsets": "int32"},
                "complete": True,
            }
        )


class YoloCacheReader:
    """Read a completed YOLO cache without loading every frame at once."""

    def __init__(self, cache_root: Path, cache_id: str) -> None:
        self.directory = cache_root / "yolo" / cache_id
        self.manifest = self._load_manifest()
        self._chunk_cache: dict[str, dict[str, np.ndarray]] = {}

    def _load_manifest(self) -> dict[str, Any]:
        manifest_path = self.directory / "manifest.json"
        if not manifest_path.is_file():
            raise CacheError(f"yolo cache is missing: {self.directory}")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise CacheError("yolo cache manifest is damaged") from exc
        if manifest.get("format_version") != CACHE_FORMAT_VERSION:
            raise CacheError("yolo cache format version is unsupported")
        if manifest.get("decode_version") != DECODE_VERSION:
            raise CacheError("yolo cache decode version is unsupported")
        if not manifest.get("complete"):
            raise CacheError("yolo cache is incomplete")
        if not manifest.get("chunks") or not manifest.get("frame_count"):
            raise CacheError("yolo cache contains no frames")
        for chunk in manifest.get("chunks", []):
            path = self.directory / chunk["name"]
            if not path.is_file():
                raise CacheError(f"yolo cache chunk is missing: {chunk['name']}")
            if sha256_file(path) != chunk.get("sha256"):
                raise CacheError(f"yolo cache chunk hash mismatch: {chunk['name']}")
            if not chunk.get("complete"):
                raise CacheError(f"yolo cache chunk is incomplete: {chunk['name']}")
        return manifest

    @property
    def frame_count(self) -> int:
        return int(self.manifest["frame_count"])

    def iter_frames(self) -> Iterator[DecodedFrame]:
        for chunk in self.manifest["chunks"]:
            arrays = self._load_chunk(chunk["name"])
            offsets = arrays["offsets"]
            for index, frame_index in enumerate(arrays["frame_index"].tolist()):
                start = int(offsets[index])
                stop = int(offsets[index + 1])
                timestamp = float(arrays["timestamp_ms"][index])
                yield DecodedFrame(
                    frame_index=int(frame_index),
                    timestamp_ms=None if np.isnan(timestamp) else timestamp,
                    time_source=CODE_TO_TIME_SOURCE.get(
                        int(arrays["time_source"][index]), "unknown"
                    ),
                    width=int(arrays["width"][index]),
                    height=int(arrays["height"][index]),
                    ratio=float(arrays["ratio"][index]),
                    pad=(float(arrays["pad"][index][0]), float(arrays["pad"][index][1])),
                    predictions=np.array(arrays["predictions"][start:stop], copy=True),
                )

    def _load_chunk(self, name: str) -> dict[str, np.ndarray]:
        if name not in self._chunk_cache:
            path = self.directory / name
            try:
                loaded = np.load(path, allow_pickle=False)
            except Exception as exc:
                raise CacheError(f"yolo cache chunk is damaged: {name}") from exc
            self._chunk_cache = {name: {key: loaded[key] for key in loaded.files}}
        return self._chunk_cache[name]


def yolo_cache_available(cache_root: Path, cache_id: str) -> bool:
    """Return True when a complete compatible YOLO cache can be opened."""

    try:
        YoloCacheReader(cache_root, cache_id)
    except CacheError:
        return False
    return True


class ReidCache:
    """Store one embedding per content-addressed key."""

    def __init__(self, cache_root: Path) -> None:
        self.directory = cache_root / "reid"
        self.directory.mkdir(parents=True, exist_ok=True)

    def path_for(self, key: str) -> Path:
        return self.directory / f"{key}.npz"

    def get(self, key: str, feature_dim: int) -> np.ndarray | None:
        path = self.path_for(key)
        if not path.is_file():
            return None
        try:
            loaded = np.load(path, allow_pickle=False)
            vector = np.array(loaded["embedding"], dtype=np.float32, copy=True)
        except Exception as exc:
            raise CacheError(f"reid cache embedding is damaged: {key}") from exc
        if vector.ndim != 1 or not np.isfinite(vector).all():
            raise CacheError(f"reid cache embedding has an invalid shape or values: {key}")
        if feature_dim > 0 and vector.shape != (feature_dim,):
            raise CacheError(f"reid cache embedding has an invalid shape or values: {key}")
        return vector

    def put(self, key: str, vector: np.ndarray, feature_dim: int) -> None:
        array = np.asarray(vector, dtype=np.float32)
        if array.shape != (feature_dim,) or not np.isfinite(array).all():
            raise CacheError("refusing to write an invalid Re-ID embedding")
        path = self.path_for(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{key}.", dir=path.parent, suffix=".npz")
        os.close(fd)
        try:
            np.savez(tmp_name, embedding=array)
            os.replace(tmp_name, path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
