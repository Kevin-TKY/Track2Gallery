"""Write gallery crops and traceable metadata."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from track2gallery.models.reid import crop_detection
from track2gallery.structures import AssociationResult, Detection, TrackingResult

CSV_COLUMNS = [
    "source_id",
    "detection_id",
    "frame_index",
    "timestamp_ms",
    "time_source",
    "camera_id",
    "x1",
    "y1",
    "x2",
    "y2",
    "crop_x1",
    "crop_y1",
    "crop_x2",
    "crop_y2",
    "confidence",
    "raw_prediction_id",
    "tracklet_id",
    "identity_id",
    "image_path",
    "rejection_reason",
    "overlap_match",
    "overlap_group",
    "overlap_iou",
]


@dataclass(frozen=True)
class DetectionTrace:
    """Optional dual-NMS provenance for one Primary candidate."""

    raw_prediction_id: int | None = None
    overlap_match: str = ""
    overlap_group: str = ""
    overlap_iou: float | None = None


def crop_bounds(
    box_xyxy: tuple[float, float, float, float], width: int, height: int
) -> tuple[int, int, int, int]:
    """Return integer crop bounds using floor for the top-left and ceil for the bottom-right."""

    x1, y1, x2, y2 = box_xyxy
    crop_x1 = max(0, int(np.floor(x1)))
    crop_y1 = max(0, int(np.floor(y1)))
    crop_x2 = min(width, int(np.ceil(x2)))
    crop_y2 = min(height, int(np.ceil(y2)))
    return crop_x1, crop_y1, crop_x2, crop_y2


def stage_crop(
    directory: Path, frame: np.ndarray, detection: Detection
) -> tuple[int, int, int, int]:
    """Write one final-quality JPEG before its identity has been assigned."""

    height, width = frame.shape[:2]
    box = detection.bbox
    bounds = crop_bounds((box.x1, box.y1, box.x2, box.y2), width, height)
    rgb = crop_detection(frame, box)[:, :, ::-1]
    Image.fromarray(rgb).save(
        directory / f"{detection.detection_id}.jpg", format="JPEG", quality=95
    )
    return bounds


def write_gallery(
    output_dir: Path,
    *,
    source_id: str,
    camera_id: str,
    detections: list[Detection],
    staged: Path,
    bounds: dict[int, tuple[int, int, int, int]],
    timestamps: dict[int, tuple[float | None, str]],
    tracking: TrackingResult,
    association: AssociationResult,
    summary: dict,
    traces: dict[int, DetectionTrace] | None = None,
) -> None:
    """Export one JPEG per kept detection and write metadata files."""

    metadata_dir = output_dir / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    tracklet_of: dict[int, int] = {}
    for tracklet in tracking.tracklets:
        for detection in tracklet.detections:
            tracklet_of[detection.detection_id] = tracklet.tracklet_id
    identity_of: dict[int, str] = {}
    occupied: set[tuple[str, int]] = set()
    for identity in association.identities:
        for tracklet in identity.tracklets:
            for detection in tracklet.detections:
                key = (identity.label, detection.frame_index)
                if key in occupied:
                    raise ValueError(
                        "identity "
                        f"{identity.label} has more than one kept box on frame "
                        f"{detection.frame_index}"
                    )
                occupied.add(key)
                identity_of[detection.detection_id] = identity.label

    with (metadata_dir / "detections.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        trace_map = traces or {}
        for detection in sorted(detections, key=lambda item: item.detection_id):
            timestamp_ms, time_source = timestamps[detection.frame_index]
            reason = tracking.rejected.get(detection.detection_id, "")
            trace = trace_map.get(detection.detection_id, DetectionTrace())
            image_path = ""
            crop = ("", "", "", "")
            tracklet_id = tracklet_of.get(detection.detection_id, "")
            identity_id = identity_of.get(detection.detection_id, "")
            if not reason:
                crop = bounds[detection.detection_id]
                folder = output_dir / identity_id
                folder.mkdir(parents=True, exist_ok=True)
                relative = f"{identity_id}/frame_{detection.frame_index:08d}.jpg"
                image_path = relative
                (staged / f"{detection.detection_id}.jpg").rename(output_dir / relative)
            writer.writerow(
                {
                    "source_id": source_id,
                    "detection_id": detection.detection_id,
                    "frame_index": detection.frame_index,
                    "timestamp_ms": "" if timestamp_ms is None else f"{timestamp_ms:.3f}",
                    "time_source": time_source,
                    "camera_id": camera_id,
                    "x1": detection.bbox.x1,
                    "y1": detection.bbox.y1,
                    "x2": detection.bbox.x2,
                    "y2": detection.bbox.y2,
                    "crop_x1": crop[0],
                    "crop_y1": crop[1],
                    "crop_x2": crop[2],
                    "crop_y2": crop[3],
                    "confidence": detection.confidence,
                    "raw_prediction_id": (
                        "" if trace.raw_prediction_id is None else trace.raw_prediction_id
                    ),
                    "tracklet_id": tracklet_id,
                    "identity_id": identity_id,
                    "image_path": image_path,
                    "rejection_reason": reason,
                    "overlap_match": trace.overlap_match,
                    "overlap_group": trace.overlap_group,
                    "overlap_iou": "" if trace.overlap_iou is None else trace.overlap_iou,
                }
            )

    tracklets_payload = [
        {
            "tracklet_id": tracklet.tracklet_id,
            "start_frame": tracklet.start_frame,
            "end_frame": tracklet.end_frame,
            "detection_ids": [item.detection_id for item in tracklet.detections],
        }
        for tracklet in tracking.tracklets
    ]
    identities_payload = [
        {
            "identity_id": identity.label,
            "tracklet_ids": [tracklet.tracklet_id for tracklet in identity.tracklets],
            "detection_ids": [
                detection.detection_id
                for tracklet in identity.tracklets
                for detection in tracklet.detections
            ],
        }
        for identity in association.identities
    ]
    decisions_payload = [
        {
            "tracklet_id": decision.tracklet_id,
            "identity_id": decision.identity_id,
            "best_tail_tracklet_id": decision.best_tail_tracklet_id,
            "best_score": decision.best_score,
            "threshold": decision.threshold,
            "reason": decision.reason,
        }
        for decision in association.decisions
    ]
    (metadata_dir / "tracklets.json").write_text(
        json.dumps({"tracklets": tracklets_payload}, indent=2) + "\n", encoding="utf-8"
    )
    (metadata_dir / "identities.json").write_text(
        json.dumps({"identities": identities_payload, "decisions": decisions_payload}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    (metadata_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
