"""Convert cached decoded detector rows into original-frame person boxes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from track2gallery.filtering.dual_nms import RawPrediction

DECODE_VERSION = "yolov5-decoded-v1"
SCORE_SEMANTICS = "objectness_times_class_score"
CACHE_FORMAT_VERSION = 2


@dataclass(frozen=True)
class DecodedFrame:
    """One frame of decoded detector output before class filtering or NMS."""

    frame_index: int
    timestamp_ms: float | None
    time_source: str
    width: int
    height: int
    ratio: float
    pad: tuple[float, float]
    predictions: np.ndarray


def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    """Convert center-size boxes to corner boxes."""

    converted = np.empty_like(boxes, dtype=np.float64)
    converted[:, 0] = boxes[:, 0] - boxes[:, 2] / 2.0
    converted[:, 1] = boxes[:, 1] - boxes[:, 3] / 2.0
    converted[:, 2] = boxes[:, 0] + boxes[:, 2] / 2.0
    converted[:, 3] = boxes[:, 1] + boxes[:, 3] / 2.0
    return converted


def scale_boxes_unclipped(
    boxes: np.ndarray, ratio: float, pad: tuple[float, float]
) -> np.ndarray:
    """Map letterboxed xyxy boxes back to the source image without clipping."""

    scaled = boxes.copy()
    scaled[:, [0, 2]] -= pad[0]
    scaled[:, [1, 3]] -= pad[1]
    scaled[:, :4] /= ratio
    return scaled


def raw_predictions_from_decoded(
    frame: DecodedFrame, classes: tuple[int, ...]
) -> list[RawPrediction]:
    """Filter person rows and map them to original coordinates.

    The input array is copied first so Primary and Auxiliary later receive
    independent working values. Scores are objectness times class probability.
    """

    predictions = np.array(frame.predictions, copy=True)
    if predictions.size == 0:
        return []
    if predictions.ndim != 2 or predictions.shape[1] < 6:
        raise ValueError("decoded predictions must have shape (N, 5+nc)")
    obj = predictions[:, 4]
    class_scores = predictions[:, 5:]
    class_ids = class_scores.argmax(axis=1)
    scores = obj * class_scores[np.arange(len(predictions)), class_ids]
    selected = np.ones(len(predictions), dtype=bool)
    if classes:
        selected &= np.isin(class_ids, np.array(classes))
    raw_ids = np.nonzero(selected)[0]
    if raw_ids.size == 0:
        return []
    boxes = xywh_to_xyxy(predictions[raw_ids][:, :4])
    boxes = scale_boxes_unclipped(boxes, frame.ratio, frame.pad)
    results: list[RawPrediction] = []
    for raw_id, box, score in zip(raw_ids, boxes, scores[raw_ids], strict=True):
        x1, y1, x2, y2 = (float(value) for value in box)
        results.append(RawPrediction(int(raw_id), x1, y1, x2, y2, float(score)))
    return results


def encode_test_boxes(
    boxes: list[tuple[int, float, float, float, float, float]],
) -> np.ndarray:
    """Pack original-frame xyxy person boxes as decoded rows for tests.

    Each item is ``(raw_id, confidence, x1, y1, x2, y2)``. Objectness is 1 and
    the person class score carries the final confidence. Rows are placed at the
    given raw indices so later class filtering keeps the same identifiers.
    """

    if not boxes:
        return np.zeros((0, 6), dtype=np.float32)
    max_id = max(item[0] for item in boxes)
    rows = np.zeros((max_id + 1, 6), dtype=np.float32)
    for raw_id, confidence, x1, y1, x2, y2 in boxes:
        rows[raw_id, 0] = (x1 + x2) / 2.0
        rows[raw_id, 1] = (y1 + y2) / 2.0
        rows[raw_id, 2] = x2 - x1
        rows[raw_id, 3] = y2 - y1
        rows[raw_id, 4] = 1.0
        rows[raw_id, 5] = confidence
    return rows
