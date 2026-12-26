"""Greedy identity association with temporal exclusion and appearance scores."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from track2gallery.structures import (
    AssociationDecision,
    AssociationResult,
    Detection,
    Identity,
    Tracklet,
)

ScoreFn = Callable[[Detection, Detection], float]


def _finite_threshold(threshold: object) -> float:
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError("threshold must be a finite number")
    value = float(threshold)
    if not math.isfinite(value):
        raise ValueError("threshold must be a finite number")
    return value


def _validate_tracklets(tracklets: Sequence[Tracklet]) -> list[Tracklet]:
    copied: list[Tracklet] = []
    seen_tracklets: set[int] = set()
    seen_detections: set[int] = set()
    for tracklet in tracklets:
        if not isinstance(tracklet, Tracklet):
            raise ValueError("tracklets must contain Tracklet instances")
        if not tracklet.detections:
            raise ValueError("tracklet detections must be non-empty")
        if tracklet.tracklet_id in seen_tracklets:
            raise ValueError("tracklet_id values must be unique")
        previous = -1
        for detection in tracklet.detections:
            if detection.frame_index <= previous:
                raise ValueError("tracklet frames must be strictly increasing")
            if detection.detection_id in seen_detections:
                raise ValueError("detection_id values must be unique across tracklets")
            seen_detections.add(detection.detection_id)
            previous = detection.frame_index
        seen_tracklets.add(tracklet.tracklet_id)
        copied.append(tracklet)
    return copied


def _score_pair(score: ScoreFn, tail: Detection, head: Detection) -> float:
    value = score(tail, head)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("score must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("score must be a finite number")
    return number


def associate_tracklets(
    tracklets: Sequence[Tracklet],
    score: ScoreFn,
    *,
    threshold: float,
) -> AssociationResult:
    """Assign each tracklet to an identity using time gaps and appearance scores.

    Identities are numbered from 1 in creation order. A match is accepted only
    when the best score is strictly greater than ``threshold``.
    """

    limit = _finite_threshold(threshold)
    items = _validate_tracklets(tracklets)
    if not items:
        return AssociationResult(identities=[], decisions=[])

    ordered = sorted(items, key=lambda item: (item.start_frame, item.tracklet_id))
    identities: list[Identity] = []
    decisions: list[AssociationDecision] = []
    next_identity = 1

    for tracklet in ordered:
        head = tracklet.detections[0]
        candidates: list[tuple[float, int, int, Identity]] = []
        for identity in identities:
            tail_tracklet = identity.tracklets[-1]
            if tail_tracklet.end_frame < tracklet.start_frame:
                value = _score_pair(score, tail_tracklet.detections[-1], head)
                candidates.append(
                    (value, identity.identity_id, tail_tracklet.tracklet_id, identity)
                )

        if not candidates:
            identity = Identity(next_identity, [tracklet])
            identities.append(identity)
            decisions.append(
                AssociationDecision(
                    tracklet_id=tracklet.tracklet_id,
                    identity_id=identity.label,
                    best_tail_tracklet_id=None,
                    best_score=None,
                    threshold=limit,
                    reason="no_candidate",
                )
            )
            next_identity += 1
            continue

        best_score, _best_identity_id, best_tail_id, best_identity = max(
            candidates, key=lambda item: (item[0], -item[1])
        )
        if best_score > limit:
            best_identity.tracklets.append(tracklet)
            decisions.append(
                AssociationDecision(
                    tracklet_id=tracklet.tracklet_id,
                    identity_id=best_identity.label,
                    best_tail_tracklet_id=best_tail_id,
                    best_score=best_score,
                    threshold=limit,
                    reason="matched",
                )
            )
        else:
            identity = Identity(next_identity, [tracklet])
            identities.append(identity)
            decisions.append(
                AssociationDecision(
                    tracklet_id=tracklet.tracklet_id,
                    identity_id=identity.label,
                    best_tail_tracklet_id=best_tail_id,
                    best_score=best_score,
                    threshold=limit,
                    reason="below_threshold",
                )
            )
            next_identity += 1

    return AssociationResult(identities=identities, decisions=decisions)
