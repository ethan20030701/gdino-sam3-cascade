"""Detection postprocessing — threshold filtering and NMS.

Does NOT call pick_final_box — detection returns ALL boxes that pass
threshold and NMS, without selecting a single "best" box.
"""

from __future__ import annotations

import math
from typing import List, Tuple


def apply_score_threshold(
    boxes_xyxy: List[List[float]],
    scores: List[float],
    labels: List[int],
    phrases: List[str],
    score_threshold: float,
) -> Tuple[List[List[float]], List[float], List[int], List[str]]:
    """Filter candidates by score threshold.

    Args:
        boxes_xyxy: List of [x1, y1, x2, y2] in pixel coordinates.
        scores: Scores per box.
        labels: Integer class labels per box.
        phrases: Text phrases per box.
        score_threshold: Minimum score to keep.

    Returns:
        Filtered (boxes_xyxy, scores, labels, phrases).
    """
    keep = [i for i, s in enumerate(scores)
            if s >= score_threshold and _is_valid_box(boxes_xyxy[i])]
    if not keep:
        return [], [], [], []

    return (
        [boxes_xyxy[i] for i in keep],
        [scores[i] for i in keep],
        [labels[i] for i in keep] if labels else [0] * len(keep),
        [phrases[i] for i in keep] if phrases else [""] * len(keep),
    )


def apply_nms(
    boxes_xyxy: List[List[float]],
    scores: List[float],
    labels: List[int],
    phrases: List[str],
    iou_threshold: float,
) -> Tuple[List[List[float]], List[float], List[int], List[str]]:
    """Apply per-class Non-Maximum Suppression.

    NMS is applied independently within each label class.

    Args:
        boxes_xyxy: List of [x1, y1, x2, y2] in pixel coordinates.
        scores: Scores per box.
        labels: Integer class labels per box.
        phrases: Text phrases per box.
        iou_threshold: IoU threshold for suppression.

    Returns:
        NMS-filtered (boxes_xyxy, scores, labels, phrases).
    """
    if not boxes_xyxy or iou_threshold >= 1.0:
        return boxes_xyxy, scores, labels, phrases

    if len(boxes_xyxy) != len(scores):
        raise ValueError(
            f"Length mismatch: {len(boxes_xyxy)} boxes vs {len(scores)} scores"
        )

    # Group by label
    by_label: dict = {}
    for i, (box, score, label, phrase) in enumerate(
        zip(boxes_xyxy, scores, labels, phrases)
    ):
        lbl = label if isinstance(label, int) else 0
        by_label.setdefault(lbl, []).append((i, box, score, phrase))

    keep_indices = []
    for lbl, items in by_label.items():
        # Sort by score descending
        items_sorted = sorted(items, key=lambda x: x[2], reverse=True)
        suppressed = set()

        for a_idx, (orig_a, box_a, score_a, _) in enumerate(items_sorted):
            if orig_a in suppressed:
                continue
            keep_indices.append(orig_a)
            for b_idx in range(a_idx + 1, len(items_sorted)):
                orig_b, box_b, _, _ = items_sorted[b_idx]
                if orig_b in suppressed:
                    continue
                if _compute_iou(box_a, box_b) >= iou_threshold:
                    suppressed.add(orig_b)

    keep_indices.sort()
    return (
        [boxes_xyxy[i] for i in keep_indices],
        [scores[i] for i in keep_indices],
        [labels[i] for i in keep_indices],
        [phrases[i] for i in keep_indices] if phrases else [""] * len(keep_indices),
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _is_valid_box(box: List[float]) -> bool:
    if len(box) != 4:
        return False
    for v in box:
        if math.isnan(v) or math.isinf(v):
            return False
    x1, y1, x2, y2 = box
    return x2 > x1 and y2 > y1


def _compute_iou(box_a: List[float], box_b: List[float]) -> float:
    """Intersection-over-Union between two xyxy boxes."""
    xa = max(box_a[0], box_b[0])
    ya = max(box_a[1], box_b[1])
    xb = min(box_a[2], box_b[2])
    yb = min(box_a[3], box_b[3])
    inter_w = max(0.0, xb - xa)
    inter_h = max(0.0, yb - ya)
    inter = inter_w * inter_h
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0
