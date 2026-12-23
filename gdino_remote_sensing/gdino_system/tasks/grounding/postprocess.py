"""Grounding postprocessing — box selection for referring expressions.

Ports the spatial/area re-ranking logic from run_mmdet_rec_vis_v7_1.py:
  - Area priors per class (CLASS_AREA_PRIORS)
  - Spatial cue extraction (left/right/top/bottom/middle/corner/small/large)
  - Relation-based cross-candidate re-ranking (apply_relation_rerank)

When instruction and obj_cls are provided, the full re-ranking is applied.
When they are omitted (backward-compatible), raw argmax is used.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

# ============================================================================
# Constants from run_mmdet_rec_vis_v7_1.py
# ============================================================================

SMALL_OBJECT_CLASSES = {"vehicle", "windmill"}
LINEAR_STRUCTURE_CLASSES = {"trainstation", "train station", "bridge", "overpass"}
AREA_STRUCTURE_CLASSES = {
    "expressway service area", "basketball court", "tennis court",
    "baseball diamond", "storage tank", "football field", "ground track field",
}
RERANK_WHITELIST = {
    "vehicle", "ship", "harbor",
    "tennis-court", "tennis court", "airplane", "plane",
    "swimming-pool", "swimming pool",
    "baseball-diamond", "baseball diamond",
}

CLASS_AREA_PRIORS: Dict[str, Tuple[float, float]] = {
    "vehicle": (0.0002, 0.01),
    "windmill": (0.001, 0.03),
    "bridge": (0.01, 0.18),
    "overpass": (0.003, 0.08),
    "trainstation": (0.05, 0.40),
    "train station": (0.05, 0.40),
    "tennis-court": (0.02, 0.18),
    "tennis court": (0.02, 0.18),
    "basketball-court": (0.03, 0.22),
    "basketball court": (0.03, 0.22),
    "storage-tank": (0.003, 0.08),
    "storage tank": (0.003, 0.08),
    "expressway-service-area": (0.08, 0.65),
    "expressway service area": (0.08, 0.65),
    "baseball-diamond": (0.05, 0.30),
    "baseball diamond": (0.05, 0.30),
    "football-field": (0.02, 0.18),
    "football field": (0.02, 0.18),
    "ground-track-field": (0.04, 0.30),
    "ground track field": (0.04, 0.30),
    "airplane": (0.01, 0.25),
    "plane": (0.01, 0.25),
    "ship": (0.005, 0.20),
    "harbor": (0.01, 0.30),
    "swimming-pool": (0.01, 0.18),
    "swimming pool": (0.01, 0.18),
}


# ============================================================================
# Box utilities
# ============================================================================

def _pixel_to_percent(box: List[float], img_w: int, img_h: int) -> List[float]:
    """Convert pixel xyxy to percentage (0-100 scale)."""
    x1, y1, x2, y2 = box
    return [
        round(x1 / img_w * 100.0, 4),
        round(y1 / img_h * 100.0, 4),
        round(x2 / img_w * 100.0, 4),
        round(y2 / img_h * 100.0, 4),
    ]


def _box_area_pct(box_pct: List[float]) -> float:
    """Area of a percentage-coordinate box as fraction of image (0-1)."""
    x1, y1, x2, y2 = box_pct
    w = max(0.0, x2 - x1)
    h = max(0.0, y2 - y1)
    return (w / 100.0) * (h / 100.0)


def _box_center_pct(box_pct: List[float]) -> Tuple[float, float]:
    x1, y1, x2, y2 = box_pct
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _is_valid_box(box: List[float]) -> bool:
    if len(box) != 4:
        return False
    for v in box:
        if math.isnan(v) or math.isinf(v):
            return False
    x1, y1, x2, y2 = box
    return x2 > x1 and y2 > y1


# ============================================================================
# Instruction cue extraction
# ============================================================================

def _get_spatial_target(instruction: str) -> Tuple[float, float]:
    """Extract expected spatial position from instruction text."""
    text = instruction.lower()
    target_x, target_y = 50.0, 50.0
    if "left" in text:
        target_x = 20.0
    if "right" in text:
        target_x = 80.0
    if "center" in text or "middle" in text or "centre" in text:
        target_x = 50.0
    if "top" in text or "upper" in text:
        target_y = 20.0
    if "bottom" in text or "lower" in text:
        target_y = 80.0
    if "center" in text or "middle" in text or "centre" in text:
        target_y = 50.0
    return target_x, target_y


def _extract_cues(instruction: str) -> Dict[str, bool]:
    """Extract spatial/attribute cues from instruction."""
    text = instruction.lower()
    return {
        "left": "left" in text,
        "right": "right" in text,
        "top": "top" in text or "upper" in text,
        "bottom": "bottom" in text or "lower" in text,
        "middle": "middle" in text or "center" in text or "centre" in text,
        "corner": "corner" in text,
        "small": "small" in text,
        "large": "large" in text or "larger" in text or "largest" in text,
        "largest": "largest" in text,
        "left_most": "left-most" in text or "leftmost" in text or "far left" in text,
        "right_most": "right-most" in text or "rightmost" in text or "far right" in text,
        "top_most": "top-most" in text or "topmost" in text,
        "bottom_most": "bottom-most" in text or "bottommost" in text,
    }


# ============================================================================
# Per-candidate scoring (from v7_1.py score_candidate)
# ============================================================================

def _score_candidate(
    box_pct: List[float],
    raw_score: float,
    obj_cls: str,
    instruction: str,
) -> Tuple[float, List[str]]:
    """Score a single candidate box with area priors and spatial cues."""
    cx, cy = _box_center_pct(box_pct)
    area = _box_area_pct(box_pct)
    target_x, target_y = _get_spatial_target(instruction)

    final_score = float(raw_score)
    reasons: List[str] = []

    # --- Area prior ---
    area_prior = CLASS_AREA_PRIORS.get(obj_cls)
    if area_prior is not None:
        min_area, max_area = area_prior
        if area < min_area:
            final_score *= 0.35
            reasons.append(f"area<{min_area}")
        elif area > max_area:
            final_score *= 0.35
            reasons.append(f"area>{max_area}")
        else:
            final_score *= 1.15
            reasons.append("area_in_range")

    # --- Spatial distance ---
    dist = math.sqrt((cx - target_x) ** 2 + (cy - target_y) ** 2)
    spatial_factor = max(0.45, 1.15 - dist / 100.0)
    final_score *= spatial_factor
    reasons.append(f"spatial={spatial_factor:.3f}")

    # --- Small object with large box penalty ---
    if obj_cls in SMALL_OBJECT_CLASSES and area > 0.03:
        final_score *= 0.25
        reasons.append("small_obj_large_box")

    # --- Linear structure bonus ---
    if obj_cls in LINEAR_STRUCTURE_CLASSES:
        x1, y1, x2, y2 = box_pct
        w = max(0.0, x2 - x1)
        h = max(0.0, y2 - y1)
        elongation = max(w, h) / max(1e-6, min(w, h))
        if elongation > 2.0:
            final_score *= 1.08
            reasons.append("linear_bonus")

    # --- Area structure too-small penalty ---
    if obj_cls in AREA_STRUCTURE_CLASSES and area < 0.01:
        final_score *= 0.30
        reasons.append("area_struct_too_small")

    return final_score, reasons


# ============================================================================
# Cross-candidate re-ranking (from v7_1.py apply_relation_rerank)
# ============================================================================

def _percentile_rank(value: float, sorted_values: List[float], reverse: bool = False) -> float:
    if len(sorted_values) <= 1:
        return 1.0
    ordered = sorted(sorted_values, reverse=reverse)
    idx = ordered.index(value)
    return 1.0 - idx / (len(ordered) - 1)


def _apply_relation_rerank(
    ranked_items: List[dict],
    instruction: str,
    obj_cls: str,
) -> List[dict]:
    """Cross-candidate re-ranking based on spatial relation cues."""
    if not ranked_items:
        return ranked_items

    if obj_cls not in RERANK_WHITELIST:
        return ranked_items

    cues = _extract_cues(instruction)
    if not any(cues.values()):
        return ranked_items

    xs = [_box_center_pct(item["box_pct"])[0] for item in ranked_items]
    ys = [_box_center_pct(item["box_pct"])[1] for item in ranked_items]
    areas = [_box_area_pct(item["box_pct"]) for item in ranked_items]

    reranked = []
    for item in ranked_items:
        cx, cy = _box_center_pct(item["box_pct"])
        area = _box_area_pct(item["box_pct"])
        leftness = _clamp01((100.0 - cx) / 100.0)
        rightness = _clamp01(cx / 100.0)
        topness = _clamp01((100.0 - cy) / 100.0)
        bottomness = _clamp01(cy / 100.0)
        middle_x = 1.0 - min(abs(cx - 50.0) / 50.0, 1.0)
        middle_y = 1.0 - min(abs(cy - 50.0) / 50.0, 1.0)
        centerness = (middle_x + middle_y) / 2.0
        area_norm = _clamp01(area)

        mult = 1.0
        if cues["left"]:
            mult *= 0.88 + 0.34 * (0.65 * leftness + 0.35 * _percentile_rank(cx, xs, reverse=False))
        if cues["right"]:
            mult *= 0.88 + 0.34 * (0.65 * rightness + 0.35 * _percentile_rank(cx, xs, reverse=True))
        if cues["top"]:
            mult *= 0.88 + 0.34 * (0.65 * topness + 0.35 * _percentile_rank(cy, ys, reverse=False))
        if cues["bottom"]:
            mult *= 0.88 + 0.34 * (0.65 * bottomness + 0.35 * _percentile_rank(cy, ys, reverse=True))
        if cues["middle"]:
            mult *= 0.90 + 0.24 * centerness
        if cues["small"]:
            mult *= 0.85 + 0.38 * (0.50 * (1.0 - area_norm) + 0.50 * _percentile_rank(area, areas, reverse=False))
        if cues["large"] or cues["largest"]:
            mult *= 0.85 + 0.38 * (0.50 * area_norm + 0.50 * _percentile_rank(area, areas, reverse=True))
        if cues["left_most"]:
            mult *= 0.84 + 0.42 * _percentile_rank(cx, xs, reverse=False)
        if cues["right_most"]:
            mult *= 0.84 + 0.42 * _percentile_rank(cx, xs, reverse=True)
        if cues["top_most"]:
            mult *= 0.84 + 0.42 * _percentile_rank(cy, ys, reverse=False)
        if cues["bottom_most"]:
            mult *= 0.84 + 0.42 * _percentile_rank(cy, ys, reverse=True)
        if cues["corner"] and (
            (cues["left"] or cues["right"]) and (cues["top"] or cues["bottom"])
        ):
            corner_strength = 1.0
            if cues["left"]: corner_strength *= leftness
            if cues["right"]: corner_strength *= rightness
            if cues["top"]: corner_strength *= topness
            if cues["bottom"]: corner_strength *= bottomness
            corner_strength = _clamp01(corner_strength * 1.8)
            mult *= 0.88 + 0.36 * corner_strength

        new_item = dict(item)
        new_item["adjusted_score"] = item["adjusted_score"] * mult
        new_item["reasons"] = item.get("reasons", []) + [f"relation_mult={mult:.3f}"]
        reranked.append(new_item)

    reranked.sort(key=lambda x: x["adjusted_score"], reverse=True)
    return reranked


# ============================================================================
# Public API
# ============================================================================

def compute_adjusted_scores(
    boxes_xyxy: List[List[float]],
    scores: List[float],
    phrases: Optional[List[str]] = None,
    image_width: int = 0,
    image_height: int = 0,
    instruction: str = "",
    obj_cls: str = "",
) -> List[float]:
    """Compute adjusted scores for each candidate box.

    When instruction and obj_cls are both non-empty, applies the full
    spatial/area re-ranking from run_mmdet_rec_vis_v7_1.py:
      1. Per-candidate scoring with area priors and spatial cues
      2. Cross-candidate relation-based re-ranking

    When instruction or obj_cls is empty (backward-compatible), returns
    raw scores unchanged (identity).

    Args:
        boxes_xyxy: List of [x1, y1, x2, y2] in pixel coordinates.
        scores: Raw model scores.
        phrases: Optional text labels per box.
        image_width, image_height: Image dimensions.
        instruction: Referring expression text (triggers re-ranking).
        obj_cls: Normalized object class name (triggers re-ranking).

    Returns:
        List of adjusted scores, same length as scores.
    """
    n = len(boxes_xyxy)
    if n == 0:
        return []

    # Backward-compatible: no instruction → identity
    if not instruction or not obj_cls or image_width <= 0 or image_height <= 0:
        return list(scores)

    # --- Stage 1: per-candidate scoring ---
    ranked = []
    for i, (box, score) in enumerate(zip(boxes_xyxy, scores)):
        if not _is_valid_box(box):
            continue
        box_pct = _pixel_to_percent(box, image_width, image_height)
        adj_score, reasons = _score_candidate(box_pct, score, obj_cls, instruction)
        ranked.append({
            "index": i,
            "box_pct": box_pct,
            "adjusted_score": adj_score,
            "reasons": reasons,
        })

    if not ranked:
        return list(scores)

    # --- Stage 2: cross-candidate relation re-ranking ---
    ranked = _apply_relation_rerank(ranked, instruction, obj_cls)

    # --- Build output array ---
    adjusted = list(scores)  # start with identity
    for item in ranked:
        adjusted[item["index"]] = item["adjusted_score"]

    return adjusted


def pick_final_box(
    boxes_xyxy: List[List[float]],
    adjusted_scores: List[float],
) -> Tuple[int, Optional[List[float]], float]:
    """Select the best box for a referring expression.

    CURRENT POLICY: argmax of adjusted_scores.
    This is the validated behavior — future reranking strategies should
    be implemented here without changing the caller.

    Args:
        boxes_xyxy: List of [x1, y1, x2, y2] in pixel coordinates.
        adjusted_scores: Adjusted scores (from compute_adjusted_scores).

    Returns:
        (selected_index, selected_box_xyxy, adjusted_score).
        selected_index = -1 if no valid candidates.
    """
    if not boxes_xyxy or not adjusted_scores:
        return -1, None, 0.0

    if len(boxes_xyxy) != len(adjusted_scores):
        raise ValueError(
            f"Length mismatch: {len(boxes_xyxy)} boxes vs {len(adjusted_scores)} scores"
        )

    # Validate boxes first
    valid_indices = [i for i, b in enumerate(boxes_xyxy)
                     if _is_valid_box(b)]
    if not valid_indices:
        return -1, None, 0.0

    # Argmax among valid indices
    best_idx = max(valid_indices, key=lambda i: adjusted_scores[i])
    best_box = boxes_xyxy[best_idx]
    best_score = adjusted_scores[best_idx]

    return best_idx, list(best_box), float(best_score)
