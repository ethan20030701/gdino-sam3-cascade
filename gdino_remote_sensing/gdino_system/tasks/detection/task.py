"""Detection task — open-vocabulary instance detection via GDINO.

Input:  image_path + class prompt ("vehicle . ship . airplane .")
Output: all boxes that pass score threshold and optional per-class NMS.

Supports:
  - full_image inference (default)
  - tiled inference (optional, for small-object recall on large images)
  - raw_predictions output (pre-threshold, pre-NMS, for offline diagnostics)

IMPORTANT: Detection does NOT call pick_final_box.  It returns all
valid detections.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image, ImageDraw

from gdino_system.runtime.gdino_runtime import GdinoModel
from gdino_system.tasks.detection.label_mapping import (
    map_label_ids,
    parse_class_prompt,
)
from gdino_system.tasks.detection.postprocess import apply_nms, apply_score_threshold
from gdino_system.tasks.detection.schemas import DetectionOutput

logger = logging.getLogger(__name__)

DEFAULT_CLASS_PROMPT_SEPARATOR = " . "

# Distinct colors per class index
_CLASS_COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
    (255, 0, 255), (0, 255, 255), (128, 255, 0), (255, 128, 0),
    (0, 128, 255), (128, 0, 255),
]

# Default tile config
DEFAULT_TILE_SIZE = 512
DEFAULT_TILE_OVERLAP = 0.2


# ============================================================================
# DetectionTask
# ============================================================================


class DetectionTask:
    """Open-vocabulary instance detection via frozen GroundingDINO.

    Usage::

        task = DetectionTask(config, weights, device="cuda:0")
        result = task.run("/path/img.png", "vehicle . ship . airplane .",
                          score_threshold=0.35, nms_iou_threshold=0.5)
    """

    def __init__(
        self,
        config: Path,
        weights: Path,
        device: str = "cuda:0",
    ):
        self._model = GdinoModel(config, weights, device=device)
        self._config = config
        self._weights = weights
        self._device = device

    @property
    def model(self) -> GdinoModel:
        return self._model

    # ------------------------------------------------------------------
    # Single-sample inference
    # ------------------------------------------------------------------

    def run(
        self,
        image_path: str,
        instruction: str,
        sample_id: str = "",
        score_threshold: float = 0.35,
        nms_iou_threshold: Optional[float] = None,
        class_names: Optional[List[str]] = None,
        tiled: bool = False,
        tile_size: int = DEFAULT_TILE_SIZE,
        tile_overlap: float = DEFAULT_TILE_OVERLAP,
    ) -> DetectionOutput:
        """Run detection on a single image.

        Args:
            image_path: Path to the image file.
            instruction: Detection class prompt.
            sample_id: Optional sample identifier.
            score_threshold: Minimum score for keeping detections.
            nms_iou_threshold: If set, apply per-class NMS at this IoU.
            class_names: Optional explicit class name list.
            tiled: If True, use tiled (sliding-window) inference.
            tile_size: Tile size in pixels (used if tiled=True).
            tile_overlap: Overlap ratio between tiles (0.0–1.0).
        """
        t0 = time.perf_counter()

        if class_names and not instruction:
            instruction = DEFAULT_CLASS_PROMPT_SEPARATOR.join(class_names) + DEFAULT_CLASS_PROMPT_SEPARATOR

        try:
            img = Image.open(image_path)
            img_w, img_h = img.size
        except FileNotFoundError as e:
            return DetectionOutput(
                sample_id=sample_id, image_path=image_path,
                image_width=0, image_height=0,
                class_prompt=instruction, status="error",
                error=f"image_not_found: {e}",
            )

        # --- inference ---
        if tiled and (img_w > tile_size * 1.2 or img_h > tile_size * 1.2):
            raw_boxes, raw_scores, raw_labels, raw_phrases, tile_sources = _tiled_infer(
                self._model, image_path, instruction, tile_size, tile_overlap,
                score_threshold,
            )
            metrics_tile_info = {
                "mode": "tiled",
                "tile_size": tile_size,
                "tile_overlap": tile_overlap,
                "n_tiles": len(set(tile_sources)) if tile_sources else 0,
            }
        else:
            raw = self._model.infer(image_path, instruction, pred_score_thr=score_threshold)
            raw_boxes = raw.boxes_xyxy
            raw_scores = raw.scores
            raw_labels = raw.labels if raw.labels else [0] * len(raw_boxes)
            raw_phrases = raw.phrases if raw.phrases else [""] * len(raw_boxes)
            tile_sources = []
            metrics_tile_info = {"mode": "full_image"}

        elapsed = time.perf_counter() - t0
        n_raw = len(raw_boxes)

        # --- Postprocess ---
        boxes, scores, raw_label_ids, _tmp = apply_score_threshold(
            raw_boxes, raw_scores, raw_labels, raw_phrases, score_threshold,
        )
        n_before_nms = len(boxes)

        # Per-class NMS
        nms_suppressed: List[Dict] = []
        if nms_iou_threshold is not None and nms_iou_threshold < 1.0:
            nms_suppressed = _record_nms_suppression(
                boxes, scores, raw_label_ids, nms_iou_threshold,
            )
            boxes, scores, raw_label_ids, _tmp = apply_nms(
                boxes, scores, raw_label_ids, raw_phrases, nms_iou_threshold,
            )

        # Map labels
        class_names_parsed = parse_class_prompt(instruction)
        labels, phrases = map_label_ids(raw_label_ids, class_names_parsed)

        has_detections = len(boxes) > 0

        return DetectionOutput(
            sample_id=sample_id or Path(image_path).stem,
            image_path=image_path,
            image_width=img_w,
            image_height=img_h,
            class_prompt=instruction,
            status="success" if has_detections else "no_detection",
            boxes_xyxy=boxes,
            scores=scores,
            raw_label_ids=raw_label_ids,
            labels=labels,
            phrases=phrases,
            num_detections=len(boxes),
            metrics={
                "elapsed_seconds": round(elapsed, 4),
                "n_raw_boxes": n_raw,
                "n_after_threshold": n_before_nms,
                "n_after_nms": len(boxes),
                "nms_suppressed": nms_suppressed,
                "tile_info": metrics_tile_info,
                "tile_sources": tile_sources,
            },
        )

    # ------------------------------------------------------------------
    # Raw predictions output (pre-threshold, for offline diagnostics)
    # ------------------------------------------------------------------

    def run_raw(
        self,
        image_path: str,
        instruction: str,
        sample_id: str = "",
    ) -> Dict[str, Any]:
        """Run inference and return ALL raw predictions (no threshold/NMS).

        Args:
            image_path: Path to the image file.
            instruction: Detection class prompt.
            sample_id: Optional identifier.

        Returns:
            Dict with raw predictions suitable for JSONL.
        """
        raw = self._model.infer(image_path, instruction, pred_score_thr=0.0)

        raw_label_ids = raw.labels if raw.labels else [0] * len(raw.boxes_xyxy)
        class_names = parse_class_prompt(instruction)
        labels, phrases = map_label_ids(raw_label_ids, class_names)

        return {
            "sample_id": sample_id,
            "image_path": image_path,
            "class_prompt": instruction,
            "image_width": raw.image_width,
            "image_height": raw.image_height,
            "raw_boxes_xyxy": raw.boxes_xyxy,
            "raw_scores": raw.scores,
            "raw_label_ids": raw_label_ids,
            "raw_labels": labels,
            "raw_phrases": phrases,
            "raw_candidate_count": len(raw.boxes_xyxy),
        }

    def run_batch_raw(
        self,
        input_jsonl: Path,
        output_jsonl: Path,
        limit: int = 0,
    ) -> Dict[str, Any]:
        """Run raw detection on a JSONL file — save ALL candidates pre-threshold/NMS.

        Each output line has raw_boxes_xyxy, raw_scores, raw_label_ids, etc.
        """
        with input_jsonl.open("r", encoding="utf-8") as fh:
            samples = [json.loads(line) for line in fh if line.strip()]
        if limit > 0:
            samples = samples[:limit]

        output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        t_start = time.perf_counter()

        with output_jsonl.open("w", encoding="utf-8") as out_fh:
            for idx, sample in enumerate(samples, start=1):
                sample_id = sample["id"]
                from gdino_system.runtime.gdino_runtime import _resolve_image
                image_path = _resolve_image(input_jsonl.parent, sample["images"][0])
                instruction = sample["instruction"]

                raw_rec = self.run_raw(
                    image_path=str(image_path),
                    instruction=instruction,
                    sample_id=sample_id,
                )
                out_fh.write(json.dumps(raw_rec, ensure_ascii=False) + "\n")
                out_fh.flush()

                if idx % 10 == 0 or idx == len(samples):
                    logger.info("[%d/%d] raw predictions saved", idx, len(samples))

        elapsed = time.perf_counter() - t_start
        return {"total": len(samples), "elapsed_sec": round(elapsed, 1)}

    # ------------------------------------------------------------------
    # Batch API
    # ------------------------------------------------------------------

    def run_batch(
        self,
        input_jsonl: Path,
        output_jsonl: Path,
        score_threshold: float = 0.35,
        nms_iou_threshold: Optional[float] = None,
        limit: int = 0,
        resume: bool = False,
        vis_dir: Optional[Path] = None,
        tiled: bool = False,
        tile_size: int = DEFAULT_TILE_SIZE,
        tile_overlap: float = DEFAULT_TILE_OVERLAP,
    ) -> Dict[str, Any]:
        """Run detection on a JSONL file."""
        with input_jsonl.open("r", encoding="utf-8") as fh:
            samples = [json.loads(line) for line in fh if line.strip()]
        if limit > 0:
            samples = samples[:limit]

        completed_ids: Set[str] = set()
        output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        if resume and output_jsonl.exists():
            with output_jsonl.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        if rec.get("status") == "success":
                            completed_ids.add(rec.get("sample_id", ""))
                    except json.JSONDecodeError:
                        continue

        if vis_dir:
            vis_dir.mkdir(parents=True, exist_ok=True)

        t_start = time.perf_counter()
        processed = 0; skipped = 0; no_det = 0

        with output_jsonl.open("a" if resume else "w", encoding="utf-8") as out_fh:
            for idx, sample in enumerate(samples, start=1):
                sample_id = sample["id"]
                if sample_id in completed_ids:
                    skipped += 1
                    continue

                from gdino_system.runtime.gdino_runtime import _resolve_image
                image_path = _resolve_image(input_jsonl.parent, sample["images"][0])
                instruction = sample["instruction"]

                result = self.run(
                    image_path=str(image_path),
                    instruction=instruction,
                    sample_id=sample_id,
                    score_threshold=score_threshold,
                    nms_iou_threshold=nms_iou_threshold,
                    tiled=tiled,
                    tile_size=tile_size,
                    tile_overlap=tile_overlap,
                )

                if vis_dir and result.status == "success":
                    vis_path = vis_dir / f"{sample_id}_det_vis.png"
                    _draw_detection_vis(
                        image_path, result.boxes_xyxy, result.scores,
                        result.raw_label_ids, result.labels, str(vis_path),
                    )

                out_fh.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")
                out_fh.flush()
                processed += 1
                if result.status == "no_detection":
                    no_det += 1
                if processed % 10 == 0 or idx == len(samples):
                    logger.info("[%d/%d] processed=%d", idx, len(samples), processed)

        elapsed = time.perf_counter() - t_start
        summary = {
            "total": len(samples), "processed": processed, "skipped": skipped,
            "no_detection_count": no_det, "elapsed_sec": round(elapsed, 1),
        }
        logger.info("Detection batch complete: %s", summary)
        return summary


# ============================================================================
# Visualization
# ============================================================================


def _draw_detection_vis(
    image_path: str,
    boxes: List[List[float]],
    scores: List[float],
    raw_label_ids: List[int],
    labels: List[str],
    output_path: str,
) -> None:
    """Draw all detection boxes with class labels and scores."""
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)

    for i, (box, score, raw_lid, label) in enumerate(
        zip(boxes, scores, raw_label_ids, labels)
    ):
        color = _CLASS_COLORS[raw_lid % len(_CLASS_COLORS)]
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        if x2 <= x1: x2 = x1 + 1
        if y2 <= y1: y2 = y1 + 1

        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)

        label_text = f"{label}: {score:.2f}"
        label_y0 = max(0, y1 - 18); label_y1 = y1
        if label_y1 <= label_y0:
            label_y0 = y2; label_y1 = y2 + 18
        draw.rectangle([x1, label_y0, x1 + len(label_text) * 8, label_y1], fill=color)
        draw.text((x1 + 2, label_y0 + 2), label_text, fill=(255, 255, 255))

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


# ============================================================================
# Tiled inference
# ============================================================================


def _tiled_infer(
    model: GdinoModel,
    image_path: str,
    text: str,
    tile_size: int,
    overlap_ratio: float,
    score_threshold: float,
) -> Tuple[List, List, List, List, List]:
    """Tile-based inference: split image, infer each tile, merge results.

    Returns (boxes_xyxy, scores, labels, phrases, tile_sources).
    All boxes are in **full-image pixel xyxy**.
    """
    img = Image.open(image_path)
    img_w, img_h = img.size
    stride = int(tile_size * (1.0 - overlap_ratio))

    all_boxes: List[List[float]] = []
    all_scores: List[float] = []
    all_labels: List[int] = []
    all_phrases: List[str] = []
    tile_sources: List[int] = []

    tile_idx = 0

    for y0 in range(0, img_h, stride):
        for x0 in range(0, img_w, stride):
            x1 = min(x0 + tile_size, img_w)
            y1 = min(y0 + tile_size, img_h)
            if x1 - x0 < 32 or y1 - y0 < 32:
                continue

            tile = img.crop((x0, y0, x1, y1))
            # Save tile to temp file for mmdet inference
            tile_path = Path(f"/tmp/det_tile_{tile_idx}.png")
            tile.save(tile_path)

            raw = model.infer(str(tile_path), text, pred_score_thr=score_threshold)

            # Shift tile-local boxes to full-image coordinates; keep only
            # non-degenerate ones.  CRITICAL: filter ALL parallel arrays
            # (boxes/scores/labels/phrases/tile_sources) through the same
            # index mask, otherwise a skipped degenerate box silently
            # misaligns every following detection with the wrong score.
            kept: List[int] = []
            for bi, box in enumerate(raw.boxes_xyxy):
                bx1, by1, bx2, by2 = box
                full_box = [
                    max(0.0, min(float(img_w), bx1 + x0)),
                    max(0.0, min(float(img_h), by1 + y0)),
                    max(0.0, min(float(img_w), bx2 + x0)),
                    max(0.0, min(float(img_h), by2 + y0)),
                ]
                # Skip degenerate boxes
                if full_box[2] <= full_box[0] or full_box[3] <= full_box[1]:
                    continue
                kept.append(bi)
                all_boxes.append(full_box)

            n_raw = len(raw.boxes_xyxy)
            scores = raw.scores if raw.scores else [0.0] * n_raw
            labels = raw.labels if raw.labels else [0] * n_raw
            phrases = raw.phrases if raw.phrases else [""] * n_raw
            n_align = min(len(scores), len(labels), len(phrases), n_raw)
            for bi in kept:
                if bi >= n_align:
                    break  # defensive: never index past any parallel array
                all_scores.append(scores[bi])
                all_labels.append(labels[bi])
                all_phrases.append(phrases[bi])
                tile_sources.append(tile_idx)

            tile_path.unlink(missing_ok=True)
            tile_idx += 1

            if kept:
                logger.debug("Tile [%d,%d-%d,%d]: %d detections",
                             x0, y0, x1, y1, len(kept))

    return all_boxes, all_scores, all_labels, all_phrases, tile_sources


# ============================================================================
# NMS suppression logging
# ============================================================================


def _record_nms_suppression(
    boxes: List[List[float]],
    scores: List[float],
    labels: List[int],
    iou_threshold: float,
) -> List[Dict[str, Any]]:
    """Record which boxes would be suppressed by NMS (diagnostic)."""
    records: List[Dict] = []
    if iou_threshold >= 1.0 or len(boxes) < 2:
        return records

    # Group by label
    by_label: Dict[int, List[Tuple[int, List[float], float]]] = {}
    for i, (box, score, lbl) in enumerate(zip(boxes, scores, labels)):
        by_label.setdefault(int(lbl), []).append((i, box, score))

    suppressed = set()
    for lbl, items in by_label.items():
        items_sorted = sorted(items, key=lambda x: x[2], reverse=True)
        for a_idx in range(len(items_sorted)):
            orig_a, box_a, score_a = items_sorted[a_idx]
            if orig_a in suppressed:
                continue
            for b_idx in range(a_idx + 1, len(items_sorted)):
                orig_b, box_b, score_b = items_sorted[b_idx]
                if orig_b in suppressed:
                    continue
                iou = _compute_iou(box_a, box_b)
                if iou >= iou_threshold:
                    suppressed.add(orig_b)
                    records.append({
                        "kept_idx": orig_a, "suppressed_idx": orig_b,
                        "kept_score": round(score_a, 4),
                        "suppressed_score": round(score_b, 4),
                        "iou": round(iou, 4),
                        "label": lbl,
                    })
    return records


def _compute_iou(box_a: List[float], box_b: List[float]) -> float:
    xa = max(box_a[0], box_b[0]); ya = max(box_a[1], box_b[1])
    xb = min(box_a[2], box_b[2]); yb = min(box_a[3], box_b[3])
    iw = max(0.0, xb - xa); ih = max(0.0, yb - ya)
    inter = iw * ih
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0
