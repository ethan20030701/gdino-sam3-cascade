"""Segmentation task — GDINO grounding → SAM3 mask generation.

Pipeline (two-stage serial):
  Stage 1: GroundingTask  →  selected_box_xyxy
  Stage 2: SAM3 adapter  →  mask + visualization

This module delegates Stage 1 to ``gdino_system.tasks.grounding``.
It does NOT duplicate GDINO inference or box-selection logic.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Set

from gdino_system.tasks.segmentation.box_adapter import xyxy_absolute_to_cxcywh_normalized

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Stage 1 — delegates to GroundingTask
# ---------------------------------------------------------------------------


def run_grounding_stage(
    input_jsonl: Path,
    output_jsonl: Path,
    config: Path,
    weights: Path,
    pred_score_thr: float = 0.35,
    device: str = "cuda:0",
    limit: int = 0,
    resume: bool = False,
) -> Dict[str, Any]:
    """Stage 1: GDINO grounding via GroundingTask.

    Writes grounding_results.jsonl (backward-compatible format).
    """
    from gdino_system.tasks.grounding.task import run_grounding

    return run_grounding(
        input_jsonl=input_jsonl,
        output_jsonl=output_jsonl,
        config=config,
        weights=weights,
        pred_score_thr=pred_score_thr,
        device=device,
        limit=limit,
        resume=resume,
    )


# ---------------------------------------------------------------------------
# Stage 2 — SAM3 mask generation
# ---------------------------------------------------------------------------


def run_segment_stage(
    grounding_jsonl: Path,
    output_dir: Path,
    limit: int = 0,
    resume: bool = False,
) -> Dict[str, Any]:
    """Stage 2: Read grounding JSONL, run SAM3 on each sample's selected box.

    The grounding JSONL must contain ``selected_index`` and ``boxes_xyxy``
    fields (as produced by GroundingTask.run_batch / run_grounding_stage).

    Writes:
      - segmentation_results.jsonl  (one line per sample, append+flush)
      - errors.jsonl                (one line per failed sample)
      - summary.json                (aggregate stats)
    """
    from gdino_system.adapters.sam3_adapter import SAM3Adapter

    with open(grounding_jsonl) as f:
        records = [json.loads(line) for line in f if line.strip()]

    # Resume: collect completed sample_ids (only status=success)
    completed_ids: Set[str] = set()
    masks_dir = output_dir / "masks"
    vis_dir = output_dir / "visualizations"
    masks_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    results_path = output_dir / "segmentation_results.jsonl"
    errors_path = output_dir / "errors.jsonl"
    summary_path = output_dir / "summary.json"

    if resume and results_path.exists():
        with results_path.open("r", encoding="utf-8") as fh:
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
        logger.info("Resume: %d sample(s) already completed (status=success), will skip",
                     len(completed_ids))

    results_fh = results_path.open("a" if resume else "w", encoding="utf-8")
    errors_fh = errors_path.open("a" if resume else "w", encoding="utf-8")

    adapter = SAM3Adapter()
    adapter.start()

    t_start = time.perf_counter()
    n_success = 0
    n_error = 0
    n_skipped = 0
    n_no_pred = 0
    processed = 0

    try:
        for idx, rec in enumerate(records, start=1):
            sample_id = rec["sample_id"]

            if sample_id in completed_ids:
                n_skipped += 1
                continue

            if limit > 0 and processed >= limit:
                break

            if rec.get("no_prediction", False) or rec.get("selected_index", -1) < 0:
                n_no_pred += 1
                results_fh.write(json.dumps({
                    "sample_id": sample_id, "status": "skipped",
                    "reason": "no_grounding_prediction",
                }, ensure_ascii=False) + "\n")
                results_fh.flush()
                continue

            image_path = Path(rec["image_path"])
            img_w = rec["image_width"]
            img_h = rec["image_height"]

            sel_idx = rec["selected_index"]
            box_xyxy = rec["boxes_xyxy"][sel_idx]
            gdino_score = rec["scores"][sel_idx]

            try:
                box_cxcywh = xyxy_absolute_to_cxcywh_normalized(
                    tuple(box_xyxy), img_w, img_h
                )
            except ValueError as exc:
                n_error += 1
                errors_fh.write(json.dumps({
                    "sample_id": sample_id, "status": "error",
                    "stage": "box_conversion", "error": str(exc),
                }, ensure_ascii=False) + "\n")
                errors_fh.flush()
                results_fh.write(json.dumps({
                    "sample_id": sample_id, "status": "error",
                    "reason": f"box_conversion_failed: {exc}",
                }, ensure_ascii=False) + "\n")
                results_fh.flush()
                continue

            mask_path = str(masks_dir / f"{sample_id}_mask.png")
            vis_path = str(vis_dir / f"{sample_id}_vis.png")

            try:
                seg_result = adapter.segment(
                    image=image_path,
                    box_cxcywh_norm=list(box_cxcywh),
                    output_mask=Path(mask_path),
                    output_vis=Path(vis_path),
                    request_id=sample_id,
                )
            except Exception as exc:
                n_error += 1
                errors_fh.write(json.dumps({
                    "sample_id": sample_id, "status": "error",
                    "stage": "sam3_segment", "error": str(exc),
                }, ensure_ascii=False) + "\n")
                errors_fh.flush()
                results_fh.write(json.dumps({
                    "sample_id": sample_id, "status": "error",
                    "reason": f"sam3_segment_failed: {exc}",
                }, ensure_ascii=False) + "\n")
                results_fh.flush()
                continue

            seg_result["sample_id"] = sample_id
            seg_result["grounding_box_xyxy"] = box_xyxy
            seg_result["gdino_score"] = gdino_score
            seg_result["sam3_box_cxcywh"] = list(box_cxcywh)

            results_fh.write(json.dumps(seg_result, ensure_ascii=False) + "\n")
            results_fh.flush()

            if seg_result.get("status") == "success":
                n_success += 1
            else:
                n_error += 1

            processed += 1

            if processed % 10 == 0:
                elapsed = time.perf_counter() - t_start
                logger.info("[%d/%d] processed=%d success=%d error=%d",
                             idx, len(records), processed, n_success, n_error)
    finally:
        adapter.stop()
        results_fh.close()
        errors_fh.close()

    elapsed = time.perf_counter() - t_start

    summary = {
        "total_grounding_samples": len(records),
        "processed": processed,
        "skipped": n_skipped,
        "success": n_success,
        "error": n_error,
        "no_prediction": n_no_pred,
        "elapsed_sec": round(elapsed, 1),
    }

    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    logger.info("Segmentation complete: %s", summary)

    return summary
