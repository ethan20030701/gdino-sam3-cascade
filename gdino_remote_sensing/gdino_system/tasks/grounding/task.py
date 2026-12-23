"""Grounding task — referring-expression box selection via GDINO.

Input:  image_path + referring expression ("the large vehicle in the corner")
Output: full set of candidate boxes + selected_index and selected_box_xyxy.

This module is the canonical entry point for grounding.  The segmentation
task's Stage 1 should delegate here rather than duplicating GDINO logic.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from gdino_system.runtime.gdino_runtime import GdinoModel
from gdino_system.tasks.grounding.postprocess import (
    compute_adjusted_scores,
    pick_final_box,
)
from gdino_system.tasks.grounding.schemas import GroundingOutput

logger = logging.getLogger(__name__)


class GroundingTask:
    """Referring-expression grounding via GDINO.

    Usage::

        task = GroundingTask(config, weights, device="cuda:0")
        result = task.run("/path/img.png", "the vehicle in the corner")
        print(result.selected_box_xyxy)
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
    # Single-sample API
    # ------------------------------------------------------------------

    def run(
        self,
        image_path: str,
        instruction: str,
        sample_id: str = "",
        pred_score_thr: float = 0.35,
        obj_cls: str = "",
    ) -> GroundingOutput:
        """Run grounding on a single image + referring expression.

        Args:
            image_path: Path to the image file.
            instruction: Referring expression text.
            sample_id: Optional identifier for the sample.
            pred_score_thr: Confidence threshold.

        Returns:
            GroundingOutput with all candidates and selected box.
        """
        t0 = time.perf_counter()

        try:
            raw = self._model.infer(image_path, instruction, pred_score_thr=pred_score_thr)
        except FileNotFoundError as e:
            return GroundingOutput(
                sample_id=sample_id,
                image_path=image_path,
                image_width=0,
                image_height=0,
                query=instruction,
                status="error",
                error=f"image_not_found: {e}",
            )
        except Exception as e:
            return GroundingOutput(
                sample_id=sample_id,
                image_path=image_path,
                image_width=0,
                image_height=0,
                query=instruction,
                status="error",
                error=str(e),
            )

        elapsed = time.perf_counter() - t0

        # Postprocess
        adjusted = compute_adjusted_scores(
            raw.boxes_xyxy, raw.scores, raw.phrases,
            raw.image_width, raw.image_height,
            instruction=instruction,
            obj_cls=obj_cls,
        )
        sel_idx, sel_box, sel_score = pick_final_box(raw.boxes_xyxy, adjusted)

        no_prediction = not raw.has_detections or sel_idx < 0

        return GroundingOutput(
            sample_id=sample_id or Path(image_path).stem,
            image_path=image_path,
            image_width=raw.image_width,
            image_height=raw.image_height,
            query=instruction,
            status="success" if not no_prediction else "no_prediction",
            boxes_xyxy=raw.boxes_xyxy,
            scores=raw.scores,
            phrases=raw.phrases,
            adjusted_scores=adjusted,
            selected_index=sel_idx,
            selected_box_xyxy=sel_box,
            selected_score=sel_score,
            no_prediction=no_prediction,
            metrics={"elapsed_seconds": round(elapsed, 4)},
        )

    # ------------------------------------------------------------------
    # Batch API (JSONL in → JSONL out)
    # ------------------------------------------------------------------

    def run_batch(
        self,
        input_jsonl: Path,
        output_jsonl: Path,
        pred_score_thr: float = 0.35,
        limit: int = 0,
        resume: bool = False,
    ) -> Dict[str, Any]:
        """Run grounding on a JSONL file of referring-expression samples.

        Writes one JSON line per sample to output_jsonl (append+flush).

        Args:
            input_jsonl: JSONL with {id, images, instruction} per line.
            output_jsonl: Where to write grounding results.
            pred_score_thr: Confidence threshold.
            limit: If > 0, only process first N non-skipped samples.
            resume: Skip sample_ids already in output_jsonl.

        Returns:
            Summary dict {total, processed, skipped, no_prediction_count, elapsed_sec}.
        """
        # --- load samples ---
        with input_jsonl.open("r", encoding="utf-8") as fh:
            samples = [json.loads(line) for line in fh if line.strip()]
        if limit > 0:
            samples = samples[:limit]

        # --- resume dedup ---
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
                        completed_ids.add(rec.get("sample_id", ""))
                    except json.JSONDecodeError:
                        continue
            logger.info("Resume: %d sample(s) already completed, will skip",
                         len(completed_ids))

        # --- inference loop ---
        t_start = time.perf_counter()
        no_pred = 0
        processed = 0
        skipped = 0

        with output_jsonl.open("a" if resume else "w", encoding="utf-8") as out_fh:
            for idx, sample in enumerate(samples, start=1):
                sample_id = sample["id"]
                if sample_id in completed_ids:
                    skipped += 1
                    continue

                from gdino_system.runtime.gdino_runtime import _resolve_image
                image_path = _resolve_image(input_jsonl.parent, sample["images"][0])
                instruction = sample["instruction"]
                obj_cls = (sample.get("metadata", {}) or {}).get("obj_cls", "")

                result = self.run(
                    image_path=str(image_path),
                    instruction=instruction,
                    sample_id=sample_id,
                    pred_score_thr=pred_score_thr,
                    obj_cls=obj_cls,
                )

                # Convert to backward-compatible JSONL format
                record = {
                    "sample_id": sample_id,
                    "image_path": result.image_path,
                    "image_width": result.image_width,
                    "image_height": result.image_height,
                    "query": result.query,
                    "boxes_xyxy": result.boxes_xyxy,
                    "scores": result.scores,
                    "phrases": result.phrases,
                    "selected_index": result.selected_index,
                    "no_prediction": result.no_prediction,
                }
                out_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                out_fh.flush()
                processed += 1

                if result.no_prediction:
                    no_pred += 1

                if processed % 10 == 0 or idx == len(samples):
                    elapsed = time.perf_counter() - t_start
                    rate = processed / max(elapsed, 0.1)
                    logger.info(
                        "[%d/%d] processed=%d skipped=%d rate=%.1f img/s",
                        idx, len(samples), processed, skipped, rate,
                    )

        elapsed = time.perf_counter() - t_start
        summary = {
            "total": len(samples),
            "processed": processed,
            "skipped": skipped,
            "no_prediction_count": no_pred,
            "elapsed_sec": round(elapsed, 1),
        }
        logger.info("Grounding batch complete: %s", summary)
        return summary


# ---------------------------------------------------------------------------
# Backward-compatible functional API (used by segmentation Stage 1)
# ---------------------------------------------------------------------------

def run_grounding(
    input_jsonl: Path,
    output_jsonl: Path,
    config: Path,
    weights: Path,
    pred_score_thr: float = 0.35,
    device: str = "cuda:0",
    limit: int = 0,
    resume: bool = False,
) -> Dict[str, Any]:
    """Backward-compatible wrapper — delegates to GroundingTask.run_batch."""
    task = GroundingTask(config, weights, device=device)
    return task.run_batch(
        input_jsonl=input_jsonl,
        output_jsonl=output_jsonl,
        pred_score_thr=pred_score_thr,
        limit=limit,
        resume=resume,
    )
