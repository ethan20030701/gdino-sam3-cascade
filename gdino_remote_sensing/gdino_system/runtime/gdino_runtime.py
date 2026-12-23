"""GDINO inference runtime — wraps mmdet DetInferencer for Grounding DINO.

Responsibilities (task-agnostic):
  1. Load config + checkpoint → DetInferencer (once per session).
  2. Run raw model inference on a single image + text prompt.
  3. Return structured raw predictions: boxes_xyxy (pixel), scores, labels, phrases.

The runtime does NOT perform:
  - pick_final_box / adjusted_score   → grounding/postprocess.py
  - detection NMS / threshold filtering → detection/postprocess.py
  - JSONL batch orchestration          → task modules
  - SAM3 / mask generation             → segmentation

Target environment:
    /home/tanlala/anaconda3/envs/rs_foundation_gdino_vrsbench/bin/python
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Raw inference result
# ---------------------------------------------------------------------------


class RawInferenceResult:
    """Container for a single raw GDINO inference.

    All boxes are **pixel xyxy** (absolute image coordinates).
    """

    __slots__ = (
        "image_path", "image_width", "image_height",
        "boxes_xyxy", "scores", "labels", "phrases",
    )

    def __init__(
        self,
        image_path: str,
        image_width: int,
        image_height: int,
        boxes_xyxy: List[List[float]],
        scores: List[float],
        labels: List[int],
        phrases: List[str],
    ):
        self.image_path = image_path
        self.image_width = image_width
        self.image_height = image_height
        self.boxes_xyxy = boxes_xyxy
        self.scores = scores
        self.labels = labels
        self.phrases = phrases

    @property
    def num_detections(self) -> int:
        return len(self.boxes_xyxy)

    @property
    def has_detections(self) -> bool:
        return self.num_detections > 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "image_path": self.image_path,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "boxes_xyxy": self.boxes_xyxy,
            "scores": self.scores,
            "labels": self.labels,
            "phrases": self.phrases,
        }


# ---------------------------------------------------------------------------
# GDINO Model (shared across all tasks)
# ---------------------------------------------------------------------------


class GdinoModel:
    """Thin wrapper around mmdet DetInferencer for Grounding DINO.

    Usage::

        model = GdinoModel(config, weights, device="cuda:0")
        result = model.infer("/path/img.png", "the vehicle in the corner",
                             pred_score_thr=0.35)
        print(result.boxes_xyxy, result.scores)
    """

    def __init__(
        self,
        config: Path,
        weights: Path,
        device: str = "cuda:0",
    ):
        import time
        from mmdet.apis import DetInferencer

        t0 = time.perf_counter()
        self._inferencer = DetInferencer(
            model=str(config),
            weights=str(weights),
            device=device,
        )
        self._config = config
        self._weights = weights
        self._device = device
        logger.info("GDINO model loaded in %.1f s", time.perf_counter() - t0)

    def infer(
        self,
        image_path: str,
        text: str,
        pred_score_thr: float = 0.35,
        tokens_positive: int = -1,
    ) -> RawInferenceResult:
        """Run raw Grounding DINO inference on one image + text prompt.

        Args:
            image_path: Absolute or relative path to the image file.
            text: Text prompt / referring expression / class prompt.
            pred_score_thr: Confidence threshold for keeping predictions.
            tokens_positive: -1 uses the default noun-phrase extraction.

        Returns:
            RawInferenceResult with pixel xyxy boxes.
        """
        # Get image dimensions
        img = Image.open(image_path)
        img_w, img_h = img.size

        # Inference
        mmdet_result = self._inferencer(
            image_path,
            texts=text,
            tokens_positive=tokens_positive,
            pred_score_thr=pred_score_thr,
            no_save_vis=True,
            no_save_pred=True,
        )

        # Extract predictions from mmdet output
        raw_pred = (
            mmdet_result.get("predictions", [{}])[0]
            if mmdet_result.get("predictions")
            else {}
        )
        bboxes, scores, phrases = _extract_predictions(raw_pred)

        # bboxes from mmdet are pixel xyxy
        boxes_xyxy = [list(map(float, b)) for b in bboxes]
        scores_list = [float(s) for s in scores]

        # labels: for DetDataSample labels are int class indices
        if hasattr(raw_pred, "pred_instances"):
            pi = raw_pred.pred_instances
            labels = pi.labels.tolist() if hasattr(pi, "labels") else []
        else:
            labels = []

        return RawInferenceResult(
            image_path=str(image_path),
            image_width=img_w,
            image_height=img_h,
            boxes_xyxy=boxes_xyxy,
            scores=scores_list,
            labels=labels,
            phrases=phrases[: len(boxes_xyxy)],
        )

    @property
    def config(self) -> Path:
        return self._config

    @property
    def weights(self) -> Path:
        return self._weights

    @property
    def device(self) -> str:
        return self._device


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _resolve_image(base_dir: Path, rel: str) -> Path:
    """Resolve image path: absolute stays absolute, relative resolves from base."""
    p = Path(rel)
    if p.is_absolute():
        return p
    resolved = base_dir / p
    if resolved.exists():
        return resolved
    return p


def _extract_predictions(pred: Any) -> Tuple[List, List[float], List[str]]:
    """Extract bboxes (pixel xyxy), scores, and labels from mmdet prediction."""
    if hasattr(pred, "pred_instances"):
        pi = pred.pred_instances
        bboxes = pi.bboxes.tolist() if hasattr(pi, "bboxes") else []
        scores = pi.scores.tolist() if hasattr(pi, "scores") else []
        labels = pi.labels.tolist() if hasattr(pi, "labels") else []
        phrase_list = [str(int(l)) for l in labels] if labels else []
        return bboxes, scores, phrase_list

    if isinstance(pred, dict):
        return (
            pred.get("bboxes", []),
            pred.get("scores", []),
            [str(l) for l in pred.get("labels", [])],
        )

    return [], [], []
