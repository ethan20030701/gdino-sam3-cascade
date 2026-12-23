#!/usr/bin/env python
"""SAM3 worker — runs in the SAM3 conda environment.

MUST be executed by: /home/tanlala/anaconda3/envs/sam3/bin/python

Communication protocol: JSON-lines over stdin/stdout.
  - stderr is for model logs ONLY.
  - stdout is for JSON responses ONLY (one per line).
  - Worker loads SAM3 once at startup, then processes requests in a loop.

Request format (one JSON object per line):
  {
    "action": "segment",
    "request_id": "abc123",
    "image": "/path/to/img.png",
    "box_cxcywh_norm": [0.5, 0.5, 0.3, 0.4],
    "output_mask": "/path/to/save/mask.png",
    "output_vis": "/path/to/save/vis.png"
  }

  {"action": "ping"}
  {"action": "quit"}

Response format (one JSON object per line):
  {
    "status": "success",
    "request_id": "...",
    "bbox_xyxy": [x1, y1, x2, y2],
    "sam3_box_cxcywh": [cx, cy, w, h],
    "mask_path": "...",
    "visualization_path": "...",
    "mask_score": 0.85,
    "mask_area": 12345,
    "error": null
  }

API reference (confirmed from actual SAM3 source):
  build_sam3_image_model(bpe_path, checkpoint_path, load_from_HF, device, eval_mode)
  Sam3Processor(model)
  processor.set_image(image) → state
  processor.add_geometric_prompt(box, label, state) → state with boxes, masks, scores
    - box: [cx, cy, w, h] normalized in [0,1]
    - label: True for positive box

Output boxes from _forward_grounding are in **pixel xyxy** format
(after denormalization in the processor).
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

# ---------------------------------------------------------------------------
# Configuration (paths match real SAM3 project)
# ---------------------------------------------------------------------------

# Resolve the SAM3 project root relative to this file (portable across
# machines); falls back to the original teammate path layout if moved.
#   <repo_root>/gdino_remote_sensing/gdino_system/workers/sam3_worker.py
#     -> <repo_root>/sam3
SAM3_PACKAGE_DIR = Path(__file__).resolve().parent.parent.parent.parent / "sam3"
_FALLBACK_ROOT = Path("/home/tanlala/workspace/sam3")
SAM3_PROJECT_ROOT = SAM3_PACKAGE_DIR if SAM3_PACKAGE_DIR.is_dir() else _FALLBACK_ROOT
SAM3_PYTHON_PKG = SAM3_PROJECT_ROOT / "sam3"

CHECKPOINT_PATH = SAM3_PROJECT_ROOT / "checkpoints" / "sam3.pt"
BPE_PATH = SAM3_PYTHON_PKG / "assets" / "bpe_simple_vocab_16e6.txt.gz"

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [SAM3-WORKER] %(levelname)s %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("sam3_worker")

# ---------------------------------------------------------------------------
# Model singleton
# ---------------------------------------------------------------------------

_MODEL = None
_PROCESSOR = None


def _load_model() -> None:
    """Load SAM3 model once (lazy, singleton)."""
    global _MODEL, _PROCESSOR
    if _PROCESSOR is not None:
        return

    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"SAM3 checkpoint not found: {CHECKPOINT_PATH}")
    if not BPE_PATH.is_file():
        raise FileNotFoundError(f"SAM3 BPE not found: {BPE_PATH}")
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU available")

    logger.info("Loading SAM3 from %s ...", CHECKPOINT_PATH)
    t0 = time.perf_counter()

    _MODEL = build_sam3_image_model(
        bpe_path=str(BPE_PATH),
        checkpoint_path=str(CHECKPOINT_PATH),
        load_from_HF=False,
        device="cuda",
        eval_mode=True,
    )
    _PROCESSOR = Sam3Processor(_MODEL, confidence_threshold=0.0)

    logger.info("SAM3 loaded in %.1f s", time.perf_counter() - t0)


# ---------------------------------------------------------------------------
# Core segmentation
# ---------------------------------------------------------------------------


def segment_image(
    image_path: str,
    box_cxcywh_norm: list,
    output_mask: str,
    output_vis: str,
) -> dict:
    """Run SAM3 geometric-prompt segmentation on one image.

    Args:
        image_path: Absolute path to input image.
        box_cxcywh_norm: [cx, cy, w, h] in [0, 1].
        output_mask: Where to save the binary mask PNG.
        output_vis: Where to save the visualization PNG.

    Returns:
        Dict with status, bbox_xyxy, mask_path, mask_score, mask_area, etc.
    """
    _load_model()

    image = Image.open(image_path).convert("RGB")
    img_w, img_h = image.size

    # --- SAM3 inference ---
    with torch.inference_mode():
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            state = _PROCESSOR.set_image(image)
            state = _PROCESSOR.add_geometric_prompt(
                box=list(box_cxcywh_norm),
                label=True,
                state=state,
            )

    # --- Extract outputs ---
    masks = state.get("masks")
    boxes = state.get("boxes")
    scores = state.get("scores")

    if masks is None or len(masks) == 0:
        return {
            "status": "success",
            "bbox_xyxy": [],
            "sam3_box_cxcywh": box_cxcywh_norm,
            "mask_path": None,
            "visualization_path": None,
            "mask_score": 0.0,
            "mask_area": 0,
            "error": None,
            "detail": "no_masks_produced",
        }

    # Normalize output formats
    masks_np = _to_numpy(masks)
    boxes_np = _to_numpy(boxes)
    scores_np = _to_numpy(scores).reshape(-1)

    # masks shape: (N, 1, H, W) → (N, H, W)
    if masks_np.ndim == 4 and masks_np.shape[1] == 1:
        masks_np = masks_np[:, 0, :, :]

    # --- Prompt-consistency-aware mask selection ---
    # SAM3 scores do NOT guarantee that the highest-score mask overlaps
    # with the geometric prompt box.  We rank candidates so that masks with
    # zero prompt-box intersection are never selected.
    prompt_x1 = max(0.0, (box_cxcywh_norm[0] - box_cxcywh_norm[2] / 2) * img_w)
    prompt_y1 = max(0.0, (box_cxcywh_norm[1] - box_cxcywh_norm[3] / 2) * img_h)
    prompt_x2 = min(float(img_w), (box_cxcywh_norm[0] + box_cxcywh_norm[2] / 2) * img_w)
    prompt_y2 = min(float(img_h), (box_cxcywh_norm[1] + box_cxcywh_norm[3] / 2) * img_h)
    expand = 0.1
    ex_w = (prompt_x2 - prompt_x1) * expand
    ex_h = (prompt_y2 - prompt_y1) * expand
    ex_x1 = max(0.0, prompt_x1 - ex_w)
    ex_y1 = max(0.0, prompt_y1 - ex_h)
    ex_x2 = min(float(img_w), prompt_x2 + ex_w)
    ex_y2 = min(float(img_h), prompt_y2 + ex_h)

    n_masks = len(masks_np)
    candidates = []
    for mi in range(n_masks):
        sam_s = float(scores_np[mi]) if mi < len(scores_np) else 0.0
        mbox = boxes_np[mi].tolist() if mi < len(boxes_np) else [0, 0, 0, 0]
        ix1 = max(prompt_x1, mbox[0]); iy1 = max(prompt_y1, mbox[1])
        ix2 = min(prompt_x2, mbox[2]); iy2 = min(prompt_y2, mbox[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        has_overlap = inter > 0.0
        mask_bin = masks_np[mi] > 0.5
        ys, xs = np.where(mask_bin)
        if len(xs) > 0:
            inside = ((xs >= ex_x1) & (xs < ex_x2) & (ys >= ex_y1) & (ys < ex_y2)).sum()
            inside_ratio = inside / max(1, len(xs))
        else:
            inside_ratio = 0.0
        final_score = sam_s + 0.1 * inside_ratio
        candidates.append((has_overlap, final_score, sam_s, inside_ratio, mi))
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)

    best_has_overlap, best_final, best_sam, best_inside, best_idx = candidates[0]

    if not best_has_overlap:
        logger.warning(
            "mask_prompt_mismatch: all %d masks have zero intersection with prompt box "
            "(cxcywh=[%.4f,%.4f,%.4f,%.4f], img=%dx%d). Returning empty.",
            n_masks, box_cxcywh_norm[0], box_cxcywh_norm[1],
            box_cxcywh_norm[2], box_cxcywh_norm[3], img_w, img_h,
        )
        return {
            "status": "success",
            "bbox_xyxy": [],
            "sam3_box_cxcywh": box_cxcywh_norm,
            "mask_path": None, "visualization_path": None,
            "mask_score": 0.0, "mask_area": 0, "error": None,
            "detail": "mask_prompt_mismatch",
        }

    best_mask = masks_np[best_idx] > 0.5
    best_box = boxes_np[best_idx].tolist()
    best_score = float(scores_np[best_idx]) if len(scores_np) > best_idx else 0.0
    mask_area = int(best_mask.sum())

    if mask_area == 0:
        # All-False mask: do NOT save a black PNG (downstream analyzers
        # crash on empty masks); report empty and leave mask_path=None.
        logger.warning(
            "empty mask (all-False) for prompt box (cxcywh=[%.4f,%.4f,%.4f,%.4f], "
            "img=%dx%d). Returning empty.",
            box_cxcywh_norm[0], box_cxcywh_norm[1], box_cxcywh_norm[2],
            box_cxcywh_norm[3], img_w, img_h,
        )
        return {
            "status": "success",
            "bbox_xyxy": [round(v, 2) for v in best_box],
            "sam3_box_cxcywh": [round(v, 6) for v in box_cxcywh_norm],
            "mask_path": None, "visualization_path": None,
            "mask_score": round(best_score, 4), "mask_area": 0,
            "error": None, "detail": "empty_mask",
        }

    # --- Save mask ---
    Path(output_mask).parent.mkdir(parents=True, exist_ok=True)
    mask_img = Image.fromarray((best_mask.astype(np.uint8) * 255))
    mask_img.save(output_mask)

    # --- Save visualization ---
    _draw_visualization(image_path, best_mask, best_box, best_score, output_vis)

    return {
        "status": "success",
        "bbox_xyxy": [round(v, 2) for v in best_box],
        "sam3_box_cxcywh": [round(v, 6) for v in box_cxcywh_norm],
        "mask_path": output_mask,
        "visualization_path": output_vis,
        "mask_score": round(best_score, 4),
        "mask_area": mask_area,
        "error": None,
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _to_numpy(x):
    """Convert torch tensor to numpy (float32)."""
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu()
        if x.is_floating_point():
            x = x.float()
        return x.numpy()
    return np.asarray(x)


def _draw_visualization(
    image_path: str,
    mask: np.ndarray,
    box_xyxy: list,
    score: float,
    output_path: str,
) -> None:
    """Draw mask overlay + red bounding box on image."""
    image = Image.open(image_path).convert("RGB")
    img_np = np.array(image).astype(np.float32)

    # Mask overlay (greenish)
    if mask.any():
        overlay = img_np.copy()
        color = np.array([0.0, 200.0, 0.0], dtype=np.float32)
        alpha = 0.4
        overlay[mask] = overlay[mask] * (1 - alpha) + color * alpha
        img_np = overlay

    result = Image.fromarray(np.clip(img_np, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(result)

    # Red bounding box
    if len(box_xyxy) == 4:
        x1, y1, x2, y2 = [int(round(v)) for v in box_xyxy]
        # Ensure minimum box dimensions for drawing
        if x2 <= x1:
            x2 = x1 + 1
        if y2 <= y1:
            y2 = y1 + 1
        draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=3)
        # Score label — draw below box if insufficient room above
        label = f"{score:.2f}"
        label_y0 = max(0, y1 - 20)
        label_y1 = y1
        if label_y1 <= label_y0:
            label_y0 = y2
            label_y1 = y2 + 20
        draw.rectangle([x1, label_y0, x1 + 80, label_y1], fill=(255, 0, 0))
        draw.text((x1 + 3, label_y0 + 2), label, fill=(255, 255, 255))

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    result.save(output_path)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------


def main_loop() -> None:
    """Read JSON requests from stdin, output JSON responses to stdout.

    The model is loaded on the first "segment" request.
    """
    logger.info("SAM3 worker started, waiting for requests...")

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        try:
            request = json.loads(line)
        except json.JSONDecodeError as exc:
            _respond({"status": "error", "error": f"Invalid JSON: {exc}"})
            continue

        action = request.get("action", "")
        _rid = request.get("request_id", "")

        if action == "ping":
            _respond({"status": "ok", "request_id": _rid})

        elif action == "quit":
            _respond({"status": "bye", "request_id": _rid})
            break

        elif action == "segment":
            try:
                result = segment_image(
                    image_path=request["image"],
                    box_cxcywh_norm=request["box_cxcywh_norm"],
                    output_mask=request.get(
                        "output_mask", f"/tmp/sam3_{_rid or 'anon'}_mask.png"),
                    output_vis=request.get(
                        "output_vis", f"/tmp/sam3_{_rid or 'anon'}_vis.png"),
                )
                result["request_id"] = _rid
                _respond(result)
            except Exception as exc:
                logger.exception("segment failed: %s", exc)
                _respond({
                    "status": "error",
                    "request_id": _rid,
                    "error": str(exc),
                })

        else:
            _respond({"status": "error", "request_id": _rid,
                      "error": f"Unknown action: {action}"})


def _respond(data: dict) -> None:
    """Write one JSON response to stdout (the protocol channel)."""
    sys.stdout.write(json.dumps(data, ensure_ascii=False) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main_loop()
