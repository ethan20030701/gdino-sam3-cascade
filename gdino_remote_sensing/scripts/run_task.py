#!/usr/bin/env python
"""Unified task runner — Grounding, Detection, and Segmentation via GDINO.

Usage:
    # Grounding — referring-expression → single best box
    python scripts/run_task.py --task grounding \\
        --input-jsonl splits/local_reproduction/segmentation_validation_100.jsonl \\
        --output-dir results/grounding_test \\
        --config configs/grounding_dino_swin-t_finetune_8xb4_20e_vrs.py \\
        --weights /path/to/best_coco_bbox_mAP_epoch_13.pth

    # Detection — class prompt → all instances (with optional NMS)
    python scripts/run_task.py --task detection \\
        --input-jsonl test_sets/second/grounding_only_20.jsonl \\
        --output-dir results/detection_test \\
        --config configs/grounding_dino_swin-t_finetune_8xb4_20e_vrs.py \\
        --weights /path/to/best_coco_bbox_mAP_epoch_13.pth \\
        --nms-iou-threshold 0.5

    # Segmentation — grounding → SAM3 mask (two-stage)
    python scripts/run_task.py --task segmentation \\
        --input-jsonl test_sets/second/grounding_only_20.jsonl \\
        --output-dir results/seg_test \\
        --config configs/grounding_dino_swin-t_finetune_8xb4_20e_vrs.py \\
        --weights /path/to/best_coco_bbox_mAP_epoch_13.pth \\
        --stage all

Environment:
    GDINO → /home/tanlala/anaconda3/envs/rs_foundation_gdino_vrsbench/bin/python
    SAM3  → /home/tanlala/anaconda3/envs/sam3/bin/python (subprocess)
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("run_task")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="GDINO Remote Sensing Task Runner")

    p.add_argument(
        "--task", choices=["grounding", "detection", "segmentation", "captioning", "vqa",
                           "change_detection", "change_caption"],
        default="segmentation",
        help="grounding=referring expression, detection=class prompt, "
             "segmentation=GDINO+SAM3, captioning=image description via Qwen2.5-VL, "
             "vqa=visual question answering, "
             "change_detection=two-image change judgment, "
             "change_caption=two-image change captioning"
    )

    # Common args
    p.add_argument("--input-jsonl", type=Path,
                   help="Input JSONL (required for batch modes)")
    p.add_argument("--config", type=Path,
                   help="Path to GDINO config .py file")
    p.add_argument("--weights", type=Path,
                   help="Path to GDINO checkpoint .pth file")
    p.add_argument("--pred-score-thr", type=float, default=0.35,
                   help="Confidence threshold (default 0.35)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--use-mmcv-fallback", action="store_true",
                   help="Use the pure-PyTorch MultiScaleDeformableAttention "
                        "fallback instead of the compiled mmcv CUDA extension. "
                        "Required on RTX 5060 / torch 2.10+cu128 where mmcv._ext "
                        "is unavailable.")
    p.add_argument("--limit", type=int, default=0,
                   help="Process first N samples (0=all)")
    p.add_argument("--output-dir", type=Path, required=True)

    # Detection-specific
    p.add_argument("--nms-iou-threshold", type=float, default=None,
                   help="Per-class NMS IoU threshold for detection (default: no NMS)")
    p.add_argument("--raw-output", action="store_true",
                   help="Detection: save raw predictions (pre-threshold/NMS) to raw_predictions.jsonl")
    p.add_argument("--tiled", action="store_true",
                   help="Detection: enable tiled (sliding-window) inference")
    p.add_argument("--tile-size", type=int, default=512,
                   help="Tile size for tiled inference (default: 512)")
    p.add_argument("--tile-overlap", type=float, default=0.2,
                   help="Tile overlap ratio for tiled inference (default: 0.2)")

    # Segmentation-specific
    p.add_argument(
        "--stage", choices=["grounding", "segment", "all"], default="all",
        help="segmentation: grounding=GDINO only, segment=SAM3 only, all=both"
    )
    p.add_argument("--grounding-jsonl", type=Path,
                   help="Input grounding_results.jsonl (for --task segmentation --stage segment)")

    # Resume
    p.add_argument("--resume", action="store_true",
                   help="Skip already-completed sample_ids")

    # Captioning-specific
    p.add_argument("--mode", choices=["detailed_caption", "region_caption"],
                   default="detailed_caption",
                   help="Captioning mode: detailed_caption=VRSBench 3-7 sentence "
                        "description, region_caption=per-box region caption (extension)")
    p.add_argument("--max-new-tokens", type=int, default=None,
                   help="Max new tokens for Qwen-VL generation (default: 256 for "
                        "detailed_caption, 128 for region_caption)")

    # Change detection / captioning specific
    p.add_argument("--lora-adapter-path", type=Path, default=None,
                   help="Path to LoRA adapter for change detection/captioning. "
                        "Defaults to paths.local.yaml")

    return p


def main() -> None:
    args = build_parser().parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    # torch 2.6+ defaults torch.load(weights_only=True); the teammate's
    # checkpoint needs weights_only=False. Apply before any model loading.
    from gdino_system._torch_compat import patch_torch_load
    patch_torch_load()

    # Enable the mmcv pure-PyTorch fallback BEFORE any mmcv/mmdet import.
    if args.use_mmcv_fallback:
        from gdino_system._mmcv_fallback import enable_fallback
        enable_fallback()
        logger.info("mmcv fallback enabled: "
                    "MultiScaleDeformableAttention -> pure PyTorch path")

    # ------------------------------------------------------------------
    # Grounding
    # ------------------------------------------------------------------
    if args.task == "grounding":
        _check_required(args, "input_jsonl", "config", "weights")
        logger.info("=== Grounding ===")

        from gdino_system.tasks.grounding.task import run_grounding

        summary = run_grounding(
            input_jsonl=args.input_jsonl,
            output_jsonl=out / "grounding_results.jsonl",
            config=args.config,
            weights=args.weights,
            pred_score_thr=args.pred_score_thr,
            limit=args.limit,
            resume=args.resume,
        )
        logger.info("Grounding summary: %s", summary)

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------
    elif args.task == "detection":
        _check_required(args, "input_jsonl", "config", "weights")
        logger.info("=== Detection ===")

        from gdino_system.tasks.detection.task import DetectionTask

        # Frozen config: pred_score_thr=0.25, nms_iou_threshold=0.5
        nms_thr = args.nms_iou_threshold if args.nms_iou_threshold is not None else 0.5
        vis_dir = out / "visualizations"

        task = DetectionTask(args.config, args.weights, device=args.device)
        summary = task.run_batch(
            input_jsonl=args.input_jsonl,
            output_jsonl=out / "detection_results.jsonl",
            score_threshold=0.25,
            nms_iou_threshold=nms_thr,
            limit=args.limit,
            resume=args.resume,
            vis_dir=vis_dir,
        )
        logger.info("Detection summary: %s", summary)

    # ------------------------------------------------------------------
    # Segmentation (two-stage: grounding → SAM3)
    # ------------------------------------------------------------------
    elif args.task == "segmentation":
        # Stage 1: Grounding
        if args.stage in ("grounding", "all"):
            _check_required(args, "input_jsonl", "config", "weights")
            logger.info("=== Segmentation — Stage 1: Grounding ===")
            grounding_jsonl = out / "grounding_results.jsonl"

            from gdino_system.tasks.grounding.task import run_grounding

            summary = run_grounding(
                input_jsonl=args.input_jsonl,
                output_jsonl=grounding_jsonl,
                config=args.config,
                weights=args.weights,
                pred_score_thr=args.pred_score_thr,
                device=args.device,
                limit=args.limit,
                resume=args.resume,
            )
            logger.info("Grounding summary: %s", summary)

        # Stage 2: SAM3
        if args.stage in ("segment", "all"):
            grounding_jsonl = args.grounding_jsonl or (out / "grounding_results.jsonl")
            if not grounding_jsonl.exists():
                raise FileNotFoundError(
                    f"Grounding results not found: {grounding_jsonl}. "
                    f"Run --stage grounding first."
                )
            logger.info("=== Segmentation — Stage 2: SAM3 ===")

            from gdino_system.tasks.segmentation.task import run_segment_stage

            summary = run_segment_stage(
                grounding_jsonl=grounding_jsonl,
                output_dir=out,
                limit=args.limit,
                resume=args.resume,
            )
            logger.info("Segmentation complete: %s", summary)


    # ------------------------------------------------------------------
    # Captioning (image description via Qwen2.5-VL)
    # ------------------------------------------------------------------
    elif args.task == "vqa":
        _check_required(args, "input_jsonl")
        logger.info("=== VQA ===")

        from gdino_system.tasks.vqa.task import VqaTask

        task = VqaTask()
        summary = task.run_batch(
            input_jsonl=args.input_jsonl,
            output_jsonl=out / "vqa_results.jsonl",
            limit=args.limit,
            resume=args.resume,
        )
        logger.info("VQA summary: %s", summary)

    elif args.task == "captioning":
        _check_required(args, "input_jsonl")
        logger.info("=== Captioning (%s mode) ===", args.mode)

        from gdino_system.tasks.captioning.task import CaptioningTask

        kwargs = {}
        if args.max_new_tokens is not None:
            kwargs["max_new_tokens"] = args.max_new_tokens

        task = CaptioningTask(**kwargs)
        summary = task.run_batch(
            input_jsonl=args.input_jsonl,
            output_jsonl=out / "captioning_results.jsonl",
            limit=args.limit,
            resume=args.resume,
            mode=args.mode,
        )
        logger.info("Captioning summary: %s", summary)

    # ------------------------------------------------------------------
    # Change Detection (two-image change judgment)
    # ------------------------------------------------------------------
    elif args.task == "change_detection":
        _check_required(args, "input_jsonl")
        logger.info("=== Change Detection (change_judgment mode) ===")

        from gdino_system.tasks.change_detection.task import ChangeDetectionTask

        kwargs = {}
        if args.lora_adapter_path is not None:
            kwargs["lora_adapter_path"] = args.lora_adapter_path
        if args.max_new_tokens is not None:
            kwargs["max_new_tokens"] = args.max_new_tokens

        task = ChangeDetectionTask(**kwargs)
        summary = task.run_batch(
            input_jsonl=args.input_jsonl,
            output_jsonl=out / "change_detection_results.jsonl",
            limit=args.limit,
            resume=args.resume,
        )
        logger.info("Change detection summary: %s", summary)

    # ------------------------------------------------------------------
    # Change Caption (two-image change captioning)
    # ------------------------------------------------------------------
    elif args.task == "change_caption":
        _check_required(args, "input_jsonl")
        logger.info("=== Change Caption (change_caption mode) ===")

        from gdino_system.tasks.change_caption.task import ChangeCaptionTask

        kwargs = {}
        if args.lora_adapter_path is not None:
            kwargs["lora_adapter_path"] = args.lora_adapter_path
        if args.max_new_tokens is not None:
            kwargs["max_new_tokens"] = args.max_new_tokens

        task = ChangeCaptionTask(**kwargs)
        summary = task.run_batch(
            input_jsonl=args.input_jsonl,
            output_jsonl=out / "change_caption_results.jsonl",
            limit=args.limit,
            resume=args.resume,
        )
        logger.info("Change caption summary: %s", summary)


def _check_required(args: argparse.Namespace, *names: str) -> None:
    missing = [n for n in names if getattr(args, n, None) is None]
    if missing:
        raise SystemExit(
            f"Missing args for --task {args.task}: {', '.join(missing)}"
        )


if __name__ == "__main__":
    main()