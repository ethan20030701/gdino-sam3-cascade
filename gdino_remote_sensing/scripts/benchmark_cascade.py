#!/usr/bin/env python
"""30-sample Grounding -> Segmentation cascade benchmark (fallback env).

Chain: VRSBench referring sample -> GDINO box -> SAM3 worker (persistent
subprocess, JSON-lines) -> mask -> geometric analysis vs GDINO box and GT box.

Statuses per sample (never swallowed):
  OK             both stages succeeded
  NO_GROUNDING   GDINO produced no prediction; SAM3 skipped
  SAM3_NO_MASK   worker ran but produced no usable mask (no_masks / prompt_mismatch)
  SAM3_ERROR     worker errored or timed out

Records VRAM checkpoints at samples 1/5/10/20/30 via nvidia-smi (total across
both processes) plus GDINO-side torch allocator stats.

Usage (GDINO venv):
    python scripts/benchmark_cascade.py [--num 30]
Output:
    /home/asus/bench_segmentation_cascade.json
    /home/asus/cascade_masks/*  (mask + vis per sample)
    /home/asus/cascade_masks/worker_stderr.log
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import zipfile
from pathlib import Path

# --- env: HF cache (BERT), same as benchmark_referring.py ---
_HF = "/mnt/c/Users/asus/Desktop/gdino_remote_sensing_baseline/huggingface_cache"
os.environ.setdefault("HF_HUB_CACHE", _HF)
os.environ.setdefault("TRANSFORMERS_CACHE", _HF)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

_PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ))

from gdino_system._torch_compat import patch_torch_load  # noqa: E402
from gdino_system._mmcv_fallback import enable_fallback  # noqa: E402

patch_torch_load()
enable_fallback()

import nltk  # noqa: E402
nltk.download = lambda *a, **k: True

from gdino_system.tasks.grounding.task import GroundingTask  # noqa: E402
from gdino_system.adapters.sam3_worker_client import Sam3WorkerClient  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

VRSBENCH = Path("/mnt/c/Users/asus/Desktop/datasets/VRSBench")
SAM3_PY = "/home/asus/venvs/sam3/bin/python"
SAM3_WORKER = str(_PROJ / "gdino_system" / "workers" / "sam3_worker.py")
OUT_JSON = Path("/home/asus/bench_segmentation_cascade.json")
MASK_DIR = Path("/home/asus/cascade_masks")
VRAM_PROBES = {1, 5, 10, 20, 30}


def decode_gt(obj_corner, w: int, h: int):
    xs = obj_corner[0::2]
    ys = obj_corner[1::2]
    return [min(xs) * w, min(ys) * h, max(xs) * w, max(ys) * h]


def iou(a, b) -> float:
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = (a[2] - a[0]) * (a[3] - a[1])
    bb = (b[2] - b[0]) * (b[3] - b[1])
    union = aa + bb - inter
    return inter / union if union > 0 else 0.0


def gpu_total_mib() -> int:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip().splitlines()[0]
        return int(out)
    except Exception:
        return -1


def analyze_mask(mask_path: str, gdino_box, gt_box):
    """Geometric analysis of the saved binary mask (no VLM judging)."""
    m = np.array(Image.open(mask_path).convert("L")) > 127
    area = int(m.sum())
    ys, xs = np.where(m)
    if len(xs) == 0:
        return {"mask_area_px": 0, "mask_bbox": None,
                "mask_vs_gdino_iou": 0.0, "mask_vs_gt_iou": 0.0,
                "mask_inside_gdino_ratio": 0.0}
    mb = [float(xs.min()), float(ys.min()), float(xs.max()) + 1.0, float(ys.max()) + 1.0]
    # fraction of mask pixels inside the GDINO box
    gx1, gy1, gx2, gy2 = gdino_box
    inside = int(((xs >= gx1) & (xs < gx2) & (ys >= gy1) & (ys < gy2)).sum())
    return {
        "mask_area_px": area,
        "mask_bbox": [round(v, 1) for v in mb],
        "mask_vs_gdino_iou": round(iou(mb, gdino_box), 4),
        "mask_vs_gt_iou": round(iou(mb, gt_box), 4) if gt_box else None,
        "mask_inside_gdino_ratio": round(inside / max(1, area), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num", type=int, default=30)
    ap.add_argument("--jsonl", type=Path,
                    default=VRSBENCH / "VRSBench_EVAL_referring.json")
    ap.add_argument("--config", type=Path,
                    default=_PROJ / "configs/grounding_dino_swin-t_finetune_8xb4_20e_vrs.py")
    ap.add_argument("--weights", type=Path,
                    default=_PROJ / "weights/best_coco_bbox_mAP_epoch_13.pth")
    args = ap.parse_args()

    MASK_DIR.mkdir(parents=True, exist_ok=True)
    samples = json.load(open(args.jsonl))[: args.num]

    print("[cascade] loading GDINO task ...")
    task = GroundingTask(args.config, args.weights, device="cuda:0")

    zips = {}
    for name in ("Images_val", "Images_train"):
        p = VRSBENCH / (name + ".zip")
        if p.exists():
            zips[name] = zipfile.ZipFile(p)
    img_dir = Path("/home/asus/vrs_bench_imgs")
    img_dir.mkdir(exist_ok=True)

    print("[cascade] starting SAM3 worker subprocess ...")
    worker = Sam3WorkerClient(
        SAM3_PY, SAM3_WORKER,
        stderr_path=MASK_DIR / "worker_stderr.log",
        timeout_s=180.0,
    )
    worker.start()

    results = []
    vram_probes = {}

    try:
        for idx, s in enumerate(samples, start=1):
            image_id = s["image_id"]
            rec = {
                "idx": idx,
                "image_id": image_id,
                "question": s["question"],
                "obj_cls": s["obj_cls"],
            }

            # image (cached from benchmark run)
            img_path = img_dir / image_id
            if not img_path.exists():
                for name, z in zips.items():
                    key = f"{name}/{image_id}"
                    if key in z.namelist():
                        img_path.write_bytes(z.read(key))
                        break
            if not img_path.exists():
                rec.update({"status": "IMAGE_NOT_FOUND"})
                results.append(rec)
                continue

            # ---- stage 1: GDINO ----
            t0 = time.perf_counter()
            g = task.run(str(img_path), s["question"], obj_cls=s["obj_cls"])
            t_gdino = time.perf_counter() - t0
            w_img, h_img = g.image_width, g.image_height
            gt = decode_gt(s["obj_corner"], w_img, h_img)
            sel_box, sel_score = g.selected_box_xyxy, g.selected_score
            rec.update({
                "gdino_selected_box": [round(v, 2) for v in sel_box] if sel_box else None,
                "gdino_selected_score": round(sel_score, 4),
                "gdino_status": g.status,
                "gdino_iou_vs_gt": round(iou(sel_box, gt), 4) if sel_box else 0.0,
                "gt_box": [round(v, 1) for v in gt],
                "t_gdino_s": round(t_gdino, 3),
            })

            if not sel_box:
                rec.update({"status": "NO_GROUNDING",
                            "reason": f"gdino status={g.status}, no selected box"})
                results.append(rec)
                print(f"[{idx}/30] {image_id}  NO_GROUNDING (skip SAM3)")
                continue

            # ---- stage 2: SAM3 ----
            x1, y1, x2, y2 = sel_box
            cxcywh = [(x1 + x2) / 2 / w_img, (y1 + y2) / 2 / h_img,
                      (x2 - x1) / w_img, (y2 - y1) / h_img]
            tag = f"{idx:02d}"
            req = {
                "action": "segment",
                "request_id": f"casc-{tag}",
                "image": str(img_path),
                "box_cxcywh_norm": [round(v, 6) for v in cxcywh],
                "output_mask": str(MASK_DIR / f"{tag}_{image_id}.mask.png"),
                "output_vis": str(MASK_DIR / f"{tag}_{image_id}.vis.png"),
            }
            t1 = time.perf_counter()
            resp = worker.request(req, timeout_s=180.0)
            t_sam3 = time.perf_counter() - t1
            rec["t_sam3_s"] = round(t_sam3, 3)

            if resp is None:
                rec.update({"status": "SAM3_ERROR",
                            "reason": "worker failed after restarts (timeout/crash)"})
            elif resp.get("status") != "success":
                rec.update({"status": "SAM3_ERROR",
                            "reason": f"worker status={resp.get('status')} err={resp.get('error')}"})
            elif not resp.get("mask_path"):
                rec.update({"status": "SAM3_NO_MASK",
                            "reason": f"detail={resp.get('detail', 'no mask path')}"})
            else:
                rec.update({
                    "status": "OK",
                    "sam3_mask_score": resp.get("mask_score"),
                    "sam3_bbox_xyxy": resp.get("bbox_xyxy"),
                    "sam3_mask_path": resp.get("mask_path"),
                })
                rec.update(analyze_mask(resp["mask_path"], sel_box, gt))

            if idx in VRAM_PROBES:
                vram_probes[str(idx)] = {
                    "gpu_total_mib": gpu_total_mib(),
                    "gdino_torch_allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
                    "gdino_torch_reserved_gb": round(torch.cuda.memory_reserved() / 1e9, 2),
                }

            st = rec["status"]
            extra = (f"mask@gtIoU={rec.get('mask_vs_gt_iou')}"
                     if st == "OK" else rec.get("reason", ""))
            print(f"[{idx}/30] {image_id}  {st}  gdIoU={rec['gdino_iou_vs_gt']:.3f}  "
                  f"t={t_gdino:.2f}+{t_sam3:.2f}s  {extra}")
            results.append(rec)
    finally:
        # Always shut the worker down, even if GDINO/inference crashes
        # mid-run, so no orphan process keeps ~3.3 GB VRAM.
        worker.close()

    # ---- summary ----
    by_status = {}
    for r in results:
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
    ok = [r for r in results if r["status"] == "OK"]
    gt_ious = [r["mask_vs_gt_iou"] for r in ok if r.get("mask_vs_gt_iou") is not None]
    g_ious = [r["gdino_iou_vs_gt"] for r in results if r.get("gdino_iou_vs_gt") is not None]
    t_tot = [r["t_gdino_s"] + r.get("t_sam3_s", 0.0) for r in results
             if r.get("t_gdino_s") is not None]

    summary = {
        "num_samples": len(results),
        "status_counts": by_status,
        "mask_bbox_vs_gt": {
            "mean_iou": round(statistics.mean(gt_ious), 4) if gt_ious else None,
            "median_iou": round(statistics.median(gt_ious), 4) if gt_ious else None,
            "recall@0.50": round(sum(v >= 0.5 for v in gt_ious) / len(gt_ious), 4) if gt_ious else None,
            "recall@0.75": round(sum(v >= 0.75 for v in gt_ious) / len(gt_ious), 4) if gt_ious else None,
        },
        "grounding_iou_vs_gt": {
            "mean_iou": round(statistics.mean(g_ious), 4) if g_ious else None,
        },
        "mean_total_latency_s": round(statistics.mean(t_tot), 3) if t_tot else None,
        "vram_probes_mib": vram_probes,
        "gdino_peak_torch_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }

    OUT_JSON.write_text(
        json.dumps({"summary": summary, "samples": results}, indent=2, ensure_ascii=False),
        encoding="utf-8")

    print("\n===== CASCADE SUMMARY =====")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nper-sample results: {OUT_JSON}")
    print(f"masks/visualizations: {MASK_DIR}")


if __name__ == "__main__":
    main()
