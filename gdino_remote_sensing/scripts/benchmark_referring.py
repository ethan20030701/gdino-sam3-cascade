#!/usr/bin/env python
"""Benchmark GDINO referring-expression grounding on VRSBench (fallback env).

Runs the first N samples of VRSBench_EVAL_referring.json, computes top-1 IoU
vs ground truth, plus latency / GPU memory metrics. Verifies the pure-PyTorch
MSDA fallback reproduces correct results, not merely "runs".

Usage:
    python scripts/benchmark_referring.py --num 30 \
        --jsonl /mnt/c/Users/asus/Desktop/datasets/VRSBench/VRSBench_EVAL_referring.json \
        --output /tmp/bench_referring.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import zipfile
from pathlib import Path

# --- env: HF cache (BERT) ---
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

# nltk.download() is SSRF-blocked on this box; the data is already in
# ~/nltk_data, so silence the per-call download attempt.
import nltk  # noqa: E402
nltk.download = lambda *a, **k: True

from gdino_system.tasks.grounding.task import GroundingTask  # noqa: E402
import torch  # noqa: E402

VRSBENCH = Path("/mnt/c/Users/asus/Desktop/datasets/VRSBench")


def decode_gt(obj_corner, w: int, h: int):
    """Decode VRSBench obj_corner (4 normalized corners) to pixel xyxy bbox."""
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


def _open_zips():
    zips = {}
    for name in ("Images_val", "Images_train"):
        p = VRSBENCH / (name + ".zip")
        if p.exists():
            zips[name] = zipfile.ZipFile(p)
    return zips


def _extract_image(zips, image_id: str, out_dir: Path) -> Path:
    """Extract one image from val (then train) zip; return local path or None."""
    for name, z in zips.items():
        key = f"{name}/{image_id}"
        if key in z.namelist():
            dst = out_dir / image_id
            if not dst.exists():
                dst.write_bytes(z.read(key))
            return dst
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num", type=int, default=30)
    ap.add_argument("--jsonl", type=Path,
                    default=VRSBENCH / "VRSBench_EVAL_referring.json")
    ap.add_argument("--config", type=Path,
                    default=_PROJ / "configs/grounding_dino_swin-t_finetune_8xb4_20e_vrs.py")
    ap.add_argument("--weights", type=Path,
                    default=_PROJ / "weights/best_coco_bbox_mAP_epoch_13.pth")
    ap.add_argument("--output", type=Path, default=Path("/home/asus/bench_referring.json"))
    args = ap.parse_args()

    data = json.load(open(args.jsonl))
    samples = data[: args.num]

    task = GroundingTask(args.config, args.weights, device="cuda:0")
    zips = _open_zips()
    img_dir = Path("/home/asus/vrs_bench_imgs")
    img_dir.mkdir(exist_ok=True)

    per_sample = []
    latencies = []
    ious = []

    for idx, s in enumerate(samples):
        image_id = s["image_id"]
        img_path = _extract_image(zips, image_id, img_dir)
        if img_path is None:
            print(f"[{idx + 1}/{len(samples)}] {image_id} IMAGE NOT FOUND, skip")
            continue

        t0 = time.perf_counter()
        result = task.run(str(img_path), s["question"], obj_cls=s["obj_cls"])
        dt = time.perf_counter() - t0
        if idx >= 1:  # skip the first call (CUDA warmup) from latency stats
            latencies.append(dt)

        sel_box = result.selected_box_xyxy
        sel_score = result.selected_score
        gt = decode_gt(s["obj_corner"], result.image_width, result.image_height)
        v = iou(sel_box, gt) if sel_box else 0.0
        ious.append(v)

        per_sample.append({
            "image_id": image_id,
            "question": s["question"],
            "obj_cls": s["obj_cls"],
            "selected_box": sel_box,
            "selected_score": sel_score,
            "status": result.status,
            "gt_box": gt,
            "iou": v,
            "latency_s": round(dt, 3),
        })
        print(f"[{idx + 1}/{len(samples)}] {image_id}  sel_IoU={v:.3f}  "
              f"score={sel_score:.3f}  dt={dt:.2f}s")

    # ---- metrics ----
    n = len(ious)
    mean_iou = statistics.mean(ious) if ious else 0.0
    med_iou = statistics.median(ious) if ious else 0.0
    recall_50 = sum(1 for v in ious if v >= 0.50) / n if n else 0.0
    recall_75 = sum(1 for v in ious if v >= 0.75) / n if n else 0.0

    lat = sorted(latencies)
    def pct(p):
        if not lat:
            return 0.0
        k = max(0, min(len(lat) - 1, int(round((p / 100.0) * (len(lat) - 1)))))
        return lat[k]

    peak_mem = torch.cuda.max_memory_allocated() / 1e9

    metrics = {
        "num_samples": n,
        "mean_top1_iou": round(mean_iou, 4),
        "median_top1_iou": round(med_iou, 4),
        "recall@0.50": round(recall_50, 4),
        "recall@0.75": round(recall_75, 4),
        "mean_latency_s": round(statistics.mean(lat), 3) if lat else 0.0,
        "p50_latency_s": round(pct(50), 3),
        "p95_latency_s": round(pct(95), 3),
        "gpu_peak_memory_gb": round(peak_mem, 2),
    }

    args.output.write_text(json.dumps(
        {"metrics": metrics, "samples": per_sample}, indent=2, ensure_ascii=False),
        encoding="utf-8")

    print("\n===== METRICS =====")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"\n逐样本结果已存: {args.output}")


if __name__ == "__main__":
    main()