#!/usr/bin/env python
"""Full 8,099-sample val_expand grounding benchmark — teammate's exact split.

Runs gdino_remote_sensing/splits/referring_val_expand_grounding.jsonl
(the teammate's evaluation set; PDF reports: Acc@0.5 57.37%, Acc@0.7 46.75%,
Mean IoU 0.499, zero-pred 0, pred_score_thr 0.35 — all matched in config).

Resumable: appends one JSON line per sample to the results file; on restart,
already-done ids are skipped.

Usage (GDINO venv):
    python scripts/benchmark_val_expand.py
Outputs:
    /home/asus/val_expand_progress.jsonl   (per-sample, append, resume)
    /home/asus/bench_val_expand_full.json  (final metrics, on completion)
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
import zipfile
from pathlib import Path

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
import torch  # noqa: E402

VRSBENCH = Path("/mnt/c/Users/asus/Desktop/datasets/VRSBench")
SPLIT = _PROJ / "splits" / "referring_val_expand_grounding.jsonl"
IMG_DIR = Path("/home/asus/vrs_bench_imgs")
PROGRESS = Path("/home/asus/val_expand_progress.jsonl")
FINAL = Path("/home/asus/bench_val_expand_full.json")


def gt_decode(answer_pct: dict, w: int, h: int):
    x, y = answer_pct["x"], answer_pct["y"]
    bw, bh = answer_pct["width"], answer_pct["height"]
    return [x / 100.0 * w, y / 100.0 * h, (x + bw) / 100.0 * w, (y + bh) / 100.0 * h]


def iou(a, b) -> float:
    if not a:
        return 0.0
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def main():
    samples = [json.loads(l) for l in SPLIT.read_text().splitlines() if l.strip()]
    print(f"[val_expand] {len(samples)} samples from {SPLIT.name}", flush=True)

    # --- pre-extract all unique images from zips ---
    zips = {}
    for name in ("Images_val", "Images_train"):
        p = VRSBENCH / (name + ".zip")
        if p.exists():
            zips[name] = zipfile.ZipFile(p)
    IMG_DIR.mkdir(exist_ok=True)
    ids = {s["metadata"]["original_image_id"] for s in samples}
    missing = [i for i in ids if not (IMG_DIR / i).exists()]
    t0 = time.time()
    for image_id in missing:
        for name, z in zips.items():
            key = f"{name}/{image_id}"
            if key in z.namelist():
                (IMG_DIR / image_id).write_bytes(z.read(key))
                break
    print(f"[val_expand] images: {len(ids)} unique, extracted {len(missing)} "
          f"in {time.time()-t0:.1f}s", flush=True)

    # --- resume support ---
    done: set[str] = set()
    if PROGRESS.exists():
        for l in PROGRESS.read_text().splitlines():
            if l.strip():
                try:
                    done.add(json.loads(l)["id"])
                except json.JSONDecodeError:
                    pass
        print(f"[val_expand] resume: {len(done)} already done", flush=True)
    fout = PROGRESS.open("a")

    task = GroundingTask(
        _PROJ / "configs/grounding_dino_swin-t_finetune_8xb4_20e_vrs.py",
        _PROJ / "weights/best_coco_bbox_mAP_epoch_13.pth",
        device="cuda:0")

    ious, lat, n_zero = [], [], 0
    t_start = time.time()
    n_run = 0
    for idx, s in enumerate(samples, start=1):
        if s["id"] in done:
            continue
        img_path = IMG_DIR / s["metadata"]["original_image_id"]
        if not img_path.exists():
            fout.write(json.dumps({"id": s["id"], "status": "IMAGE_NOT_FOUND"}) + "\n")
            fout.flush()
            continue
        t0 = time.perf_counter()
        r = task.run(str(img_path), s["instruction"],
                     obj_cls=s["metadata"]["obj_cls"])
        dt = time.perf_counter() - t0
        gt = gt_decode(json.loads(s["answer"]), r.image_width, r.image_height)
        v = iou(r.selected_box_xyxy, gt)
        if not r.selected_box_xyxy:
            n_zero += 1
        rec = {
            "id": s["id"], "image_id": s["metadata"]["original_image_id"],
            "obj_cls": s["metadata"]["obj_cls"],
            "sel_box": [round(x, 2) for x in r.selected_box_xyxy] if r.selected_box_xyxy else None,
            "gt_box": [round(x, 2) for x in gt],
            "iou": round(v, 4), "latency_s": round(dt, 3),
            "status": r.status,
        }
        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fout.flush()
        ious.append(v); lat.append(dt); n_run += 1

        if n_run % 200 == 0:
            done_n = len(done) + n_run
            el = time.time() - t_start
            eta = el / n_run * (len(samples) - done_n)
            print(f"[{done_n}/{len(samples)}] acc@0.5={sum(v>=0.5 for v in ious)/len(ious):.4f} "
                  f"acc@0.7={sum(v>=0.7 for v in ious)/len(ious):.4f} "
                  f"mIoU={statistics.mean(ious):.4f} zero={n_zero} "
                  f"eta={eta/60:.0f}min", flush=True)
    fout.close()

    # --- merge with resumed history for final metrics ---
    all_recs = []
    if PROGRESS.exists():
        for l in PROGRESS.read_text().splitlines():
            if l.strip():
                try:
                    all_recs.append(json.loads(l))
                except json.JSONDecodeError:
                    pass
    ok = [r for r in all_recs if "iou" in r]
    vs = [r["iou"] for r in ok]
    metrics = {
        "num_samples": len(all_recs),
        "evaluated": len(ok),
        "acc@0.5": round(sum(v >= 0.5 for v in vs) / len(vs), 4) if vs else None,
        "acc@0.7": round(sum(v >= 0.7 for v in vs) / len(vs), 4) if vs else None,
        "mean_iou": round(statistics.mean(vs), 4) if vs else None,
        "median_iou": round(statistics.median(vs), 4) if vs else None,
        "zero_prediction": sum(1 for r in ok if r["sel_box"] is None),
        "mean_latency_s": round(statistics.mean([r["latency_s"] for r in ok]), 3) if ok else None,
        "pdf_reference": {"acc@0.5": 0.5737, "acc@0.7": 0.4675, "mean_iou": 0.499,
                          "zero_prediction": 0, "pred_score_thr": 0.35},
    }
    FINAL.write_text(json.dumps({"metrics": metrics, "samples": all_recs},
                                indent=2, ensure_ascii=False))
    print("\n===== VAL_EXPAND FULL METRICS =====", flush=True)
    print(json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)
    print(f"final -> {FINAL}", flush=True)


if __name__ == "__main__":
    main()
