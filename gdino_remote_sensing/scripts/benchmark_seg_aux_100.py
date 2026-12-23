#!/usr/bin/env python
"""Segmentation auxiliary-metrics benchmark — 100-sample cascade (GDINO→SAM3).

Set: splits/local_reproduction/segmentation_validation_100.jsonl
     (equal-interval from val_expand 8,099 — same rule as teammate's
      "100 samples, 23 classes" set; locally rebuilt and verified 100/23.)

No instance-mask GT exists → auxiliary metrics only:
  P1 pipeline completion rate          P2 valid-mask rate
  P3 GDINO Acc@0.5 / Acc@0.7 vs GT box (teammate's set ref: Acc@0.5=0.620)
  P4 mask-bbox vs GT-box IoU           P5 mask vs prompt-box (inside ratio / IoU)
  P6 mask-prompt mismatch count        P7 mask score distribution
  P8 mask fragmentation (largest-CC ratio, via scipy.ndimage)
  P9 per-stage latency + VRAM probes

Outputs: /home/asus/bench_seg_aux_100.json ; masks+vis /home/asus/seg_aux_100/
"""
from __future__ import annotations

import json
import os
import statistics
import subprocess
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
from gdino_system.adapters.sam3_worker_client import Sam3WorkerClient  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage  # noqa: E402

VRSBENCH = Path("/mnt/c/Users/asus/Desktop/datasets/VRSBench")
SAM3_PY = "/home/asus/venvs/sam3/bin/python"
SAM3_WORKER = str(_PROJ / "gdino_system" / "workers" / "sam3_worker.py")
SPLIT = _PROJ / "splits" / "local_reproduction" / "segmentation_validation_100.jsonl"
IMG_DIR = Path("/home/asus/vrs_bench_imgs")
OUT_DIR = Path("/home/asus/seg_aux_100")
OUT = Path("/home/asus/bench_seg_aux_100.json")
PROBES = {1, 25, 50, 75, 100}


def gpu_mib():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                            "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10).stdout
        return int(o.strip().splitlines()[0])
    except Exception:
        return -1


def iou(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def gt_pixel(answer_pct, w, h):
    a = json.loads(answer_pct)
    return [a["x"] / 100 * w, a["y"] / 100 * h,
            (a["x"] + a["width"]) / 100 * w, (a["y"] + a["height"]) / 100 * h]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    samples = [json.loads(l) for l in SPLIT.read_text().splitlines() if l.strip()]
    assert len(samples) == 100, len(samples)

    # extract images
    zips = {n: zipfile.ZipFile(VRSBENCH / (n + ".zip"))
            for n in ("Images_val", "Images_train") if (VRSBENCH / (n + ".zip")).exists()}
    n_ext = 0
    for s in samples:
        img_id = Path(s["images"][0]).name
        dst = IMG_DIR / img_id
        if not dst.exists():
            for z in zips.values():
                key = next((k for k in z.namelist() if k.endswith("/" + img_id)), None)
                if key:
                    dst.write_bytes(z.read(key)); n_ext += 1; break
    IMG_DIR.mkdir(exist_ok=True)
    print(f"[seg100] extracted {n_ext} images", flush=True)

    task = GroundingTask(
        _PROJ / "configs/grounding_dino_swin-t_finetune_8xb4_20e_vrs.py",
        _PROJ / "weights/best_coco_bbox_mAP_epoch_13.pth", device="cuda:0")
    w = Sam3WorkerClient(SAM3_PY, SAM3_WORKER,
                         stderr_path=OUT_DIR / "worker_stderr.log",
                         timeout_s=300.0)
    w.start()

    recs, probes = [], {}
    try:
        for i, s in enumerate(samples, 1):
            img_id = Path(s["images"][0]).name
            img_path = str(IMG_DIR / img_id)
            rec = {"idx": i, "id": s["id"], "image_id": img_id,
                   "obj_cls": s["metadata"]["obj_cls"], "instruction": s["instruction"]}
            t0 = time.perf_counter()
            g = task.run(img_path, s["instruction"], obj_cls=s["metadata"]["obj_cls"])
            t_g = time.perf_counter() - t0
            W, H = g.image_width, g.image_height
            gt = gt_pixel(s["answer"], W, H)
            rec.update({"gdino_box": [round(v, 2) for v in g.selected_box_xyxy] if g.selected_box_xyxy else None,
                        "gdino_iou_vs_gt": round(iou(g.selected_box_xyxy, gt), 4) if g.selected_box_xyxy else 0.0,
                        "t_gdino_s": round(t_g, 3)})
            if not g.selected_box_xyxy:
                rec["status"] = "NO_GROUNDING"
                recs.append(rec); print(f"[{i}/100] {img_id} NO_GROUNDING", flush=True)
                continue
            x1, y1, x2, y2 = g.selected_box_xyxy
            cxcywh = [round((x1 + x2) / 2 / W, 6), round((y1 + y2) / 2 / H, 6),
                      round((x2 - x1) / W, 6), round((y2 - y1) / H, 6)]
            t1 = time.perf_counter()
            resp = w.request({"action": "segment", "request_id": f"seg100-{i:03d}",
                              "image": img_path, "box_cxcywh_norm": cxcywh,
                              "output_mask": str(OUT_DIR / f"{i:03d}_{img_id}.mask.png"),
                              "output_vis": str(OUT_DIR / f"{i:03d}_{img_id}.vis.png")})
            t_s = time.perf_counter() - t1
            rec["t_sam3_s"] = round(t_s, 3)
            if resp is None or resp.get("status") != "success" or not resp.get("mask_path"):
                rec["status"] = "SAM3_ERROR" if (resp is None or resp.get("status") != "success") else "SAM3_NO_MASK"
                rec["detail"] = (resp or {}).get("detail") or (resp or {}).get("error") or "timeout/crash after restarts"
            else:
                m = np.array(Image.open(resp["mask_path"]).convert("L")) > 127
                area = int(m.sum())
                if area == 0:
                    # worker should return detail="empty_mask" instead of a
                    # black file, but guard here anyway (never crash the run).
                    rec["status"] = "SAM3_NO_MASK"
                    rec["detail"] = "empty_mask"
                else:
                    ys, xs = np.where(m)
                    mb = [float(xs.min()), float(ys.min()), float(xs.max()) + 1, float(ys.max()) + 1]
                    inside = int(((xs >= x1) & (xs < x2) & (ys >= y1) & (ys < y2)).sum())
                    cc, _ = ndimage.label(m)
                    cc_sizes = np.bincount(cc.ravel())[1:] if cc.max() else np.array([0])
                    rec.update({"status": "OK",
                                "sam3_score": resp.get("mask_score"),
                                "mask_area_px": area,
                                "mask_bbox": [round(v, 1) for v in mb],
                                "mask_bbox_vs_gt_iou": round(iou(mb, gt), 4),
                                "mask_bbox_vs_prompt_iou": round(iou(mb, [x1, y1, x2, y2]), 4),
                                "mask_inside_prompt_ratio": round(inside / max(1, area), 4),
                                "mask_prompt_mismatch": iou(mb, [x1, y1, x2, y2]) < 0.05,
                                "largest_cc_ratio": round(float(cc_sizes.max()) / max(1, area), 4),
                                "n_components": int((cc_sizes > 0).sum())})
            if i in PROBES:
                probes[str(i)] = {"gpu_mib": gpu_mib(),
                                  "gdino_alloc_gb": round(torch.cuda.memory_allocated() / 1e9, 2)}
            print(f"[{i}/100] {img_id} {rec['status']} gdIoU={rec['gdino_iou_vs_gt']}", flush=True)
            recs.append(rec)
    finally:
        # Always shut the worker down (no orphan process holding ~3.3 GB VRAM).
        w.close()
    ok = [r for r in recs if r["status"] == "OK"]
    gi = [r["gdino_iou_vs_gt"] for r in recs]
    mi = [r["mask_bbox_vs_gt_iou"] for r in ok]
    summary = {
        "set": "segmentation_validation_100 (equal-interval from val_expand 8099; 100 samples / 23 classes)",
        "status_counts": {k: sum(1 for r in recs if r["status"] == k)
                          for k in ("OK", "NO_GROUNDING", "SAM3_NO_MASK", "SAM3_ERROR")},
        "P1_completion_rate": round(len(ok) / len(recs), 4),
        "P2_valid_mask_rate": round(len(ok) / len(recs), 4),
        "P3_gdino": {"acc@0.5": round(sum(v >= 0.5 for v in gi) / len(gi), 4),
                     "acc@0.7": round(sum(v >= 0.7 for v in gi) / len(gi), 4),
                     "mean_iou": round(statistics.mean(gi), 4)},
        "P4_mask_vs_gt": {"mean_iou": round(statistics.mean(mi), 4) if mi else None,
                          "median_iou": round(statistics.median(mi), 4) if mi else None},
        "P5_mask_vs_prompt": {"mean_inside_ratio": round(statistics.mean([r["mask_inside_prompt_ratio"] for r in ok]), 4) if ok else None,
                              "mean_bbox_iou": round(statistics.mean([r["mask_bbox_vs_prompt_iou"] for r in ok]), 4) if ok else None},
        "P6_mismatch_count": sum(1 for r in ok if r.get("mask_prompt_mismatch")),
        "P7_mask_score": {"mean": round(statistics.mean([r["sam3_score"] for r in ok]), 4) if ok else None,
                          "median": round(statistics.median([r["sam3_score"] for r in ok]), 4) if ok else None},
        "P8_fragmentation": {"mean_largest_cc_ratio": round(statistics.mean([r["largest_cc_ratio"] for r in ok]), 4) if ok else None,
                             "mean_n_components": round(statistics.mean([r["n_components"] for r in ok]), 2) if ok else None},
        "P9_latency": {"gdino_mean_s": round(statistics.mean([r["t_gdino_s"] for r in recs]), 3),
                       "sam3_mean_s": round(statistics.mean([r["t_sam3_s"] for r in recs if "t_sam3_s" in r]), 3) if any("t_sam3_s" in r for r in recs) else None},
        "vram_probes_mib": probes,
        "teammate_ref": {"gdino_acc@0.5": 0.620, "gdino_mean_box_iou": 0.534,
                         "completion_rate": 1.0, "overlap_metric": "N/A (definition differs; see P5)"},
    }
    OUT.write_text(json.dumps({"summary": summary, "samples": recs},
                              indent=2, ensure_ascii=False))
    print("\n===== SEG100 AUX SUMMARY =====")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
