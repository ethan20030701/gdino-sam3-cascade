#!/usr/bin/env python
"""Detection auxiliary-metrics benchmark (no instance GT available).

Runs the frozen detection config (pred_score_thr=0.25, nms_iou=0.5, per
REPRODUCE.md / FROZEN_CONFIG) over:
  - test_sets/detection/detection_referring_cls_100.jsonl  (100 single-class)
  - test_sets/detection/detection_validation_20.jsonl      (20 stress incl. negatives)

Auxiliary metrics (designed for the no-GT setting):
  A1 detections per image (mean/median/p90)      A2 score distribution
  A3 per-class detection counts                  A4 single-reference hit rate*
  A5 threshold sensitivity (0.25/0.35/0.50)      A6 NMS suppression ratio
  A7 negative-prompt false positives             A8 determinism (3x rerun)
  A9 latency + VRAM
  *A4: each cls_100 image carries ONE known object box (source_bbox_xyxy);
       hit = >=1 det box with IoU>=0.5 vs it. A weak-recall proxy on the
       single annotated instance — NOT full recall.

Outputs: /home/asus/bench_detection_aux.json, vis gallery /home/asus/det_vis/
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

from gdino_system.tasks.detection.task import DetectionTask  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

VRSBENCH = Path("/mnt/c/Users/asus/Desktop/datasets/VRSBench")
IMG_DIR = Path("/home/asus/vrs_bench_imgs")
VIS_DIR = Path("/home/asus/det_vis")
OUT = Path("/home/asus/bench_detection_aux.json")
THR, NMS = 0.25, 0.5

COLORS = [(255, 0, 0), (0, 200, 0), (0, 90, 255), (255, 160, 0),
          (160, 0, 255), (0, 220, 220), (220, 0, 120), (60, 60, 60)]


def iou(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def ensure_images(records):
    zips = {}
    for name in ("Images_val", "Images_train"):
        p = VRSBENCH / (name + ".zip")
        if p.exists():
            zips[name] = zipfile.ZipFile(p)
    IMG_DIR.mkdir(exist_ok=True)
    n_ext = 0
    for r in records:
        img_id = Path(r["images"][0]).name
        dst = IMG_DIR / img_id
        if dst.exists():
            continue
        for z in zips.values():
            key = next((k for k in z.namelist() if k.endswith("/" + img_id)), None)
            if key:
                dst.write_bytes(z.read(key)); n_ext += 1
                break
    return n_ext


def draw_boxes(img_path, out_path, boxes, labels, scores):
    im = Image.open(img_path).convert("RGB").copy()
    d = ImageDraw.Draw(im)
    for i, (b, lb, s) in enumerate(zip(boxes, labels, scores)):
        c = COLORS[i % len(COLORS)]
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        d.rectangle([x1, y1, x2, y2], outline=c, width=3)
        d.text((x1 + 2, max(0, y1 - 10)), f"{lb} {s:.2f}", fill=c)
    im.save(out_path)


def main():
    base = _PROJ / "test_sets" / "detection"
    cls100 = [json.loads(l) for l in (base / "detection_referring_cls_100.jsonl").read_text().splitlines() if l.strip()]
    stress20 = [json.loads(l) for l in (base / "detection_validation_20.jsonl").read_text().splitlines() if l.strip()]
    print(f"cls_100: {len(cls100)} | validation_20: {len(stress20)}", flush=True)
    print(f"extracted {ensure_images(cls100 + stress20)} images", flush=True)
    VIS_DIR.mkdir(exist_ok=True)

    task = DetectionTask(
        _PROJ / "configs/grounding_dino_swin-t_finetune_8xb4_20e_vrs.py",
        _PROJ / "weights/best_coco_bbox_mAP_epoch_13.pth",
        device="cuda:0")

    results = {"cls_100": [], "validation_20": []}

    # ---------- A8 determinism: first sample 3x ----------
    r0 = cls100[0]
    p0 = str(IMG_DIR / Path(r0["images"][0]).name)
    outs = [task.run(p0, r0["instruction"], score_threshold=THR,
                     nms_iou_threshold=NMS) for _ in range(3)]
    det_check = all(
        o.boxes_xyxy == outs[0].boxes_xyxy and o.scores == outs[0].scores
        for o in outs)
    print(f"[determinism] 3x rerun identical: {det_check}", flush=True)
    results["determinism_3x"] = det_check

    # ---------- cls_100 main pass (thr 0.25) ----------
    det_counts, all_scores, per_class, lat = [], [], {}, []
    hits, have_ref = 0, 0
    nms_pre_total = nms_post_total = 0
    for i, r in enumerate(cls100, 1):
        img = str(IMG_DIR / Path(r["images"][0]).name)
        t0 = time.perf_counter()
        o = task.run(img, r["instruction"], score_threshold=THR, nms_iou_threshold=NMS)
        dt = time.perf_counter() - t0
        lat.append(dt)
        n_det = len(o.boxes_xyxy)
        det_counts.append(n_det)
        all_scores.extend(o.scores)
        for lb in o.labels:
            per_class[lb] = per_class.get(lb, 0) + 1
        m = o.metrics or {}
        nms_pre_total += m.get("n_after_threshold", n_det)
        nms_post_total += n_det

        rec = {"id": r["id"], "image": Path(r["images"][0]).name,
               "prompt": r["instruction"], "n_det": n_det,
               "n_pre_nms": m.get("n_after_threshold"),
               "scores": [round(s, 4) for s in o.scores],
               "latency_s": round(dt, 3), "status": o.status}
        ref = r.get("metadata", {}).get("source_bbox_xyxy")
        if ref:
            have_ref += 1
            hit = any(iou(b, ref) >= 0.5 for b in o.boxes_xyxy)
            rec["single_ref_hit"] = hit
            hits += hit
        results["cls_100"].append(rec)
        if i % 25 == 0:
            print(f"[cls_100 {i}/100] meanDet={statistics.mean(det_counts):.2f} "
                  f"hit={hits}/{have_ref}", flush=True)

    # ---------- A5 threshold sensitivity on cls_100 ----------
    sens = {}
    for thr in (0.35, 0.50):
        cnts = []
        for r in cls100:
            img = str(IMG_DIR / Path(r["images"][0]).name)
            o = task.run(img, r["instruction"], score_threshold=thr, nms_iou_threshold=NMS)
            cnts.append(len(o.boxes_xyxy))
        sens[str(thr)] = {"mean_dets": round(statistics.mean(cnts), 2),
                          "median_dets": statistics.median(cnts),
                          "zero_det_images": sum(1 for c in cnts if c == 0)}
        print(f"[sensitivity thr={thr}] mean={sens[str(thr)]['mean_dets']}", flush=True)

    # ---------- validation_20 (stress) ----------
    for r in stress20:
        img = str(IMG_DIR / Path(r["images"][0]).name)
        o = task.run(img, r["instruction"], score_threshold=THR, nms_iou_threshold=NMS)
        rtype = (r.get("metadata") or {}).get("type", "?")
        results["validation_20"].append({
            "id": r.get("sample_id") or r.get("id"), "type": rtype,
            "prompt": r["instruction"], "n_det": len(o.boxes_xyxy),
            "labels": list(dict.fromkeys(o.labels)),
            "scores": [round(s, 4) for s in o.scores],
        })

    # ---------- visual gallery (12) ----------
    by_type = {}
    for rec, r in zip(results["validation_20"], stress20):
        by_type.setdefault(rec["type"], []).append((rec, r))
    picked = []
    for t in ("dense_small_objects", "sparse", "regular", "edge_case", "negative"):
        picked.extend(by_type.get(t, [])[:2])
    for rec, r in picked[:12]:
        img = str(IMG_DIR / Path(r["images"][0]).name)
        o = task.run(img, r["instruction"], score_threshold=THR, nms_iou_threshold=NMS)
        draw_boxes(img, str(VIS_DIR / f"{rec['id']}_{rec['type']}.png"),
                   o.boxes_xyxy, o.labels, o.scores)
    print(f"[vis] {min(12, len(picked))} stress-set visualizations -> {VIS_DIR}", flush=True)

    # ---------- aggregate ----------
    neg = [x for x in results["validation_20"] if x["type"] == "negative"]
    summary = {
        "config": {"pred_score_thr": THR, "nms_iou": NMS},
        "cls_100": {
            "images": len(cls100),
            "dets_per_image_mean": round(statistics.mean(det_counts), 2),
            "dets_per_image_median": statistics.median(det_counts),
            "dets_per_image_p90": sorted(det_counts)[int(0.9 * (len(det_counts) - 1))],
            "zero_det_images": sum(1 for c in det_counts if c == 0),
            "score_mean": round(statistics.mean(all_scores), 4) if all_scores else None,
            "score_median": round(statistics.median(all_scores), 4) if all_scores else None,
            "score_p10": round(sorted(all_scores)[int(0.1 * (len(all_scores) - 1))], 4) if all_scores else None,
            "single_ref_hit_rate": round(hits / have_ref, 4),
            "single_ref_n": have_ref,
            "per_class_counts": dict(sorted(per_class.items(), key=lambda x: -x[1])),
            "nms_suppression_ratio": round(1 - nms_post_total / max(1, nms_pre_total), 4),
        },
        "threshold_sensitivity": {"0.25": {"mean_dets": round(statistics.mean(det_counts), 2)},
                                  **sens},
        "validation_20": {
            "negatives": len(neg),
            "negative_fp_rate": round(sum(1 for x in neg if x["n_det"] > 0) / max(1, len(neg)), 4),
            "negative_total_boxes": sum(x["n_det"] for x in neg),
        },
        "determinism_3x": det_check,
        "latency_mean_s": round(statistics.mean(lat), 3),
        "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }
    results["summary"] = summary
    OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print("\n===== DETECTION AUX SUMMARY =====")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
