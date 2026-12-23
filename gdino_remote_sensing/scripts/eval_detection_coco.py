#!/usr/bin/env python
"""Detection standard-metric evaluation on cls_100 (partial GT, COCO AP).

Runs the frozen detection config over test_sets/detection/
detection_referring_cls_100.jsonl with NMS 0.5 but WITHOUT a score cutoff
(score_threshold=0.0): COCO AP must be computed by COCOeval on the FULL
post-NMS candidate set, ranked by score. The frozen 0.25 threshold remains
recorded in the manifest for provenance; the fixed-threshold micro P/R in
the evaluator applies its own 0.35 cutoff.

Then builds COCO GT/predictions from the per-image source boxes and calls
scripts/dior_eval/evaluate_dior_detection.py (pycocotools COCOeval +
fixed-threshold micro P/R).

GT construction (mirrors teammate's partial-annotation protocol):
  - 100 images, one annotation each = source_bbox_xyxy of the referred
    instance (annotation_completeness=partial). Image size is read from
    the actual files (not hardcoded).
  - Predictions attach to the record's image with the record's prompt class.

Outputs: /home/asus/det_coco_eval/  (gt_coco.json, predictions_coco.json,
category_mapping.json, manifest.json, metrics_summary.json/.txt)
"""
from __future__ import annotations

import json
import os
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

from gdino_system.tasks.detection.task import DetectionTask  # noqa: E402
from PIL import Image  # noqa: E402

VRSBENCH = Path("/mnt/c/Users/asus/Desktop/datasets/VRSBench")
IMG_DIR = Path("/home/asus/vrs_bench_imgs")
OUT_DIR = Path("/home/asus/det_coco_eval")
SRC = _PROJ / "test_sets" / "detection" / "detection_referring_cls_100.jsonl"
# Frozen detection config (provenance; recorded in manifest).
FROZEN_THR, FROZEN_NMS = 0.25, 0.5
# COCO AP needs the FULL post-NMS candidate set — no score cutoff, so
# COCOeval itself ranks by score and draws the PR curve.
CANDIDATE_SCORE_THR = 0.0
NMS = FROZEN_NMS


def ensure_images(records):
    need = {r["images"][0].split("/")[-1] for r in records}
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    have = {p.name for p in IMG_DIR.glob("*.png")}
    missing = need - have
    if not missing:
        return
    print(f"[imgs] extracting {len(missing)} from zips")
    for zname in ("Images_val", "Images_train"):
        zp = VRSBENCH / (zname + ".zip")
        if not zp.exists():
            continue
        with zipfile.ZipFile(zp) as z:
            for m in z.namelist():
                base = m.split("/", 1)[1]
                if base in missing:
                    (IMG_DIR / base).write_bytes(z.read(m))
                    missing.discard(base)
        if not missing:
            break
    assert not missing, f"still missing: {sorted(missing)[:5]}"


def main() -> None:
    t0 = time.time()
    records = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(records) == 100
    ensure_images(records)

    task = DetectionTask(
        _PROJ / "configs/grounding_dino_swin-t_finetune_8xb4_20e_vrs.py",
        _PROJ / "weights/best_coco_bbox_mAP_epoch_13.pth",
    )
    per_sample = []
    for i, r in enumerate(records):
        img = IMG_DIR / r["images"][0].split("/")[-1]
        out = task.run(str(img), r["instruction"],
                       score_threshold=CANDIDATE_SCORE_THR,
                       nms_iou_threshold=NMS)
        per_sample.append({
            "id": r["id"],
            "image": img.name,
            "prompt": r["instruction"],
            "class_name": r["class_names"][0],
            "boxes_xyxy": out.boxes_xyxy,
            "scores": out.scores,
            "labels": out.labels,
            "status": out.status,
        })
        if (i + 1) % 20 == 0:
            print(f"[infer] {i+1}/100  ({time.time()-t0:.0f}s)")

    # ---- Build COCO GT / predictions / mapping ----
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    classes = sorted({r["class_names"][0] for r in records})
    cat_map = {c: {"id": i + 1} for i, c in enumerate(classes)}

    images, annotations = [], []
    img_id_of = {}
    for r in records:
        name = r["images"][0].split("/")[-1]
        if name not in img_id_of:
            img_id_of[name] = len(images) + 1
            with Image.open(IMG_DIR / name) as im:
                w_px, h_px = im.size
            images.append({"id": img_id_of[name], "file_name": name,
                           "width": w_px, "height": h_px})
        x1, y1, x2, y2 = r["metadata"]["source_bbox_xyxy"]
        annotations.append({
            "id": len(annotations) + 1,
            "image_id": img_id_of[name],
            "category_id": cat_map[r["class_names"][0]]["id"],
            "bbox": [x1, y1, x2 - x1, y2 - y1],
            "area": (x2 - x1) * (y2 - y1),
            "iscrowd": 0,
        })

    preds = []
    for s in per_sample:
        iid = img_id_of[s["image"]]
        cid = cat_map[s["class_name"]]["id"]
        for box, score in zip(s["boxes_xyxy"], s["scores"]):
            preds.append({
                "image_id": iid,
                "category_id": cid,
                "bbox": [box[0], box[1], box[2] - box[0], box[3] - box[1]],
                "score": score,
            })

    gt_coco = {"images": images, "annotations": annotations,
               "categories": [{"id": v["id"], "name": k} for k, v in cat_map.items()]}
    (OUT_DIR / "gt_coco.json").write_text(json.dumps(gt_coco))
    (OUT_DIR / "predictions_coco.json").write_text(json.dumps(preds))
    (OUT_DIR / "category_mapping.json").write_text(json.dumps(cat_map))
    (OUT_DIR / "manifest.json").write_text(json.dumps({
        "source": str(SRC), "n_records": len(records), "n_images": len(images),
        "n_annotations": len(annotations), "n_predictions": len(preds),
        "inference": {
            "score_threshold": CANDIDATE_SCORE_THR,
            "nms_iou": NMS,
            "note": "full post-NMS candidate set (no score cutoff) so COCO AP is computed by COCOeval over all detections",
        },
        "frozen_detection_config": {"thr": FROZEN_THR, "nms": FROZEN_NMS},
        "fixed_threshold_prf1": {"score": 0.35, "iou": 0.5},
    }))
    (OUT_DIR / "per_sample.json").write_text(json.dumps(per_sample, ensure_ascii=False))
    print(f"[coco] GT anns={len(annotations)} preds={len(preds)} -> {OUT_DIR}")

    # ---- Run evaluator (subprocess, same as teammate flow) ----
    ev = subprocess.run([
        sys.executable, str(_PROJ / "scripts/dior_eval/evaluate_dior_detection.py"),
        "--gt-coco", str(OUT_DIR / "gt_coco.json"),
        "--predictions-coco", str(OUT_DIR / "predictions_coco.json"),
        "--category-mapping", str(OUT_DIR / "category_mapping.json"),
        "--manifest-json", str(OUT_DIR / "manifest.json"),
        "--output-dir", str(OUT_DIR / "metrics"),
    ], capture_output=True, text=True)
    print(ev.stdout[-3000:])
    if ev.returncode != 0:
        print("EVAL STDERR:", ev.stderr[-1500:])
    print(f"[done] total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
