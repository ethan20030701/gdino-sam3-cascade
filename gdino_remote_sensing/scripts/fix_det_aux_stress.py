#!/usr/bin/env python
"""Fixup for benchmark_detection_aux: redo validation_20 (shipped file is the
prompt-stress variant; types must be inferred) and render the 12-image vis
gallery. Merges results back into /home/asus/bench_detection_aux.json.
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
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
from PIL import Image, ImageDraw  # noqa: E402

IMG_DIR = Path("/home/asus/vrs_bench_imgs")
VIS_DIR = Path("/home/asus/det_vis")
BASE = _PROJ / "test_sets" / "detection"
OUT = Path("/home/asus/bench_detection_aux.json")
THR, NMS = 0.25, 0.5
COLORS = [(255, 0, 0), (0, 200, 0), (0, 90, 255), (255, 160, 0),
          (160, 0, 255), (0, 220, 220), (220, 0, 120), (60, 60, 60)]


def draw(img_path, out_path, boxes, labels, scores):
    im = Image.open(img_path).convert("RGB").copy()
    d = ImageDraw.Draw(im)
    for i, (b, lb, s) in enumerate(zip(boxes, labels, scores)):
        c = COLORS[i % len(COLORS)]
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        d.rectangle([x1, y1, x2, y2], outline=c, width=3)
        d.text((x1 + 2, max(0, y1 - 10)), f"{lb} {s:.2f}", fill=c)
    im.save(out_path)


def infer_type(r):
    ins = r["instruction"]
    if "(neg)" in ins:
        return "negative"
    if len(r.get("class_names") or []) > 1:
        return "multi_class"
    return "single_class"


def main():
    VIS_DIR.mkdir(exist_ok=True)
    stress = [json.loads(l) for l in (BASE / "detection_validation_20.jsonl").read_text().splitlines() if l.strip()]
    task = DetectionTask(
        _PROJ / "configs/grounding_dino_swin-t_finetune_8xb4_20e_vrs.py",
        _PROJ / "weights/best_coco_bbox_mAP_epoch_13.pth", device="cuda:0")

    recs = []
    for r in stress:
        img = str(IMG_DIR / Path(r["images"][0]).name)
        t0 = time.perf_counter()
        o = task.run(img, r["instruction"], score_threshold=THR, nms_iou_threshold=NMS)
        recs.append({"id": r["id"], "type": infer_type(r),
                     "image": Path(r["images"][0]).name,
                     "prompt": r["instruction"],
                     "n_det": len(o.boxes_xyxy),
                     "labels": list(dict.fromkeys(o.labels)),
                     "scores": [round(s, 4) for s in o.scores],
                     "latency_s": round(time.perf_counter() - t0, 3)})
        print(f"{r['id']} [{recs[-1]['type']}] n_det={recs[-1]['n_det']}", flush=True)

    # duplicate-prompt determinism within stress set (identical image+prompt pairs)
    seen = {}
    dup_pairs = 0
    for r_in, r_out in zip(stress, recs):
        k = (r_out["image"], r_in["instruction"])
        if k in seen:
            dup_pairs += int(seen[k] == r_out["n_det"])
        else:
            seen[k] = r_out["n_det"]

    neg = [x for x in recs if x["type"] == "negative"]
    multi = [x for x in recs if x["type"] == "multi_class"]

    # vis: up to 12 — all negatives + multi-class + diverse single-class
    picked = neg[:4] + multi[:4]
    for x in recs:
        if len(picked) >= 12:
            break
        if x not in picked and x["type"] == "single_class":
            picked.append(x)
    by_id = {r["id"]: r for r in stress}
    for x in picked:
        r_in = by_id[x["id"]]
        img = str(IMG_DIR / Path(r_in["images"][0]).name)
        o = task.run(img, r_in["instruction"], score_threshold=THR, nms_iou_threshold=NMS)
        draw(img, str(VIS_DIR / f"{x['id']}_{x['type']}.png"),
             o.boxes_xyxy, o.labels, o.scores)
    print(f"[vis] {len(picked)} -> {VIS_DIR}", flush=True)

    # merge into main result JSON
    data = json.loads(OUT.read_text())
    data["validation_20"] = recs
    data["summary"]["validation_20"] = {
        "negatives": len(neg),
        "negative_fp_rate": round(sum(1 for x in neg if x["n_det"] > 0) / max(1, len(neg)), 4),
        "negative_total_boxes": sum(x["n_det"] for x in neg),
        "multi_class_requests": len(multi),
        "multi_class_mean_dets": round(statistics.mean([x["n_det"] for x in multi]), 2) if multi else None,
        "single_class_mean_dets": round(statistics.mean([x["n_det"] for x in recs if x["type"] == "single_class"]), 2),
        "duplicate_prompt_pairs_consistent": f"{dup_pairs} pairs",
    }
    OUT.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    print(json.dumps(data["summary"]["validation_20"], indent=1))


if __name__ == "__main__":
    main()
