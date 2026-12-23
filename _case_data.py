"""Collect full data for the three report cases (grounding + two detection)."""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_CACHE", "/mnt/c/Users/asus/Desktop/gdino_remote_sensing_baseline/huggingface_cache")
os.environ.setdefault("TRANSFORMERS_CACHE", os.environ["HF_HUB_CACHE"])
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

_PROJ = Path("/mnt/c/Users/asus/Desktop/gdino_remote_sensing_baseline/gdino_remote_sensing")
sys.path.insert(0, str(_PROJ))

from gdino_system._torch_compat import patch_torch_load  # noqa: E402
from gdino_system._mmcv_fallback import enable_fallback  # noqa: E402

patch_torch_load()
enable_fallback()

import nltk  # noqa: E402
nltk.download = lambda *a, **k: True

import time  # noqa: E402

from gdino_system.tasks.grounding.task import GroundingTask  # noqa: E402
from gdino_system.tasks.detection.task import DetectionTask  # noqa: E402

CFG = _PROJ / "configs/grounding_dino_swin-t_finetune_8xb4_20e_vrs.py"
W = _PROJ / "weights/best_coco_bbox_mAP_epoch_13.pth"
IMGDIR = Path("/home/asus/vrs_bench_imgs")

# ---------- grounding case ----------
g = GroundingTask(CFG, W)
t0 = time.perf_counter()
res = g.run(str(IMGDIR / "P1854_0047.png"),
            "The airplane occupies more space and extends almost to the bottom edge of the image.",
            obj_cls="airplane")
t1 = time.perf_counter()
print("=== GROUNDING P1854_0047 ===")
print(json.dumps({
    "selected_box_xyxy": res.selected_box_xyxy,
    "selected_score": res.selected_score,
    "status": res.status,
    "image_size": [res.image_width, res.image_height],
    "latency_s": round(t1 - t0, 3),
}, ensure_ascii=False))

# ---------- detection cases ----------
d = DetectionTask(CFG, W)
for img, prompt in (
    ("06516_0000.png", "chimney . storage tank . vehicle ."),
    ("10494_0000.png", "basketball court . tennis court . vehicle ."),
):
    t0 = time.perf_counter()
    out = d.run(str(IMGDIR / img), prompt, score_threshold=0.25, nms_iou_threshold=0.5)
    t1 = time.perf_counter()
    print(f"=== DETECTION {img} ===")
    print(json.dumps({
        "prompt": prompt,
        "status": out.status,
        "n_det": len(out.boxes_xyxy),
        "dets": [
            {"label": lbl, "score": round(sc, 4), "box_xyxy": [round(v, 2) for v in b]}
            for b, sc, lbl in zip(out.boxes_xyxy, out.scores, out.labels)
        ],
        "latency_s": round(t1 - t0, 3),
    }, ensure_ascii=False))
