"""Run multi-class detection on candidate images; print results (thr 0.25, NMS 0.5)."""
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

from gdino_system.tasks.detection.task import DetectionTask  # noqa: E402

CANDIDATES = {
    "P0961_0022.png": ["harbor", "ship", "swimming pool", "vehicle"],
    "P1809_0017.png": ["airplane", "storage tank", "vehicle"],
}

task = DetectionTask(
    _PROJ / "configs/grounding_dino_swin-t_finetune_8xb4_20e_vrs.py",
    _PROJ / "weights/best_coco_bbox_mAP_epoch_13.pth",
)

for img, classes in CANDIDATES.items():
    img_path = Path("/home/asus/vrs_bench_imgs") / img
    prompt = " . ".join(classes) + " ."
    out = task.run(str(img_path), prompt, score_threshold=0.25, nms_iou_threshold=0.5)
    print(f"\n=== {img}  prompt='{prompt}' ===")
    print("status:", out.status)
    for box, score, lbl in zip(out.boxes_xyxy, out.scores, out.labels):
        print(f"  {lbl:16s} score={score:.4f} box={[round(v,1) for v in box]}")
