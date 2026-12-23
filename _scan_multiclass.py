"""Scan multi-class candidates; find images where >=2 classes are detected."""
import json
import os
import sys
from collections import defaultdict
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

# rebuild the multi-class image list
split = Path("/mnt/c/Users/asus/Desktop/gdino_remote_sensing_baseline/gdino_remote_sensing/splits/referring_val_expand_grounding.jsonl")
cls_by_img = defaultdict(set)
with open(split, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        img = str(r["images"][0]).split("/")[-1]
        oc = r.get("metadata", {}).get("obj_cls")
        if oc:
            cls_by_img[img].add(oc)

cands = sorted(
    [(img, clss) for img, clss in cls_by_img.items()
     if len(clss) >= 3 and (Path("/home/asus/vrs_bench_imgs") / img).exists()],
    key=lambda x: -len(x[1]),
)

task = DetectionTask(
    _PROJ / "configs/grounding_dino_swin-t_finetune_8xb4_20e_vrs.py",
    _PROJ / "weights/best_coco_bbox_mAP_epoch_13.pth",
)

print(f"scanning {len(cands)} candidates...")
for img, clss in cands:
    classes = sorted(clss)
    prompt = " . ".join(c.replace("-", " ") for c in classes) + " ."
    out = task.run(str(Path("/home/asus/vrs_bench_imgs") / img), prompt,
                   score_threshold=0.25, nms_iou_threshold=0.5)
    dets = list(zip(out.boxes_xyxy, out.scores, out.labels))
    from collections import Counter
    per = Counter(lbl for _, _, lbl in dets)
    n_classes = len(per)
    score_str = ", ".join(f"{lbl}:{max(s for _, s, l in dets if l == lbl):.3f}" for lbl in per)
    marker = "  <<< MULTI-CLASS" if n_classes >= 2 else ""
    print(f"{img:18s} prompt_classes={len(classes):2d} detected_classes={n_classes} "
          f"({score_str}) n_det={len(dets)}{marker}")
