"""Generate two C-3 multi-class detection case figures (06516 chimney / 10494 basketball)."""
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
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path("/mnt/c/Users/asus/Desktop/案例")
IMG_DIR = Path("/home/asus/vrs_bench_imgs")

CASES = [
    {
        "img": "06516_0000.png",
        "classes": ["chimney", "storage tank", "vehicle"],
        "out": "det_case_06516_chimney_multiclass.png",
        "title": "Multi-class prompt, single high-confidence hit",
    },
    {
        "img": "10494_0000.png",
        "classes": ["basketball court", "tennis court", "vehicle"],
        "out": "det_case_10494_basketball_multiclass.png",
        "title": "Multi-class prompt, multi-instance enumeration",
    },
]

PALETTE = {
    "chimney": (200, 30, 30),
    "storage tank": (30, 60, 200),
    "vehicle": (240, 140, 0),
    "basketball court": (20, 160, 60),
    "tennis court": (150, 40, 180),
    "ship": (0, 170, 170),
    "airplane": (30, 120, 220),
}


def font(size, bold=False):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


F_TITLE = font(24, bold=True)
F_BODY = font(19)
F_SMALL = font(16)

task = DetectionTask(
    _PROJ / "configs/grounding_dino_swin-t_finetune_8xb4_20e_vrs.py",
    _PROJ / "weights/best_coco_bbox_mAP_epoch_13.pth",
)

for case in CASES:
    img_path = IMG_DIR / case["img"]
    prompt = " . ".join(case["classes"]) + " ."
    out = task.run(str(img_path), prompt, score_threshold=0.25, nms_iou_threshold=0.5)
    dets = sorted(zip(out.boxes_xyxy, out.scores, out.labels), key=lambda d: -d[1])

    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    SCALE = 1.5
    W, H = int(w * SCALE), int(h * SCALE)
    img = img.resize((W, H), Image.LANCZOS)

    BAR = 118
    canvas = Image.new("RGB", (W, H + BAR), (250, 250, 250))
    canvas.paste(img, (0, BAR))
    d = ImageDraw.Draw(canvas)
    s = SCALE

    d.text((16, 10), f"GDINO Detection — multi-class prompt  ({case['title']})",
           font=F_TITLE, fill=(20, 20, 20))
    d.text((16, 46), f"Image {case['img']}   |   prompt: \"{prompt}\"",
           font=F_SMALL, fill=(60, 60, 60))
    from collections import Counter
    per = Counter(lbl for _, _, lbl in dets)
    d.text((16, 74), f"detected {len(dets)} box(es), classes: "
           + ", ".join(f"{k} x{v}" for k, v in per.items())
           + "    (thr 0.25 / NMS 0.5)", font=F_BODY, fill=(10, 10, 10))

    for i, (box, score, lbl) in enumerate(dets):
        color = PALETTE.get(lbl, (80, 80, 80))
        b = [int(box[0] * s), int(box[1] * s) + BAR, int(box[2] * s), int(box[3] * s) + BAR]
        d.rectangle(b, outline=color, width=5)
        label = f"{lbl} {score:.3f}"
        tw = d.textlength(label, font=F_SMALL)
        ly = b[1] - 22 if b[1] - 22 > BAR + 2 else b[3] + 2
        d.rectangle([b[0], ly, b[0] + tw + 8, ly + 20], fill=color)
        d.text((b[0] + 4, ly + 1), label, font=F_SMALL, fill=(255, 255, 255))

    out_path = OUT_DIR / case["out"]
    canvas.save(out_path)
    print("saved:", out_path)
    print("  dets:", [(lbl, round(sc, 3)) for _, sc, lbl in dets])
