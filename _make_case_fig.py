"""Generate the report figure for the best Grounding DINO case (val_expand_005359)."""
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path("/mnt/c/Users/asus/Desktop/案例")
IMG = Path("/home/asus/vrs_bench_imgs/P1854_0047.png")
GT = [66.56, 225.28, 460.8, 512.0]
SEL = [66.02, 226.52, 460.73, 511.81]
IOU = 0.9935
LAT = 0.229
SAMPLE_ID = "val_expand_005359"
PROMPT = "The airplane occupies more space and extends almost to the bottom edge of the image."
OBJ_CLS = "airplane"

OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---- fonts ----
def _font(size, bold=False):
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


F_TITLE = _font(26, bold=True)
F_BODY = _font(20)
F_SMALL = _font(17)

# ---- scale ----
SCALE = 1.5
img = Image.open(IMG).convert("RGB")
w, h = img.size
W, H = int(w * SCALE), int(h * SCALE)
img = img.resize((W, H), Image.LANCZOS)

# info bar height (prompt may wrap to 2 lines)
BAR = 128
canvas = Image.new("RGB", (W, H + BAR), (250, 250, 250))
canvas.paste(img, (0, BAR))

d = ImageDraw.Draw(canvas)
s = SCALE

# title line
d.text((16, 10), "GDINO Grounding — VRSBench referring val_expand", font=F_TITLE, fill=(20, 20, 20))
d.text((16, 48), f"Sample {SAMPLE_ID}   |   obj_cls = {OBJ_CLS}", font=F_BODY, fill=(40, 40, 40))

# prompt wrapped
words = PROMPT.split()
lines, cur = [], ""
for wd in words:
    if len(cur) + len(wd) + 1 <= 95:
        cur = (cur + " " + wd).strip()
    else:
        lines.append(cur)
        cur = wd
if cur:
    lines.append(cur)
y = 82
for ln in lines:
    d.text((16, y), f'Prompt: "{ln}"', font=F_SMALL, fill=(60, 60, 60))
    y += 24

# metric line
d.text((16, y + 2), f"IoU vs GT = {IOU:.4f}    latency = {LAT:.3f} s/image",
       font=F_BODY, fill=(10, 10, 10))

# legend
d.rectangle([W - 330, 14, W - 14, 62], outline=(180, 180, 180), width=1)
d.rectangle([W - 310, 22, W - 260, 40], outline=(0, 170, 0), width=4)
d.text((W - 250, 20), "GT box", font=F_SMALL, fill=(0, 120, 0))
d.rectangle([W - 310, 46, W - 260, 64], outline=(255, 0, 0), width=4)
d.text((W - 250, 44), "GDINO box", font=F_SMALL, fill=(180, 0, 0))

# boxes (scaled)
def box(b):
    return [int(b[0] * s), int(b[1] * s) + BAR, int(b[2] * s), int(b[3] * s) + BAR]


# GT green
gb = box(GT)
d.rectangle(gb, outline=(0, 170, 0), width=5)
d.text((gb[0] + 4, gb[1] - 24), "GT", font=F_SMALL, fill=(0, 120, 0))
# pred red
pb = box(SEL)
d.rectangle(pb, outline=(255, 0, 0), width=5)
d.text((pb[2] - 60, pb[3] + 2), "GDINO", font=F_SMALL, fill=(180, 0, 0))

out = OUT_DIR / "grounding_case_P1854_0047_airplane.png"
canvas.save(out)
print("saved:", out)

# also save a plain annotated copy without the info bar (figure-friendly)
canvas2 = img.copy()
d2 = ImageDraw.Draw(canvas2)
d2.rectangle(gb, outline=(0, 170, 0), width=5)
d2.rectangle(pb, outline=(255, 0, 0), width=5)
out2 = OUT_DIR / "grounding_case_P1854_0047_airplane_boxes_only.png"
canvas2.save(out2)
print("saved:", out2)
