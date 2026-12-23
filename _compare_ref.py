"""Compare today's cascade GDINO boxes vs frozen bench_referring.json (30-sample GDINO-only baseline)."""
import json

ref = json.load(open("/home/asus/frozen_8_16/bench_referring.json"))
casc = json.load(open("/home/asus/bench_segmentation_cascade.json"))

# bench_referring.json structure: list of records with image_id, selected_box_xyxy?
print("ref type:", type(ref).__name__)
if isinstance(ref, dict):
    print("ref keys:", list(ref.keys())[:10])
    ref = ref.get("samples") or ref.get("results") or []
elif isinstance(ref, list):
    print("ref[0] keys:", list(ref[0].keys()) if ref else None)

# cascade samples have idx/image_id/gdino_selected_box
by_img = {}
for r in casc["samples"]:
    by_img.setdefault(r["image_id"], []).append(r["gdino_selected_box"])

# find how ref records map image->box
def ref_box(r):
    for k in ("selected_box_xyxy", "box_xyxy", "boxes_xyxy", "selected_box"):
        if r.get(k):
            v = r[k]
            return v[0] if isinstance(v[0], list) else v
    return None

diffs = 0
for r in ref:
    img = r.get("image_id") or r.get("image") or ""
    b = ref_box(r)
    if not b or img not in by_img:
        continue
    cb = by_img[img][0]
    if cb != b:
        diffs += 1
        d = [round(abs(a - c), 4) for a, c in zip(b, cb)] if len(b) == len(cb) else None
        print(f"  {img}: ref={b} today={cb} delta={d}")

print(f"\nimages compared with box diffs: {diffs}")
