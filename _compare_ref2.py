"""Proper comparison: today's cascade selected box vs 8/16 referring benchmark selected box."""
import json

ref = json.load(open("/home/asus/frozen_8_16/bench_referring.json"))
casc = json.load(open("/home/asus/bench_segmentation_cascade.json"))

samples = ref["samples"]
print("ref sample[0]:", json.dumps(samples[0], ensure_ascii=False)[:400])

# find the selected-box field in ref
sel_key = None
for k in ("selected_box", "selected_box_xyxy", "sel_box", "box_xyxy"):
    if samples and samples[0].get(k):
        sel_key = k
        break
print("selected box key:", sel_key)

ref_sel = {}
for s in samples:
    img = s.get("image_id") or s.get("image") or s.get("img_id")
    b = s.get(sel_key) if sel_key else None
    if b:
        ref_sel[img] = b

casc_sel = {r["image_id"]: r.get("gdino_selected_box") for r in casc["samples"]}

print(f"\ncomparing {len(ref_sel)} reference selected boxes vs cascade")
max_d = 0.0
flips = 0
for img, rb in sorted(ref_sel.items()):
    cb = casc_sel.get(img)
    if not cb:
        print(f"  {img}: no cascade box")
        continue
    d = max(abs(a - b2) for a, b2 in zip(rb, cb))
    max_d = max(max_d, d)
    if d > 0.05:
        flips += 1
        print(f"  {img}: ref={[round(v,2) for v in rb]} today={[round(v,2) for v in cb]} max_delta={d:.3f}")
print(f"\nmax box delta: {max_d:.4f} px; boxes differing >0.05px: {flips}")
print("PASS (GDINO selected box stable within 0.05px)" if flips == 0 else "INSPECT")
