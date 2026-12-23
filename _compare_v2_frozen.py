"""Compare current cascade output (v2) vs frozen 8/16 baseline; print per-sample deltas."""
import json

frozen = json.load(open("/home/asus/frozen_8_16/bench_segmentation_cascade.json"))
cur = json.load(open("/home/asus/bench_segmentation_cascade.json"))

fs = {r["idx"]: r for r in frozen["samples"]}
cs = {r["idx"]: r for r in cur["samples"]}

print("status frozen:", frozen["summary"]["status_counts"])
print("status cur   :", cur["summary"]["status_counts"])
print("mask_bbox_vs_gt frozen:", frozen["summary"]["mask_bbox_vs_gt"])
print("mask_bbox_vs_gt cur   :", cur["summary"]["mask_bbox_vs_gt"])

print("\nper-sample delta (cur vs frozen): box_max_px | score_delta | maskIoU")
for idx in sorted(fs):
    f, c = fs[idx], cs[idx]
    fb, cb = f.get("gdino_selected_box"), c.get("gdino_selected_box")
    if fb and cb and len(fb) == len(cb):
        bd = max(abs(a - b) for a, b in zip(fb, cb))
    else:
        bd = None
    sd = None
    if f.get("gdino_selected_score") is not None and c.get("gdino_selected_score") is not None:
        sd = c["gdino_selected_score"] - f["gdino_selected_score"]
    mi = (c.get("mask_vs_gt_iou"), f.get("mask_vs_gt_iou"))
    flag = "  <== box flip" if (bd is not None and bd > 0.5) else ""
    print(f"  [{idx:02d}] {c['image_id']:18s} boxΔ={bd if bd is None else round(bd,4)} "
          f"scoreΔ={sd if sd is None else round(sd,5)} maskIoU {mi[1]}->{mi[0]}{flag}")
