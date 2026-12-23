"""Compare post-fix cascade result vs frozen 8/16 baseline (drift check)."""
import json

frozen = json.load(open("/home/asus/frozen_8_16/bench_segmentation_cascade.json"))
postfix = json.load(open("/home/asus/bench_segmentation_cascade.json"))

print("=== status counts ===")
print("frozen :", frozen["summary"]["status_counts"])
print("postfix:", postfix["summary"]["status_counts"])

print("\n=== summary metrics ===")
for k in ("mask_bbox_vs_gt", "grounding_iou_vs_gt", "mean_total_latency_s"):
    print(f"{k:24s} frozen={frozen['summary'].get(k)}  postfix={postfix['summary'].get(k)}")

fs = {r["idx"]: r for r in frozen["samples"]}
ps = {r["idx"]: r for r in postfix["samples"]}

print("\n=== per-sample drift (gdino box / score / mask) ===")
drift = 0
for idx in sorted(fs):
    f, p = fs[idx], ps[idx]
    same_status = f["status"] == p["status"]
    same_box = f.get("gdino_selected_box") == p.get("gdino_selected_box")
    same_score = f.get("gdino_selected_score") == p.get("gdino_selected_score")
    same_mask = (f.get("sam3_mask_score") == p.get("sam3_mask_score")
                 and f.get("mask_vs_gt_iou") == p.get("mask_vs_gt_iou"))
    if not (same_status and same_box and same_score and same_mask):
        drift += 1
        print(f"  [{idx:02d}] {f['image_id']} status {f['status']}->{p['status']} "
              f"box {f.get('gdino_selected_box')}->{p.get('gdino_selected_box')} "
              f"score {f.get('gdino_selected_score')}->{p.get('gdino_selected_score')} "
              f"maskIoU {f.get('mask_vs_gt_iou')}->{p.get('mask_vs_gt_iou')}")

print(f"\nsamples with any drift: {drift}/{len(fs)}")
print("DRIFT CHECK:", "PASS (zero drift)" if drift == 0 else "FAIL")
