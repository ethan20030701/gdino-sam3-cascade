"""Compare post-fix seg_aux_100 vs frozen 8/16 baseline."""
import json

frozen = json.load(open("/home/asus/frozen_8_16/bench_seg_aux_100.json"))
cur = json.load(open("/home/asus/bench_seg_aux_100.json"))

print("=== status counts ===")
print("frozen :", frozen["summary"]["status_counts"])
print("postfix:", cur["summary"]["status_counts"])

print("\n=== summary metrics (frozen vs postfix) ===")
for k in ("P1_completion_rate", "P2_valid_mask_rate", "P6_mismatch_count"):
    print(f"{k:22s} frozen={frozen['summary'].get(k)}  postfix={cur['summary'].get(k)}")
for k in ("P3_gdino", "P4_mask_vs_gt", "P5_mask_vs_prompt", "P7_mask_score"):
    print(f"{k:22s} frozen={frozen['summary'].get(k)}  postfix={cur['summary'].get(k)}")

print("\n=== per-sample gdino_iou diff (nonzero count) ===")
fs = {r["idx"]: r for r in frozen["samples"]}
cs = {r["idx"]: r for r in cur["samples"]}
diffs = 0
for idx in sorted(fs):
    f, c = fs[idx], cs[idx]
    if f["gdino_iou_vs_gt"] != c["gdino_iou_vs_gt"] or f["status"] != c["status"]:
        diffs += 1
        print(f"  [{idx:03d}] {c['image_id']} {f['status']}->{c['status']} "
              f"gdIoU {f['gdino_iou_vs_gt']}->{c['gdino_iou_vs_gt']} "
              f"maskIoU {f.get('mask_bbox_vs_gt_iou')}->{c.get('mask_bbox_vs_gt_iou')}")
print(f"samples with any diff: {diffs}/{len(fs)}")
