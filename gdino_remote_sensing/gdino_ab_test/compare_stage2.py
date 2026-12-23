#!/usr/bin/env python
"""SAM3 stage-2 A/B comparison: our SAM3 outputs vs teammate's.

Criteria per sample:
  status       both OK
  score        |delta| <= 0.02            (bf16 across GPU archs)
  bbox         IoU >= 0.99
  mask (opt.)  IoU >= 0.99  (needs --ours-mask-dir and --theirs-mask-dir)

Usage:
    python compare_stage2.py --ours our_stage2_results.json --theirs their_stage2_results.json \
        [--ours-mask-dir /home/asus/cascade_masks] [--theirs-mask-dir stage2_masks]

Exit code 0 = all PASS, 1 = any FAIL/missing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

SCORE_TOL = 0.02
BBOX_IOU_MIN = 0.99
MASK_IOU_MIN = 0.99


def iou(a, b):
    if not a or not b:
        return 0.0
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def mask_iou(p1: Path, p2: Path) -> float | None:
    try:
        import numpy as np
        from PIL import Image
    except ImportError:
        return None
    if not (p1.is_file() and p2.is_file()):
        return None
    m1 = np.array(Image.open(p1).convert("L")) > 127
    m2 = np.array(Image.open(p2).convert("L")) > 127
    if m1.shape != m2.shape:
        return None
    inter = int((m1 & m2).sum())
    union = int((m1 | m2).sum())
    return inter / union if union else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", required=True)
    ap.add_argument("--theirs", required=True)
    ap.add_argument("--ours-mask-dir")
    ap.add_argument("--theirs-mask-dir")
    args = ap.parse_args()

    ours = {r["idx"]: r for r in json.load(open(args.ours))["results"]}
    theirs = {r["idx"]: r for r in json.load(open(args.theirs))["results"]}
    env = json.load(open(args.theirs)).get("environment", {})
    if env:
        print("teammate env:", json.dumps(env))

    n_pass = n_fail = 0
    score_ds, bbox_ious, mask_ious = [], [], []
    for idx in sorted(ours):
        o, t = ours[idx], theirs.get(idx)
        print(f"[{idx:02d}] {o['image_id']:<18s}", end="")
        if t is None:
            print("MISSING theirs"); n_fail += 1; continue
        if o["status"] != "OK" or t["status"] != "OK":
            print(f"STATUS ours={o['status']} theirs={t['status']}")
            n_fail += 1
            continue
        ds = abs((o.get("mask_score") or 0) - (t.get("mask_score") or 0))
        bi = iou(o.get("bbox_xyxy"), t.get("bbox_xyxy"))
        ao, at = o.get("mask_area_px") or 0, t.get("mask_area_px") or 0
        rel_area = abs(ao - at) / max(ao, at, 1)
        mi = None
        if args.ours_mask_dir and args.theirs_mask_dir and o.get("mask_file"):
            mi = mask_iou(Path(args.ours_mask_dir) / o["mask_file"],
                          Path(args.theirs_mask_dir) / o["mask_file"])
        score_ds.append(ds); bbox_ious.append(bi)
        if mi is not None:
            mask_ious.append(mi)
        ok = ds <= SCORE_TOL and bi >= BBOX_IOU_MIN and (mi is None or mi >= MASK_IOU_MIN)
        n_pass += ok; n_fail += (not ok)
        extra = f" maskIoU={mi:.4f}" if mi is not None else ""
        print(f"{'PASS' if ok else 'FAIL'} |dscore|={ds:.4f} bboxIoU={bi:.4f} "
              f"area {ao}vs{at}(rel{rel_area:.3f}){extra}")

    print(f"\n===== STAGE2 SUMMARY =====")
    print(f"pass {n_pass}/{len(ours)}  fail {n_fail}")
    if score_ds:
        print(f"score |delta|: max={max(score_ds):.4f} mean={sum(score_ds)/len(score_ds):.4f} (tol {SCORE_TOL})")
        print(f"bbox IoU: min={min(bbox_ious):.4f} mean={sum(bbox_ious)/len(bbox_ious):.4f} (min {BBOX_IOU_MIN})")
    if mask_ious:
        print(f"mask IoU: min={min(mask_ious):.4f} mean={sum(mask_ious)/len(mask_ious):.4f} (min {MASK_IOU_MIN})")
    print("VERDICT:", "CONSISTENT" if n_fail == 0 else "INCONSISTENT — see FAIL rows")
    sys_exit = 0 if n_fail == 0 else 1
    raise SystemExit(sys_exit)


if __name__ == "__main__":
    main()
