#!/usr/bin/env python
"""A/B comparison tool for GDINO grounding results.

Compares our RTX 5060 (fallback) results against a teammate's reference run
on the same 30 VRSBench referring samples. Computes per-sample box IoU,
score difference, and top-1 agreement.

Usage:
    # After both sides produce JSON files in the expected format:
    python scripts/compare_ab.py --ours results_ours.json --theirs results_theirs.json

Input format (both files must be a JSON object with a "samples" array):
[
  {
    "image_id": "P0003_0002.png",
    "question": "...",
    "obj_cls": "vehicle",
    "selected_box": [x1, y1, x2, y2],      # pixel xyxy, required
    "selected_score": 0.543,                 # float, required
    "status": "success",                     # optional
    ...
  },
  ...
]

Output: printed summary + optional JSON report with --output flag.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import List, Optional


def iou(a: List[float], b: List[float]) -> float:
    if not a or not b:
        return 0.0
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = (a[2] - a[0]) * (a[3] - a[1])
    bb = (b[2] - b[0]) * (b[3] - b[1])
    union = aa + bb - inter
    return inter / union if union > 0 else 0.0


def load_samples(path: Path) -> List[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "samples" in data:
        return data["samples"]
    if isinstance(data, list):
        return data
    raise ValueError(f"Expected list or dict with 'samples' key, got {type(data)}")


def key_for(sample: dict) -> str:
    """Generate a unique key per sample for matching."""
    # Use image_id + question as key (question may differ slightly in whitespace)
    q = sample.get("question", "").strip()
    return f"{sample['image_id']}|{q}"


def main():
    ap = argparse.ArgumentParser(description="A/B compare GDINO grounding results")
    ap.add_argument("--ours", type=Path, required=True,
                    help="Our results JSON (from benchmark_referring.py)")
    ap.add_argument("--theirs", type=Path, required=True,
                    help="Teammate's results JSON")
    ap.add_argument("--output", type=Path, default=None,
                    help="Write detailed JSON report to this path")
    ap.add_argument("--iou-threshold", type=float, default=0.50,
                    help="IoU threshold for 'matching' verdict (default: 0.50)")
    args = ap.parse_args()

    ours = load_samples(args.ours)
    theirs = load_samples(args.theirs)

    print(f"Loaded: ours={len(ours)} samples, theirs={len(theirs)} samples")

    # Build lookup by key
    theirs_map = {}
    for s in theirs:
        theirs_map[key_for(s)] = s

    matched = 0
    unmatched_ours = 0
    ious = []
    score_diffs = []
    top1_agree = 0
    top1_total = 0
    details = []

    for s_our in ours:
        key = key_for(s_our)
        s_their = theirs_map.get(key)

        if s_their is None:
            unmatched_ours += 1
            details.append({
                "image_id": s_our["image_id"],
                "question": s_our.get("question", ""),
                "status": "unmatched",
            })
            continue

        matched += 1
        box_our = s_our.get("selected_box") or s_our.get("selected_box_xyxy")
        box_their = s_their.get("selected_box") or s_their.get("selected_box_xyxy")
        score_our = s_our.get("selected_score", 0.0)
        score_their = s_their.get("selected_score", 0.0)

        v = iou(box_our, box_their) if (box_our and box_their) else 0.0
        sd = abs(score_our - score_their)

        ious.append(v)
        score_diffs.append(sd)
        top1_total += 1
        if v >= args.iou_threshold:
            top1_agree += 1

        # Check for no_prediction (either side returned no box)
        our_status = s_our.get("status", "")
        their_status = s_their.get("status", "")
        either_no_pred = (our_status == "no_prediction" or not box_our
                          or their_status == "no_prediction" or not box_their)

        if either_no_pred:
            match_status = "NO_PRED"
        elif v >= args.iou_threshold:
            match_status = "MATCH"
        else:
            match_status = "MISMATCH"

        details.append({
            "image_id": s_our["image_id"],
            "question": s_our.get("question", "")[:80],
            "obj_cls": s_our.get("obj_cls", ""),
            "status": match_status,
            "our_box": box_our,
            "their_box": box_their,
            "box_iou": round(v, 4),
            "our_score": round(score_our, 4),
            "their_score": round(score_their, 4),
            "score_diff": round(sd, 4),
        })
        print(f"  [{match_status}] {s_our['image_id']:20s}  IoU={v:.3f}  "
              f"|Δscore|={sd:.3f}  our_score={score_our:.3f}  their_score={score_their:.3f}")

    # Summary
    n = len(ious)
    print(f"\n{'='*70}")
    print(f"MATCHED:    {matched} / {len(ours)}")
    print(f"UNMATCHED:  {unmatched_ours} (samples only in ours, not found in theirs)")
    print(f"{'='*70}")
    if n > 0:
        agreement_pct = top1_agree / top1_total * 100
        print(f"Top-1 box agreement (IoU >= {args.iou_threshold}): "
              f"{top1_agree}/{top1_total} = {agreement_pct:.1f}%")
        print(f"Box IoU:   mean={statistics.mean(ious):.4f}  "
              f"median={statistics.median(ious):.4f}  "
              f"min={min(ious):.4f}  max={max(ious):.4f}")
        print(f"|Δ score|: mean={statistics.mean(score_diffs):.4f}  "
              f"median={statistics.median(score_diffs):.4f}  "
              f"max={max(score_diffs):.4f}")

        # Multi-threshold IoU breakdown
        IOU_THRESHOLDS = [0.99, 0.95, 0.90, 0.75, 0.50]
        print(f"\nIoU tier breakdown ({n} matched samples):")
        for thr in IOU_THRESHOLDS:
            cnt = sum(1 for v in ious if v >= thr)
            bar = "█" * cnt + "░" * (n - cnt)
            print(f"  IoU >= {thr:.2f} : {cnt:2d}/{n}  {bar}")

        # Diagnosis hints
        print(f"\n--- Diagnosis ---")
        if agreement_pct >= 95:
            print("Highly consistent — current environment reproduces teammate results.")
            print("The 46.67% Recall@0.50 is confirmed as an expected baseline value.")
        elif agreement_pct >= 80:
            print("Minor differences detected. Review MISMATCH samples above.")
            print("Small score diffs are expected from floating-point CUDA vs PyTorch MSDA.")
        else:
            print("Significant divergence — investigate differences between environments.")
            print("  Check: (1) same 30 samples? (2) same config & weights? "
                  "(3) same postprocess (adjusted_scores + pick_final_box)?")

    # Write detailed report
    iou_tiers = {}
    if n > 0:
        for thr in IOU_THRESHOLDS:
            iou_tiers[str(thr)] = sum(1 for v in ious if v >= thr)

    if args.output:
        report = {
            "summary": {
                "ours_file": str(args.ours),
                "theirs_file": str(args.theirs),
                "matched": matched,
                "unmatched_ours": unmatched_ours,
                "top1_agreement_pct": round(top1_agree / max(top1_total, 1) * 100, 2),
                "mean_box_iou": round(statistics.mean(ious), 4) if ious else None,
                "median_box_iou": round(statistics.median(ious), 4) if ious else None,
                "min_box_iou": round(min(ious), 4) if ious else None,
                "max_box_iou": round(max(ious), 4) if ious else None,
                "mean_score_diff": round(statistics.mean(score_diffs), 4) if score_diffs else None,
                "max_score_diff": round(max(score_diffs), 4) if score_diffs else None,
                "iou_tiers": {thr: cnt for thr, cnt in iou_tiers.items()},
            },
            "samples": details,
        }
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nDetailed report saved: {args.output}")


if __name__ == "__main__":
    main()
