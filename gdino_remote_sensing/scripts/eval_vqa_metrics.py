#!/usr/bin/env python3
"""VRSBench VQA evaluation — normalized exact-match accuracy.

Follows the official VRSBench protocol:
  - Full denominator (missing/unsupported = wrong)
  - Type-specific normalization for both prediction and GT
  - Per-type accuracy breakdown
  - Official 10-category aggregation (image + rural_or_urban → scene type)

Usage:
    # Full EVAL (37,409 denominator)
    python scripts/eval_vqa_metrics.py \
        --pred results/vqa_full/vqa_results.jsonl \
        --gt /home/tanlala/训练集和测试集/VRSBench_EVAL_vqa.json \
        --out-dir results/vqa_full

    # Subset evaluation (correct denominator from GT ID list)
    python scripts/eval_vqa_metrics.py \
        --pred results/vqa_pilot_100/vqa_results.jsonl \
        --gt /home/tanlala/训练集和测试集/VRSBench_EVAL_vqa.json \
        --gt-ids test_sets/vqa/vqa_pilot_100_ids.json \
        --out-dir results/vqa_pilot_100

    # Single-type evaluation
    python scripts/eval_vqa_metrics.py \
        --pred results/vqa_eval_quantity_6374/vqa_results.jsonl \
        --gt /home/tanlala/训练集和测试集/VRSBench_EVAL_vqa.json \
        --type "object quantity" \
        --out-dir results/vqa_eval_quantity_6374
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

# Add project root for normalizer import
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.vqa_normalizers import normalize_answer  # noqa: E402

# ---------------------------------------------------------------------------
# Official 10-category aggregation
# ---------------------------------------------------------------------------
def official_type(raw_type: str) -> str:
    """Map raw 12 types to official 10-category aggregation.

    Official eval_vqa_gpt.ipynb:
        if q_type == "image":          q_type = "scene type"
        if q_type == "rural or urban": q_type = "scene type"
    """
    if raw_type in ("image", "rural or urban"):
        return "scene type"
    return raw_type

OFFICIAL_10_TYPES = [
    "object existence",
    "object quantity",
    "object position",
    "object category",
    "scene type",        # aggregated: scene type + image + rural or urban
    "object color",
    "object shape",
    "object size",
    "reasoning",
    "object direction",
]

OFFICIAL_SCENE_COMPONENTS = ["scene type", "image", "rural or urban"]

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_predictions(path: Path) -> Dict[str, Dict[str, Any]]:
    """Load vqa_results.jsonl, indexed by question_id (string key)."""
    preds: Dict[str, Dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            qid = str(rec.get("question_id", ""))
            if qid in preds:
                print(f"WARNING: duplicate question_id '{qid}' in predictions")
            preds[qid] = rec
    return preds


def load_ground_truth(path: Path, gt_ids: Optional[Set[str]] = None) -> Dict[str, Dict[str, Any]]:
    """Load VRSBench_EVAL_vqa.json, indexed by question_id.

    If gt_ids is provided, only include entries whose question_id is in the set.
    """
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    gt: Dict[str, Dict[str, Any]] = {}
    for item in data:
        qid = str(item["question_id"])
        if gt_ids is not None and qid not in gt_ids:
            continue
        if qid in gt:
            print(f"WARNING: duplicate question_id '{qid}' in GT")
        gt[qid] = item
    return gt


def load_gt_ids(ids_path: Path) -> Set[str]:
    """Load question IDs from a JSON file.

    Supports formats:
      - {"question_ids": [1, 2, 3, ...]}   (pilot format)
      - {"ids": [0, 1, 2, ...]}             (dev manifest format)
    """
    with ids_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if "question_ids" in data:
        return set(str(x) for x in data["question_ids"])
    if "ids" in data:
        return set(str(x) for x in data["ids"])

    # Assume it's a flat list of IDs
    if isinstance(data, list):
        return set(str(x) for x in data)

    raise ValueError(f"Cannot parse GT IDs from {ids_path}: unknown format. "
                     f"Expected keys: 'question_ids' or 'ids', or a flat list.")


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(
    preds: Dict[str, Dict[str, Any]],
    gt: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute normalized exact-match accuracy.

    Reports both:
      - 12 raw-type diagnostics
      - 10 official-category aggregation
    """
    # ================================================================
    # Match predictions to GT
    # ================================================================
    pred_ids = set(preds.keys())
    gt_ids = set(gt.keys())
    matched = pred_ids & gt_ids
    unknown = pred_ids - gt_ids
    missing = gt_ids - pred_ids

    # ================================================================
    # Per-type accumulators (raw 12 types)
    # ================================================================
    raw_types = sorted(set(gt[qid]["type"] for qid in gt_ids))
    raw_per_type: Dict[str, Dict[str, Any]] = {
        t: {"total": 0, "predicted": 0, "correct_raw": 0, "correct_norm": 0,
            "errors": [], "coverage": 0.0,
            "accuracy_raw_full": 0.0, "accuracy_norm_full": 0.0,
            "accuracy_norm_supported": 0.0}
        for t in raw_types
    }

    total_correct_raw = 0
    total_correct_norm = 0
    total_evaluated = 0
    failed_count = 0
    empty_count = 0

    for qid in sorted(matched):
        g = gt[qid]
        p = preds[qid]
        qtype = g["type"]
        gt_answer = g["ground_truth"]
        pred_answer = p.get("answer", "").strip()

        raw_per_type[qtype]["total"] += 1
        total_evaluated += 1

        if p.get("status") != "success":
            failed_count += 1
            raw_per_type[qtype]["errors"].append({
                "question_id": qid,
                "question": g["question"][:120],
                "gt": gt_answer,
                "pred": pred_answer,
                "error": p.get("error", "non-success status"),
            })
            continue

        if not pred_answer:
            empty_count += 1
            raw_per_type[qtype]["errors"].append({
                "question_id": qid,
                "question": g["question"][:120],
                "gt": gt_answer,
                "pred": "(empty)",
                "error": "empty_answer",
            })
            continue

        raw_per_type[qtype]["predicted"] += 1

        # Raw exact match
        if pred_answer.lower() == gt_answer.lower():
            raw_per_type[qtype]["correct_raw"] += 1
            total_correct_raw += 1

        # Normalized exact match
        norm_pred = normalize_answer(pred_answer, qtype)
        norm_gt = normalize_answer(gt_answer, qtype)
        correct = norm_pred == norm_gt

        if correct:
            raw_per_type[qtype]["correct_norm"] += 1
            total_correct_norm += 1
        elif len(raw_per_type[qtype]["errors"]) < 5:
            raw_per_type[qtype]["errors"].append({
                "question_id": qid,
                "question": g["question"][:120],
                "gt_raw": gt_answer,
                "gt_norm": norm_gt,
                "pred_raw": pred_answer[:80],
                "pred_norm": norm_pred,
            })

    # Account for missing predictions (full denominator)
    for t in raw_types:
        total_gt_for_type = sum(1 for qid in gt_ids if gt[qid]["type"] == t)
        raw_per_type[t]["total"] = total_gt_for_type

    # Compute raw-type accuracies
    total_gt = len(gt)
    for t in raw_types:
        td = raw_per_type[t]
        total = max(td["total"], 1)
        td["accuracy_raw_full"] = round(td["correct_raw"] / total, 4)
        td["accuracy_norm_full"] = round(td["correct_norm"] / total, 4)
        td["accuracy_norm_supported"] = (
            round(td["correct_norm"] / max(td["predicted"], 1), 4)
            if td["predicted"] > 0 else 0.0
        )
        td["coverage"] = round(td["predicted"] / total, 4) if total > 0 else 0.0

    overall_raw = total_correct_raw / max(total_gt, 1)
    overall_norm = total_correct_norm / max(total_gt, 1)

    # ================================================================
    # Official 10-category aggregation
    # ================================================================
    official_per_type: Dict[str, Dict[str, Any]] = {}

    for t in OFFICIAL_10_TYPES:
        official_per_type[t] = {
            "total": 0, "predicted": 0, "correct_raw": 0, "correct_norm": 0,
            "errors": [], "coverage": 0.0,
            "accuracy_raw_full": 0.0, "accuracy_norm_full": 0.0,
            "accuracy_norm_supported": 0.0,
        }

    # Aggregate component stats
    for raw_t in raw_types:
        off_t = official_type(raw_t)
        rd = raw_per_type[raw_t]
        od = official_per_type[off_t]
        for k in ("total", "predicted", "correct_raw", "correct_norm"):
            od[k] += rd[k]
        od["errors"].extend(rd["errors"][:5])  # limit errors to 5 per official type

    # Compute official accuracies
    for t in OFFICIAL_10_TYPES:
        od = official_per_type[t]
        total = max(od["total"], 1)
        od["accuracy_raw_full"] = round(od["correct_raw"] / total, 4)
        od["accuracy_norm_full"] = round(od["correct_norm"] / total, 4)
        od["accuracy_norm_supported"] = (
            round(od["correct_norm"] / max(od["predicted"], 1), 4)
            if od["predicted"] > 0 else 0.0
        )
        od["coverage"] = round(od["predicted"] / total, 4) if total > 0 else 0.0

    # Overall is the same (denominator unchanged by aggregation)
    official_overall = {
        "raw_exact_match": round(overall_raw, 4),
        "normalized_exact_match": round(overall_norm, 4),
        "total_gt": total_gt,
        "correct_raw": total_correct_raw,
        "correct_norm": total_correct_norm,
    }

    # ================================================================
    # Scene component breakdown
    # ================================================================
    scene_breakdown = {}
    for t in OFFICIAL_SCENE_COMPONENTS:
        if t in raw_per_type:
            d = raw_per_type[t]
            scene_breakdown[t] = {
                "total": d["total"],
                "correct_raw": d["correct_raw"],
                "correct_norm": d["correct_norm"],
                "accuracy_raw_full": d["accuracy_raw_full"],
                "accuracy_norm_full": d["accuracy_norm_full"],
            }

    return {
        "benchmark": "VRSBench-VQA",
        "model": "Qwen2.5-VL-7B-Instruct",
        "num_gt": total_gt,
        "num_predictions": len(preds),
        "num_matched": len(matched),
        "num_unknown_ids": len(unknown),
        "num_missing_ids": len(missing),
        "num_failed": failed_count,
        "num_empty": empty_count,

        # Raw 12-type metrics
        "overall": {
            "raw_exact_match": round(overall_raw, 4),
            "normalized_exact_match": round(overall_norm, 4),
            "total_gt": total_gt,
            "correct_raw": total_correct_raw,
            "correct_norm": total_correct_norm,
        },
        "per_type": {t: {
            k: v for k, v in raw_per_type[t].items()
            if k != "errors"
        } for t in raw_per_type},
        "per_type_example_errors": {t: raw_per_type[t]["errors"][:5] for t in raw_per_type},

        # Official 10-category metrics
        "official_10_overall": official_overall,
        "official_10_per_type": {t: {
            k: v for k, v in official_per_type[t].items()
            if k != "errors"
        } for t in OFFICIAL_10_TYPES},
        "official_10_example_errors": {t: official_per_type[t]["errors"][:5] for t in OFFICIAL_10_TYPES},

        # Scene component breakdown
        "scene_breakdown": scene_breakdown,

        "unknown_ids": sorted(unknown)[:20],
        "missing_ids": sorted(missing)[:20],
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def print_report(results: Dict[str, Any]) -> None:
    """Print evaluation summary to stdout."""
    ov = results["overall"]
    print(f"\nOverall (raw 12-type):")
    print(f"  Raw exact match:     {ov['raw_exact_match']:.4f}")
    print(f"  Normalized exact:    {ov['normalized_exact_match']:.4f}")
    print(f"  Total GT:            {results['num_gt']}")
    print(f"  Predictions:         {results['num_predictions']}")
    print(f"  Matched:             {results['num_matched']}")
    print(f"  Unknown IDs:         {results['num_unknown_ids']}")
    print(f"  Missing IDs:         {results['num_missing_ids']}")
    print(f"  Failed:              {results['num_failed']}")
    print(f"  Empty:               {results['num_empty']}")

    print(f"\nPer-type (raw 12):")
    print(f"{'Type':<22s} {'Total':>6s} {'Pred':>6s} {'Raw':>8s} {'Norm':>8s} {'Supp':>8s} {'Cov':>6s}")
    print("-" * 70)
    for t in results["per_type"]:
        ta = results["per_type"][t]
        print(f"{t:<22s} {ta['total']:>6d} {ta['predicted']:>6d} "
              f"{ta['accuracy_raw_full']:>8.4f} {ta['accuracy_norm_full']:>8.4f} "
              f"{ta['accuracy_norm_supported']:>8.4f} {ta['coverage']:>6.1%}")

    # Official 10-category
    if "official_10_per_type" in results:
        print(f"\nOfficial 10-category aggregation:")
        print(f"{'Type':<22s} {'Total':>6s} {'Pred':>6s} {'Norm':>8s} {'Coverage':>8s}")
        print("-" * 58)
        for t in results["official_10_per_type"]:
            ta = results["official_10_per_type"][t]
            if ta["total"] == 0:
                continue
            print(f"{t:<22s} {ta['total']:>6d} {ta['predicted']:>6d} "
                  f"{ta['accuracy_norm_full']:>8.4f} {ta['coverage']:>7.1%}")

    # Scene breakdown
    if "scene_breakdown" in results:
        print(f"\nScene breakdown:")
        for t, d in results["scene_breakdown"].items():
            print(f"  {t:<22s}  N={d['total']:>5d}  Norm EM={d['accuracy_norm_full']:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="VRSBench VQA evaluation")
    parser.add_argument("--pred", type=Path, required=True,
                        help="Path to vqa_results.jsonl")
    parser.add_argument("--gt", type=Path, required=True,
                        help="Path to VRSBench_EVAL_vqa.json")
    parser.add_argument("--gt-ids", type=Path, default=None,
                        help="Path to JSON file with question IDs to evaluate "
                             "(correct subset denominator). Supports formats: "
                             "{\"question_ids\":[...]}, {\"ids\":[...]}, or flat list.")
    parser.add_argument("--type", type=str, default=None,
                        help="Evaluate only a specific raw question type "
                             "(e.g. 'object quantity'). GT is filtered accordingly.")
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="Output directory for vqa_metrics.json")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Load GT IDs if specified
    gt_ids: Optional[Set[str]] = None
    if args.gt_ids:
        gt_ids = load_gt_ids(args.gt_ids)
        print(f"Loaded {len(gt_ids)} GT IDs from {args.gt_ids}")

    print(f"Loading predictions: {args.pred}")
    preds = load_predictions(args.pred)
    print(f"  -> {len(preds)} prediction records")

    print(f"Loading GT: {args.gt}")
    gt = load_ground_truth(args.gt, gt_ids=gt_ids)

    # Type filter
    if args.type:
        gt = {qid: g for qid, g in gt.items() if g["type"] == args.type}
        print(f"  -> {len(gt)} GT records (filtered by type='{args.type}')")
    else:
        print(f"  -> {len(gt)} GT records")

    print("\n--- Evaluating ---")
    results = evaluate(preds, gt)
    print_report(results)

    # Save
    metrics_path = args.out_dir / "vqa_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nMetrics saved -> {metrics_path}")


if __name__ == "__main__":
    main()