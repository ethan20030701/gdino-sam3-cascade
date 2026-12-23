#!/usr/bin/env python3
"""SAM3 stage-2 A/B runner — execute on the TEAMMATE environment.

Feeds the 30 fixed geometric prompts (our GDINO boxes) through your SAM3
worker and records its outputs. Requires nothing but a working sam3 env
(the same worker the repo already uses).

Usage:
    python run_stage2.py \
        --img-dir /path/to/VRSBench/Images_val \
        --python /home/tanlala/anaconda3/envs/sam3/bin/python

Produces (send both back):
    their_stage2_results.json
    stage2_masks/            (30 mask PNGs + 30 vis PNGs)
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-dir", required=True,
                    help="directory containing the VRSBench images (P0003_0002.png ...)")
    ap.add_argument("--python", required=True,
                    help="python of YOUR sam3 environment (conda env python)")
    ap.add_argument("--worker", default=str(
        here.parents[1] / "gdino_system" / "workers" / "sam3_worker.py"))
    ap.add_argument("--samples", default=str(here / "sam3_stage2_samples.json"))
    ap.add_argument("--out", default=str(here / "their_stage2_results.json"))
    ap.add_argument("--mask-dir", default=str(here / "stage2_masks"))
    args = ap.parse_args()

    samples = json.load(open(args.samples))["samples"]
    mask_dir = Path(args.mask_dir)
    mask_dir.mkdir(exist_ok=True)

    # env fingerprint
    env_info = {}
    for label, code in [
        ("python_version", "import sys; print(sys.version.split()[0])"),
        ("torch_version", "import torch; print(torch.__version__)"),
        ("gpu_name", "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO_CUDA')"),
    ]:
        try:
            env_info[label] = subprocess.run(
                [args.python, "-c", code], capture_output=True, text=True,
                timeout=60).stdout.strip()
        except Exception as e:  # noqa: BLE001
            env_info[label] = f"error: {e}"

    print(f"[stage2] env: {env_info}")
    print(f"[stage2] worker: {args.worker}")
    proc = subprocess.Popen(
        [args.python, args.worker],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=None, text=True, bufsize=1)  # worker logs visible on stderr

    def request(payload, timeout=300.0):
        proc.stdin.write(json.dumps(payload) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            return None
        return json.loads(line)

    t0 = time.time()
    pong = request({"action": "ping"}, timeout=60)
    assert pong and pong.get("status") == "ok", f"worker ping failed: {pong}"
    print(f"[stage2] worker alive (ping {time.time()-t0:.1f}s), starting 30 segments "
          f"(first one loads the model, ~30-60s)...")

    results = []
    for s in samples:
        mask_file = f"{s['idx']:02d}_{s['image_id']}.mask.png"
        vis_file = f"{s['idx']:02d}_{s['image_id']}.vis.png"
        resp = request({
            "action": "segment",
            "request_id": f"s2-{s['idx']:02d}",
            "image": str(Path(args.img_dir) / s["image_id"]),
            "box_cxcywh_norm": s["box_cxcywh_norm"],
            "output_mask": str(mask_dir / mask_file),
            "output_vis": str(mask_dir / vis_file),
        })
        rec = {
            "idx": s["idx"],
            "image_id": s["image_id"],
            "box_cxcywh_norm": s["box_cxcywh_norm"],
            "status": "ERROR" if resp is None else resp.get("status", "?"),
            "detail": resp.get("detail") if resp else "worker no response",
            "error": resp.get("error") if resp else "worker no response",
            "mask_file": mask_file if (resp and resp.get("mask_path")) else None,
        }
        if resp and resp.get("mask_path"):
            rec.update({
                "mask_score": resp.get("mask_score"),
                "mask_area_px": resp.get("mask_area"),
                "bbox_xyxy": resp.get("bbox_xyxy"),
                "status": "OK",
            })
        results.append(rec)
        print(f"[{s['idx']}/30] {s['image_id']}  {rec['status']}  "
              f"score={rec.get('mask_score')}  area={rec.get('mask_area_px')}")

    proc.stdin.write('{"action": "quit"}\n')
    proc.stdin.flush()
    proc.wait(timeout=30)

    out = {
        "task": "sam3_stage2_mask_ab",
        "environment": env_info,
        "num_samples": len(results),
        "results": results,
    }
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\n[stage2] done -> {args.out}")
    print(f"[stage2] masks -> {mask_dir}")
    print("[stage2] SEND BACK BOTH: their_stage2_results.json + stage2_masks/ folder")


if __name__ == "__main__":
    main()
