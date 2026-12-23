"""Smoke test: fresh sam3 venv (from lock) + robust client + worker self-heal.

Temporary validation artifact for the v1.0-postfix release check.
Run under the GDINO venv (client lives there); worker runs with the fresh
SAM3 venv's python (/tmp/sam3_fresh_venv).
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/mnt/c/Users/asus/Desktop/gdino_remote_sensing_baseline/gdino_remote_sensing")

from gdino_system.adapters.sam3_worker_client import Sam3WorkerClient  # noqa: E402

FRESH_PY = "/home/asus/tmp_sam3_fresh_venv/bin/python"
WORKER = ("/mnt/c/Users/asus/Desktop/gdino_remote_sensing_baseline/"
          "gdino_remote_sensing/gdino_system/workers/sam3_worker.py")
IMG = Path("/home/asus/vrs_bench_imgs/P0003_0002.png")

print("== test 1: plain worker stdin protocol with fresh venv python ==")
import subprocess
inp = json.dumps({"action": "ping"}) + "\n" + json.dumps({
    "action": "segment", "request_id": "fresh-stdin",
    "image": str(IMG), "box_cxcywh_norm": [0.8888, 0.8543, 0.0665, 0.0907],
    "output_mask": "/tmp/fresh_stdin_mask.png",
    "output_vis": "/tmp/fresh_stdin_vis.png",
}) + "\n" + json.dumps({"action": "quit"}) + "\n"
p = subprocess.run([FRESH_PY, WORKER], input=inp, capture_output=True, text=True, timeout=240)
print("stdin-protocol exit:", p.returncode)
for line in p.stdout.strip().splitlines():
    obj = json.loads(line)
    if obj.get("action") is None:
        print("  ->", {k: obj.get(k) for k in ("status", "mask_score", "mask_area", "request_id", "detail")})

print("== test 2: robust client (fresh venv python) + crash self-heal ==")
w = Sam3WorkerClient(FRESH_PY, WORKER, stderr_path="/tmp/fresh_smoke_stderr.log", timeout_s=120.0)
w.start()
r = w.request({"action": "ping"})
print("PING ->", r)

r = w.request({
    "action": "segment", "request_id": "fresh-2",
    "image": str(IMG), "box_cxcywh_norm": [0.8888, 0.8543, 0.0665, 0.0907],
    "output_mask": "/tmp/fresh_client_mask.png",
    "output_vis": "/tmp/fresh_client_vis.png",
}, timeout_s=150.0)
print("SEGMENT ->", {k: r.get(k) for k in ("status", "mask_score", "mask_area", "request_id", "detail")} if r else None)

pid = w._proc.pid
w._proc.kill()
time.sleep(1.0)
print(f"killed worker pid={pid}, is_running={w.is_running}")
r2 = w.request({"action": "ping"}, timeout_s=30.0)
print("PING AFTER CRASH ->", r2)
w.stop()
print("SMOKE DONE")
