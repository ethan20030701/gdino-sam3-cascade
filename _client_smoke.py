"""Smoke test for the robust Sam3WorkerClient (run in GDINO venv)."""
import sys
from pathlib import Path

sys.path.insert(0, "/mnt/c/Users/asus/Desktop/gdino_remote_sensing_baseline/gdino_remote_sensing")

from gdino_system.adapters.sam3_worker_client import Sam3WorkerClient  # noqa: E402

PY = "/home/asus/venvs/sam3/bin/python"
WORKER = "/mnt/c/Users/asus/Desktop/gdino_remote_sensing_baseline/gdino_remote_sensing/gdino_system/workers/sam3_worker.py"
IMG = Path("/home/asus/vrs_bench_imgs/P0003_0002.png")
if not IMG.exists():
    imgs = sorted(Path("/home/asus/vrs_bench_imgs").glob("*.png"))
    IMG = imgs[0] if imgs else None

w = Sam3WorkerClient(PY, WORKER, stderr_path="/tmp/client_smoke_stderr.log", timeout_s=90.0)
w.start()
print("started, is_running =", w.is_running)

r = w.request({"action": "ping"})
print("PING ->", r)

if IMG is not None:
    r = w.request({
        "action": "segment", "request_id": "smoke-1",
        "image": str(IMG),
        "box_cxcywh_norm": [0.8888, 0.8543, 0.0665, 0.0907],
        "output_mask": "/tmp/smoke_mask.png",
        "output_vis": "/tmp/smoke_vis.png",
    }, timeout_s=120.0)
    if r is None:
        print("SEGMENT -> None (failed after restarts)")
    else:
        print("SEGMENT ->", {k: r.get(k) for k in
              ("status", "request_id", "mask_score", "mask_area", "detail", "error")})
else:
    print("no image found; skipping segment")

# ---- crash self-heal test: kill the worker, next request must restart it ----
pid = w._proc.pid
w._proc.kill()
import time
time.sleep(1.0)
print(f"killed worker pid={pid}, is_running =", w.is_running)
r = w.request({"action": "ping"}, timeout_s=30.0)
print("PING AFTER CRASH ->", r, "(expect status=ok via restart)")
print("restarts =", w._restarts, ", is_running =", w.is_running)

w.stop()
print("stopped, is_running =", w.is_running)
print("SMOKE DONE")
