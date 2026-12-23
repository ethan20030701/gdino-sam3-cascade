"""Copy aux-result artifacts into the project results_aux/ folder."""
import json
import shutil
from pathlib import Path

R = Path("/mnt/c/Users/asus/Desktop/gdino_remote_sensing_baseline/gdino_remote_sensing/results_aux")
(R / "det_vis").mkdir(parents=True, exist_ok=True)
(R / "seg_vis").mkdir(parents=True, exist_ok=True)

n = 0
for f in Path("/home/asus/det_vis").glob("*.png"):
    shutil.copy(f, R / "det_vis" / f.name)
    n += 1
print("det_vis copied:", n)

d = json.load(open("/home/asus/bench_seg_aux_100.json"))
ok = [r for r in d["samples"] if r["status"] == "OK"]
by_cls, order = {}, []
for r in ok:
    c = r["obj_cls"]
    if c not in by_cls:
        by_cls[c] = r
        order.append(c)
picks = order[:12]
m = 0
for c in picks:
    r = by_cls[c]
    f = Path("/home/asus/seg_aux_100") / f"{r['idx']:03d}_{r['image_id']}.vis.png"
    if f.exists():
        shutil.copy(f, R / "seg_vis" / f"{r['idx']:03d}_{c.replace(' ', '-')}.vis.png")
        m += 1
print("seg_vis copied:", m, "| classes:", picks)

for src in ("/home/asus/bench_detection_aux.json", "/home/asus/bench_seg_aux_100.json"):
    shutil.copy(src, R / Path(src).name)
    print("copied:", Path(src).name)
