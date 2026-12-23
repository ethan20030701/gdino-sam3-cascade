import json
from collections import defaultdict
from pathlib import Path

split = Path("/mnt/c/Users/asus/Desktop/gdino_remote_sensing_baseline/gdino_remote_sensing/splits/referring_val_expand_grounding.jsonl")
cls_by_img = defaultdict(set)
with open(split, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        img = str(r["images"][0]).split("/")[-1]
        oc = r.get("metadata", {}).get("obj_cls")
        if oc:
            cls_by_img[img].add(oc)

for img in ("06516_0000.png", "10494_0000.png"):
    print(f"{img}: classes = {sorted(cls_by_img[img])}")
