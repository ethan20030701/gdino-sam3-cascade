import json
from collections import defaultdict
from pathlib import Path

split = Path("/mnt/c/Users/asus/Desktop/gdino_remote_sensing_baseline/gdino_remote_sensing/splits/referring_val_expand_grounding.jsonl")
imgdir = Path("/home/asus/vrs_bench_imgs")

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

cands = [(img, clss) for img, clss in cls_by_img.items()
         if len(clss) >= 3 and (imgdir / img).exists()]
cands.sort(key=lambda x: -len(x[1]))
print(f"images with >=3 distinct obj_cls AND in vrs_bench_imgs: {len(cands)}")
for img, clss in cands[:12]:
    print(f"  {img:18s} n_classes={len(clss)} classes={sorted(clss)}")
