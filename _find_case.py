import json

d = json.load(open("/home/asus/bench_val_expand_full.json"))
samples = d["samples"]


def area(b):
    return (b[2] - b[0]) * (b[3] - b[1]) if b else 0


cand = [
    s for s in samples
    if s.get("iou", 0) >= 0.9
    and 800 <= area(s.get("sel_box")) <= 120000
    and s.get("status") == "success"
]
cand.sort(key=lambda s: -s["iou"])
print("n candidates iou>=0.9:", len(cand))
for s in cand[:15]:
    gb = [round(v, 1) for v in s["gt_box"]]
    sb = [round(v, 1) for v in s["sel_box"]]
    print(f"{s['id']:20s} {s['image_id']:16s} {s['obj_cls']:16s} "
          f"iou={s['iou']:.4f} gt={gb} sel={sb} area={int(area(s['sel_box']))}")
