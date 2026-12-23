import json

d = json.load(open("/home/asus/bench_detection_aux.json"))
v20 = d["validation_20"]
print(f"{'id':14s} {'type':12s} {'image':18s} {'n_det':5s} labels/scores")
for r in v20:
    img = str(r.get("image", ""))
    lbls = r.get("labels", [])
    sc = [round(s, 3) for s in r.get("scores", [])]
    classes = sorted(set(lbls))
    print(f"{r['id']:14s} {r.get('type',''):12s} {img:18s} {r.get('n_det',0):<5d} "
          f"classes={classes} scores={sc}")
