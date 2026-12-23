import json
import os

ann = json.load(open("/mnt/c/Users/asus/Desktop/datasets/VRSBench/VRSBench_train.json"))
print("train json type:", type(ann).__name__)
if isinstance(ann, dict):
    print("keys:", list(ann.keys())[:10])
    ann = ann.get("images") or ann.get("data") or ann.get("annotations") or []

print("n records:", len(ann))
rec = ann[0]
print("record keys:", list(rec.keys()) if isinstance(rec, dict) else type(rec))
if isinstance(rec, dict):
    print(json.dumps(rec, ensure_ascii=False)[:600])
