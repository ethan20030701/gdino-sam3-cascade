import json

# 1) prompt for the chosen case from the split file
split = "/mnt/c/Users/asus/Desktop/gdino_remote_sensing_baseline/gdino_remote_sensing/splits/referring_val_expand_grounding.jsonl"
found = None
with open(split, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if r.get("id") == "val_expand_005359":
            found = r
            break
if found:
    print("SPLIT RECORD:", json.dumps(found, ensure_ascii=False, indent=1)[:800])
else:
    print("SPLIT RECORD: not found by id/image; trying image-id mapping...")

# 2) score from progress file
prog = "/home/asus/val_expand_progress.jsonl"
with open(prog, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if r.get("id") == "val_expand_005359":
            print("PROGRESS RECORD:", json.dumps(r, ensure_ascii=False)[:600])
            break
