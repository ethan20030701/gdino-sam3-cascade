#!/bin/bash
# 封版前状态检查（只读）
BASE=/mnt/c/Users/asus/Desktop/gdino_remote_sensing_baseline
UV=/home/asus/.local/bin/uv

echo "=== uv version ==="
"$UV" --version

echo "=== uv.toml ==="
cat "$BASE/uv.toml" 2>&1

echo "=== lock headers (index config) ==="
echo "--- sam3.lock (head) ---"
head -6 "$BASE/envs/sam3.lock"
echo "--- gdino.lock (head) ---"
head -6 "$BASE/envs/rs_foundation_gdino_vrsbench.lock"

echo "=== key pins in locks ==="
echo "--- sam3.lock ---"
grep -E '^(torch|torchvision|numpy|timm|ftfy|pycocotools)==|^    --index' "$BASE/envs/sam3.lock" | head -12
echo "--- gdino.lock ---"
grep -E '^(torch|torchvision|numpy|opencv)==|^    --index' "$BASE/envs/rs_foundation_gdino_vrsbench.lock" | head -10

echo "=== envs yml numpy/torch pins ==="
grep -nE 'numpy|torch==|opencv' "$BASE/envs/sam3.yml" "$BASE/envs/rs_foundation_gdino_vrsbench.yml" | head -20

echo "=== git status ==="
cd "$BASE" && git status --short | head -30

echo "=== git log -5 ==="
git log --oneline -5

echo "=== existing tags ==="
git tag -l

echo "=== frozen baseline mtimes (must be untouched) ==="
ls -la /home/asus/frozen_8_16/ | head -5
stat -c '%y %n' /home/asus/frozen_8_16/bench_segmentation_cascade.json /home/asus/frozen_8_16/bench_seg_aux_100.json 2>/dev/null

echo "=== last install test log (if any) ==="
tail -30 /home/asus/sam3_lock_install.log 2>&1

echo "=== test venv state ==="
ls /home/asus/venvs/sam3_lock_test/bin/python 2>&1
