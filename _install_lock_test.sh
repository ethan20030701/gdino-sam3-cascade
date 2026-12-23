#!/bin/bash
# Fresh-venv test (project-external temp dir, per release protocol):
#   uv venv -> install from sam3.lock -> editable sam3 -> verify.
# No output-pipe masking: every step's failure aborts with the full log.
set -e
UV=/home/asus/.local/bin/uv
BASE=/mnt/c/Users/asus/Desktop/gdino_remote_sensing_baseline
VENV=/tmp/sam3_fresh_venv
LOG=/tmp/sam3_fresh_install.log

rm -rf "$VENV" "$LOG"
echo "=== create fresh venv at $VENV ==="
"$UV" venv "$VENV" --python 3.12

echo "=== install from envs/sam3.lock (CWD = repo root so uv.toml applies) ==="
cd "$BASE"
"$UV" pip install --python "$VENV" -r "$BASE/envs/sam3.lock" > "$LOG" 2>&1 || {
    echo "INSTALL FAILED (see $LOG)"; tail -30 "$LOG"; exit 1; }
echo "install OK ($(wc -l < "$LOG") log lines)"

echo "=== editable sam3 ==="
"$UV" pip install --python "$VENV" -e "$BASE/sam3" >> "$LOG" 2>&1 || {
    echo "EDITABLE FAILED"; tail -15 "$LOG"; exit 1; }

echo "=== key versions ==="
"$VENV/bin/python" - <<'EOF'
import importlib.metadata as m
for p in ["torch", "torchvision", "numpy", "timm", "ftfy", "sam3",
          "pycocotools", "iopath", "psutil", "einops", "huggingface-hub"]:
    try:
        print(f"{p:18s} {m.version(p)}")
    except Exception:
        print(f"{p:18s} MISSING")
EOF

echo "=== import checks ==="
"$VENV/bin/python" - <<'EOF'
import torch
print("torch:", torch.__version__, "| cuda_available:", torch.cuda.is_available())
import numpy as np
print("numpy:", np.__version__)
import timm
print("timm:", timm.__version__)
import sam3
print("sam3 import OK")
EOF

echo "=== dist count ==="
"$VENV/bin/python" -c "import importlib.metadata as m; print(len(list(m.distributions())))"
echo FRESH_INSTALL_DONE
