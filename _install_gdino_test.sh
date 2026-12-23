#!/bin/bash
# GDINO fresh-venv test from envs/rs_foundation_gdino_vrsbench.lock (cu121).
# Install/import verification only: cu121 torch cannot run on RTX 5060 (sm_120),
# runtime is out of scope for this check (documented in envs/README.md).
set -e
UV=/home/asus/.local/bin/uv
BASE=/mnt/c/Users/asus/Desktop/gdino_remote_sensing_baseline
VENV=/home/asus/tmp_gdino_fresh_venv
LOG=/home/asus/tmp_gdino_fresh_install.log

rm -rf "$VENV" "$LOG"
echo "=== create fresh venv ==="
"$UV" venv "$VENV" --python 3.10

echo "=== install from gdino.lock (CWD = repo root so uv.toml applies) ==="
cd "$BASE"
"$UV" pip install --python "$VENV" -r "$BASE/envs/rs_foundation_gdino_vrsbench.lock" > "$LOG" 2>&1 || {
    echo "INSTALL FAILED (see $LOG)"; tail -30 "$LOG"; exit 1; }
echo "install OK ($(wc -l < "$LOG") log lines)"

echo "=== key versions ==="
"$VENV/bin/python" - <<'EOF'
import importlib.metadata as m
for p in ["torch", "torchvision", "numpy", "opencv-python-headless",
          "mmengine", "transformers", "tokenizers", "pycocotools"]:
    try:
        print(f"{p:24s} {m.version(p)}")
    except Exception:
        print(f"{p:24s} MISSING")
EOF

echo "=== import checks (torch import works on any arch; cuda expected False on sm_120) ==="
"$VENV/bin/python" - <<'EOF'
import torch
print("torch:", torch.__version__, "| cuda_available:", torch.cuda.is_available())
import numpy as np
print("numpy:", np.__version__)
import cv2
print("cv2:", cv2.__version__)
import transformers
print("transformers import OK")
EOF

echo "=== dist count ==="
"$VENV/bin/python" -c "import importlib.metadata as m; print(len(list(m.distributions())))"
echo GDINO_FRESH_DONE
