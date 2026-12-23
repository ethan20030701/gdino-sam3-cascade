#!/bin/bash
# Verify the fresh venv installed from sam3.lock (versions + imports)
VENV=${1:-/home/asus/venvs/sam3_lock_test}
echo "=== venv: $VENV ==="
"$VENV/bin/python" --version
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
print("torch import OK:", torch.__version__, "cuda_available:", torch.cuda.is_available())
import numpy as np
print("numpy OK:", np.__version__)
import timm
print("timm OK:", timm.__version__)
import sam3
print("sam3 import OK")
import pycocotools
print("pycocotools OK")
EOF
echo "=== dist count ==="
"$VENV/bin/python" -c "import importlib.metadata as m; print(len(list(m.distributions())))"
