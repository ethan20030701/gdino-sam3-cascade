#!/bin/bash
# Regenerate uv lockfiles WITH hashes (self-contained: extracts reqs from ymls)
set -e
UV=/home/asus/.local/bin/uv
BASE=/mnt/c/Users/asus/Desktop/gdino_remote_sensing_baseline
PY3=/home/asus/venvs/rs_foundation_gdino_vrsbench/bin/python

"$PY3" - <<'EOF'
import yaml
from pathlib import Path
base = Path('/mnt/c/Users/asus/Desktop/gdino_remote_sensing_baseline/envs')
for name in ('sam3.yml', 'rs_foundation_gdino_vrsbench.yml'):
    doc = yaml.safe_load((base / name).read_text())
    pip = [d for d in doc['dependencies'] if isinstance(d, dict) and 'pip' in d][0]['pip']
    (Path('/tmp') / ('reqs_' + name.replace('.yml', '.txt'))).write_text('\n'.join(pip) + '\n')
    print('extracted', name, len(pip))
EOF

grep -v '^mmcv==' /tmp/reqs_rs_foundation_gdino_vrsbench.txt > /tmp/reqs_gdino_nommcv.txt

echo '=== sam3.lock (emit-index-url, version-pinned; NO hashes: multi-index triton wheel divergence) ==='
"$UV" pip compile /tmp/reqs_sam3.txt \
  --python-version 3.12 --index-strategy unsafe-best-match \
  --index-url https://download.pytorch.org/whl/cu128 \
  --extra-index-url https://pypi.org/simple \
  --emit-index-url \
  --output-file "$BASE/envs/sam3.lock" 2>&1 | tail -3

echo '=== gdino.lock (emit-index-url, version-pinned; NO hashes) ==='
"$UV" pip compile /tmp/reqs_gdino_nommcv.txt \
  --python-version 3.10 --index-strategy unsafe-best-match \
  --index-url https://download.pytorch.org/whl/cu121 \
  --extra-index-url https://pypi.org/simple \
  --emit-index-url \
  --output-file "$BASE/envs/rs_foundation_gdino_vrsbench.lock" 2>&1 | tail -3

echo "=== sha256 lines ==="
grep -c 'sha256' "$BASE/envs/sam3.lock"
grep -c 'sha256' "$BASE/envs/rs_foundation_gdino_vrsbench.lock"
wc -l "$BASE/envs/"*.lock
