#!/bin/bash
# Syntax-check all modified files with the GDINO venv python
PY=/home/asus/venvs/rs_foundation_gdino_vrsbench/bin/python
BASE=/mnt/c/Users/asus/Desktop/gdino_remote_sensing_baseline
FILES=(
  gdino_remote_sensing/gdino_system/adapters/sam3_worker_client.py
  gdino_remote_sensing/gdino_system/adapters/sam3_adapter.py
  gdino_remote_sensing/gdino_system/workers/sam3_worker.py
  gdino_remote_sensing/scripts/benchmark_cascade.py
  gdino_remote_sensing/scripts/benchmark_seg_aux_100.py
  gdino_remote_sensing/gdino_system/tasks/detection/task.py
  gdino_remote_sensing/scripts/eval_detection_coco.py
  gdino_remote_sensing/scripts/dior_eval/evaluate_dior_detection.py
)
rc=0
for f in "${FILES[@]}"; do
  if "$PY" -m py_compile "$BASE/$f" 2>/tmp/pyc_err.txt; then
    echo "OK   $f"
  else
    echo "FAIL $f"; cat /tmp/pyc_err.txt; rc=1
  fi
done
exit $rc
