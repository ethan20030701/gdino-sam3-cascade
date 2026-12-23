#!/bin/bash
# Archive the frozen 8/16 baseline results before post-fix reruns
set -e
mkdir -p /home/asus/frozen_8_16
cd /home/asus
for f in bench_referring.json bench_val_expand_full.json bench_segmentation_cascade.json \
         bench_seg_aux_100.json bench_detection_aux.json val_expand_progress.jsonl; do
  if [ -f "$f" ]; then cp -p "$f" frozen_8_16/ && echo "archived $f"; fi
done
if [ -d cascade_masks ]; then cp -rp cascade_masks frozen_8_16/ && echo "archived cascade_masks/"; fi
if [ -d seg_aux_100 ]; then cp -rp seg_aux_100 frozen_8_16/ && echo "archived seg_aux_100/"; fi
if [ -d det_coco_eval ]; then cp -rp det_coco_eval frozen_8_16/det_coco_eval_v1_pre_fix && echo "archived det_coco_eval (v1 pre-fix)"; fi
echo "=== frozen_8_16 contents ==="
ls frozen_8_16
du -sh frozen_8_16
