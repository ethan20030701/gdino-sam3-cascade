# Frozen Configuration Reference

**Last Updated**: 2026-08-11
**Purpose**: Pre-flight reference — verify config AND routing before every `run_task.py` launch.

---

## Environment

| Env Name | Python Path |
|----------|-------------|
| GDINO | `/home/tanlala/anaconda3/envs/rs_foundation_gdino_vrsbench/bin/python` |
| SAM3 | `/home/tanlala/anaconda3/envs/sam3/bin/python` |
| satrs-vlm | `/home/tanlala/anaconda3/envs/satrs-vlm/bin/python` |

Image/model paths are in `configs/paths.local.yaml`.

---

## Task Summary

| # | `--task` | Model | Key Param | Entry Function | Status |
|---|----------|-------|-----------|----------------|--------|
| 1 | `grounding` | GDINO Swin-T | `pred_score_thr=0.35` | `grounding.task.run_grounding()` | FROZEN |
| 2 | `detection` | GDINO Swin-T | `pred_score_thr=0.25` | `detection.task.DetectionTask.run_batch()` | FROZEN |
| 3 | `segmentation` | GDINO → SAM3 | `pred_score_thr=0.35` | `grounding.task.run_grounding()` → `segmentation.task.run_segment_stage()` | FROZEN |
| 4 | `captioning` | Qwen2.5-VL-7B | `max_new_tokens=200` | `captioning.task.CaptioningTask.run_batch()` | FROZEN v3-default |
| 5 | `vqa` | Qwen2.5-VL-7B | `max_new_tokens=20` | `vqa.task.VqaTask.run_batch()` | FROZEN vqa-type-aware-v2 |
| 6 | `vqa` (MME) | Qwen2.5-VL-7B | `max_new_tokens=10`, 1200px | `vqa.task.VqaTask.run_batch()` | FROZEN mme-counting-v1 |
| 7 | `change_detection` | Qwen2.5-VL-7B + LoRA | `max_new_tokens=64` | `change_detection.task.ChangeDetectionTask.run_batch()` | NEW v1 |
| 8 | `change_caption` | Qwen2.5-VL-7B + LoRA | `max_new_tokens=64` | `change_caption.task.ChangeCaptionTask.run_batch()` | NEW v1 |

---

## 1. Grounding — Referring Expression Box Selection

### CLI

```bash
PYTHONPATH=/home/tanlala/workspace/gdino_remote_sensing:$PYTHONPATH \
python scripts/run_task.py --task grounding \
    --input-jsonl <input.jsonl> \
    --output-dir <results/> \
    --config configs/grounding_dino_swin-t_finetune_8xb4_20e_vrs.py \
    --weights weights/best_coco_bbox_mAP_epoch_13.pth \
    --pred-score-thr 0.35 \
    --device cuda:0 \
    --resume
```

### Routing

```
run_task.py
  → grounding.task.run_grounding()
    → GroundingTask.run_batch()
      → GroundingTask.run()
        → GdinoModel.infer()                # raw boxes + scores
        → compute_adjusted_scores()         # spatial/area re-ranking
        → pick_final_box()                  # argmax(adjusted_scores)
```

### ⚠️ Silent Degradation

`compute_adjusted_scores()` (in `postprocess.py:337`) returns **raw scores unchanged** if `obj_cls` is empty. This means **plain argmax — no spatial re-ranking, no area priors**. No error or warning is emitted.

**Guard**: input JSONL must have `metadata.obj_cls` populated for EVERY sample.

### Critical Params

| Param | Value |
|-------|-------|
| Config | `configs/grounding_dino_swin-t_finetune_8xb4_20e_vrs.py` |
| Weights | `weights/best_coco_bbox_mAP_epoch_13.pth` |
| `pred_score_thr` | **0.35** |

---

## 2. Detection — Open-Vocabulary Instance Detection

### CLI

```bash
PYTHONPATH=/home/tanlala/workspace/gdino_remote_sensing:$PYTHONPATH \
python scripts/run_task.py --task detection \
    --input-jsonl <input.jsonl> \
    --output-dir <results/> \
    --config configs/grounding_dino_swin-t_finetune_8xb4_20e_vrs.py \
    --weights weights/best_coco_bbox_mAP_epoch_13.pth \
    --pred-score-thr 0.25 \
    --nms-iou-threshold 0.5 \
    --device cuda:0 \
    --resume
```

### Routing

```
run_task.py
  → detection.task.DetectionTask.run_batch()
    → DetectionTask.run()                   # per sample
      → GdinoModel.infer()                  # raw boxes + scores
      → apply_score_threshold(0.25)         # filter by score
      → apply_nms(0.5)                      # per-class NMS
      # Does NOT call compute_adjusted_scores() or pick_final_box()
      # Returns ALL instances passing threshold
```

### ⚠️ Difference from Grounding

| | Grounding | Detection |
|---|---|---|
| Output | 1 best box | ALL instances |
| `pred_score_thr` | 0.35 | **0.25** |
| Postprocess | `compute_adjusted_scores` + `pick_final_box` | score filter + per-class NMS |
| Spatial re-ranking | Yes (if `obj_cls` present) | No |

**Do NOT copy Grounding's `--pred-score-thr 0.35` for Detection.**

### Critical Params

| Param | Value |
|-------|-------|
| Config / Weights | Same as Grounding |
| `pred_score_thr` | **0.25** |
| `nms_iou_threshold` | **0.5** |

---

## 3. Segmentation — GDINO + SAM3 Two-Stage

### CLI

```bash
PYTHONPATH=/home/tanlala/workspace/gdino_remote_sensing:$PYTHONPATH \
python scripts/run_task.py --task segmentation \
    --input-jsonl <input.jsonl> \
    --output-dir <results/> \
    --config configs/grounding_dino_swin-t_finetune_8xb4_20e_vrs.py \
    --weights weights/best_coco_bbox_mAP_epoch_13.pth \
    --pred-score-thr 0.35 \
    --device cuda:0 \
    --resume
```

### Routing

```
run_task.py (line 164)
  # Stage 1: imports run_grounding() directly from grounding.task
  → grounding.task.run_grounding()          # FULL chain including spatial re-ranking
    → compute_adjusted_scores()             # ⚠️ SILENT SKIP if obj_cls empty
    → pick_final_box()

  # Stage 2: reads grounding_results.jsonl
  → segmentation.task.run_segment_stage()
    → SAM3Adapter.segment()                 # mask from selected box
```

### ⚠️ Silent Degradation

1. **Missing `metadata.obj_cls`**: Same as Grounding — `compute_adjusted_scores()` silently returns raw scores. Selected box = plain argmax. Stage 2 has no way to recover from a suboptimal box.

2. **Standard manifests OK**: `splits/local_reproduction/` manifests include `metadata.obj_cls` for 100/100 samples (verified). **Custom manifests must include it.**

3. **Dead code**: `segmentation/task.py`'s `run_grounding_stage()` is NOT used by the CLI. The CLI imports directly from `grounding.task`.

### Critical Params

| Param | Value |
|-------|-------|
| Stage 1 (GDINO) | Same config/weights/threshold as Grounding |
| Stage 2 (SAM3) | Checkpoint at `paths.local.yaml` → `sam3.checkpoint` |

---

## 4. Captioning — Qwen2.5-VL-7B Image Description

### CLI

```bash
PYTHONPATH=/home/tanlala/workspace/gdino_remote_sensing:$PYTHONPATH \
python scripts/run_task.py --task captioning \
    --input-jsonl <input.jsonl> \
    --output-dir <results/> \
    --max-new-tokens 200 \
    --resume
```

### Routing

```
run_task.py
  → captioning.task.CaptioningTask.run_batch()
    → CaptioningTask.run()                  # per sample
      → QwenVLAdapter.caption()             # subprocess → Qwen2.5-VL-7B
```

### Frozen v3-default Prompt

**MD5**: `1fd9439567c237e04e53ee6b022f48a5`

```
You are describing a remote sensing image.

Write a concise caption in 2 to 3 natural English sentences, usually around 45 to 65 words.

First summarize the overall visible scene. Then prioritize the most salient and distinctive objects, especially objects that clearly stand out from their surroundings. Mention their approximate number and spatial location when confidently identifiable. Use image-relative spatial terms such as top, bottom, middle, left, right, and center.

Focus on the visual features that best distinguish this image. Prefer important objects and spatial relationships over minor background details.

Describe only what is clearly visible. Do not speculate about what something might be, appears to be, or could be. Do not invent objects or use hedging terms such as possibly, likely, suggests, or seems. Do not infer scene category, land-use type, human activity, object function, motion, weather, or crop type unless directly observable.

Use specific, concrete object names when you can identify them confidently. Use simple, precise English and avoid unnecessary explanation or repetition.
```

### ⚠️ DO NOT use `DEFAULT_DETAILED_CAPTION_PROMPT`

`task.py` defines `DEFAULT_DETAILED_CAPTION_PROMPT` — a 3-7 sentence prompt that is **NOT the frozen config**. It requires `max_new_tokens=256` and produces ~198 output tokens (~70s/sample). The frozen v3-default produces ~87 tokens (~30s/sample).

**Always verify the prompt MD5 before launching a Captioning run.**

### Critical Params

| Param | Value |
|-------|-------|
| `max_new_tokens` | **200** |
| Image resolution | 504×504 |
| Decoding | Greedy |

---

## 5. VQA — Qwen2.5-VL-7B Visual Question Answering

### CLI

```bash
PYTHONPATH=/home/tanlala/workspace/gdino_remote_sensing:$PYTHONPATH \
python scripts/run_task.py --task vqa \
    --input-jsonl <input.jsonl> \
    --output-dir <results/> \
    --resume
```

### Routing

```
run_task.py
  → vqa.task.VqaTask.run_batch()
    → VqaTask.run()                         # per sample
      → QwenVLAdapter.caption(mode="detailed_caption")
      # Uses same adapter method as Captioning, just with short-answer prompt
```

### ⚠️ Input Requirement

The input JSONL `instruction` field must contain the **fully-formatted prompt template** with type-aware preamble already injected. The `run_task.py` does NOT format the prompt — it passes `instruction` through as-is. If the JSONL was built without the template, the model receives only the raw question and may produce verbose/explanatory answers.

### Type-Aware Preamble (vqa-type-aware-v2)

```python
TYPE_AWARE_PREAMBLE = {
    "object existence":  "Answer only with yes or no.",
    "object quantity":   "Answer only with the number as a digit.",
    "object position":   "Answer using these position terms: top, bottom, left, right, center, top-left, top-right, bottom-left, bottom-right, top-middle, bottom-middle, middle-left, middle-right.",
    "object direction":  "Answer using these direction terms: north, south, east, west, northeast, northwest, southeast, southwest, north-south, east-west, diagonal, parallel, perpendicular.",
    "rural or urban":    "Answer only with rural, urban, or suburban.",
    "object color":      "Answer with the color name only.",
    "object shape":      "Answer with the shape description (e.g., circular, rectangular, curved, straight, oval, irregular).",
    "object size":       "Answer with the size description (e.g., small, large, medium, narrow, wide, long).",
    "object category":   "Answer with the specific object category name only.",
    "scene type":        "Answer with the scene type (e.g., residential, industrial, agricultural, airport, parking, water).",
    "image":             "Answer only with aerial or satellite.",
    "reasoning":         "Answer with the shortest correct answer only.",
}
```

### Scene Color-Mode Override (scene-color-mode-override-v1)

**ONLY routing modification.** Trigger: `raw_type == "image"` AND question asks whole-image color/grayscale → `"Answer only with color or grayscale."`. Do NOT broaden.

### Normalizers

| File | MD5 |
|------|-----|
| `position_answer_normalizer.yaml` | `f8eb8e359ee20908a947f7623ce9562f` |
| `direction_answer_normalizer.yaml` | `d9a2a872845e2346bf71aeb879f0a2fc` |
| `quantity_answer_normalizer.yaml` | `8678f0b9f32bcb8f8bf768741e1f7003` |

Byte-for-byte identical to official VRSBench 61A.

### Critical Params

| Param | Value |
|-------|-------|
| `max_new_tokens` | **20** |
| Image resolution | 504×504 |
| Decoding | Greedy |

---

## 6. MME Counting — Qwen2.5-VL-7B Remote Sensing MCQ

### CLI

```bash
PYTHONPATH=/home/tanlala/workspace/gdino_remote_sensing:$PYTHONPATH \
python scripts/run_task.py --task vqa \
    --input-jsonl <input.jsonl> \
    --output-dir <results/> \
    --resume
```

### Routing

```
run_task.py
  → vqa.task.VqaTask.run_batch()
    → VqaTask.run()                         # per sample
      → QwenVLAdapter.caption(mode="detailed_caption")
```

### Frozen Prompt (MD5: `cb2aad80be9169eb4060caf5e91a21e1`)

```
Look at this remote sensing image and answer the question.
Choose the correct option letter (A, B, C, D, or E).

Question: {question}

Options:
{options}

Answer with only the option letter:
```

### Image Preprocessing

| Param | Value |
|-------|-------|
| Source | Original DOTA/Potsdam/Toronto images (4096–7360px) |
| **Resize** | **Max side 1200px, LANCZOS, aspect-ratio preserved** |
| Resized images | `/home/tanlala/sampled_dataset/images_1200/` |

### Critical Params

| Param | Value |
|-------|-------|
| `max_new_tokens` | **10** |
| Decoding | Greedy |
| Model | `/home/tanlala/models/Qwen2.5-VL-7B-Instruct` |
| Image resolution | **1200px max side** (pre-resized before inference) |

### Parser

Deterministic letter extraction: first occurrence of A-E in the output (case-insensitive).

### ⚠️ DO NOT use 800px or original images

800px resolution causes higher false-absence rate (E predictions). Original full-res images (4096–7360px) will OOM on 16GB VRAM. Use exactly the 1200px pre-resized images at `/home/tanlala/sampled_dataset/images_1200/`.

### Dataset

| Property | Value |
|----------|-------|
| Source | `sampled_dataset/annotations.json` (MME remote sensing subset) |
| Total QA | 593 (color=200, position=197, count=196) |
| Counting subset | 196 MCQ questions, 196 unique images |
| Image sources | DOTA v2, Potsdam, Toronto |
| Answer format | 5-option MCQ (A-E), option E = "doesn't feature the count" |
| Evaluation metric | Letter Exact Match (EM) |

### Results (196 count questions, 1200px)

| Metric | Value |
|--------|-------|
| **Letter EM** | **18.4%** (36/196) |
| E predictions | 106/196 (54.1%) |
| Main failure mode | False absence — model selects E instead of counting |

### Rejected Candidates

| Candidate | Reason |
|-----------|--------|
| 800px whole-image | Higher false-absence rate (68%), lower EM (15.3%) |
| 2×2 non-overlap tiles | Systematic overcounting (signed +5.99), 31% invalid outputs |
| 2×2 existence-aware tiles | Still overcounts (MAE 3.9× baseline) |

---

## 7. Change Detection — Two-Image Change Judgment via Qwen2.5-VL + LoRA

### CLI

```bash
PYTHONPATH=/home/tanlala/workspace/gdino_remote_sensing:$PYTHONPATH \
python scripts/run_task.py --task change_detection \
    --input-jsonl <input.jsonl> \
    --output-dir <results/> \
    --resume
```

### Routing

```
run_task.py
  → change_detection.task.ChangeDetectionTask.run_batch()
    → ChangeDetectionTask.run()               # per sample
      → QwenVLAdapter.change_detection()      # subprocess → Qwen2.5-VL-7B + LoRA
```

### Critical Params

| Param | Value |
|-------|-------|
| `max_new_tokens` | **64** |
| LoRA adapter | `weights/lora/change_detection/` |
| Image input | Two images (A=before, B=after) |
| Output format | `Yes. <description>` or `No. <description>` |
| Decoding | Greedy (`do_sample=False`) |

### Evaluation

| Metric | Benchmark (LEVIR-CC, 1,929 samples) |
|--------|--------------------------------------|
| Change Accuracy | 91.03% |
| Object Agreement | 84.11% |
| Direction Agreement | 83.31% |

---

## 8. Change Caption — Two-Image Change Captioning via Qwen2.5-VL + LoRA

### CLI

```bash
PYTHONPATH=/home/tanlala/workspace/gdino_remote_sensing:$PYTHONPATH \
python scripts/run_task.py --task change_caption \
    --input-jsonl <input.jsonl> \
    --output-dir <results/> \
    --resume
```

### Routing

```
run_task.py
  → change_caption.task.ChangeCaptionTask.run_batch()
    → ChangeCaptionTask.run()                 # per sample
      → QwenVLAdapter.change_detection()      # subprocess → Qwen2.5-VL-7B + LoRA
```

### Critical Params

| Param | Value |
|-------|-------|
| `max_new_tokens` | **64** |
| LoRA adapter | `weights/lora/change_detection/` (shared with change_detection) |
| Image input | Two images (A=before, B=after) |
| Output format | `Yes. <description>` or `No. <description>` |
| Decoding | Greedy (`do_sample=False`) |

### ⚠️ Shared LoRA Adapter

Both `change_detection` and `change_caption` use the **same** LoRA adapter (MD5: `25cffbc3f8b34244e9156ed71e61c384`). The difference is only in evaluation methodology:
- `change_detection`: accuracy + object/direction agreement
- `change_caption`: BLEU-1/2/3/4, METEOR, ROUGE-L, CIDEr + Yes/No accuracy

### Evaluation

| Metric | Benchmark (LEVIR-CC, 1,929 samples) |
|--------|--------------------------------------|
| BLEU-4 | 0.4372 |
| METEOR-exact | 0.6720 |
| ROUGE-L | 0.6943 |
| CIDEr | 1.2528 |
| Change Accuracy | 91.03% |

---

## Input JSONL Requirements

| Task | Required Fields | ⚠️ Critical for Correct Routing |
|------|----------------|-------------------------------|
| Grounding | `image_path`, `instruction`, `metadata.obj_cls` | `obj_cls` must be non-empty → spatial re-ranking activates |
| Detection | `image_path`, `instruction` (class prompt) | Instruction must be class list with `" . "` separator, NOT referring expression |
| Segmentation | `image_path`, `instruction`, `metadata.obj_cls` | Same as Grounding — `obj_cls` enables re-ranking in Stage 1 |
| Captioning | `image_path`, optional `instruction` | If `instruction` is omitted, `DEFAULT_DETAILED_CAPTION_PROMPT` is used → **WRONG for v3-default**. Always provide explicit instruction matching frozen prompt. |
| VQA | `image_path`, `instruction` (full formatted prompt) | `instruction` must contain the `DEFAULT_VQA_PROMPT` template with type-aware preamble injected |
| MME Counting | `image_path`, `instruction` (MCQ prompt) | Image must be pre-resized to 1200px max side; `max_new_tokens=10` |

---

## Rejected Candidates (DO NOT USE)

| Candidate | Task | Reason |
|-----------|------|--------|
| `category-closed-vocabulary-v1` | VQA Category | +5 wrong-category errors, 13 regressions |
| `position-spatial-bin-v1` | VQA Position | +0.5pp, redistributed bias only |
| `scene-semantic-router-v1` | VQA Scene | −6.5pp on scene/land-use |
| `DEFAULT_DETAILED_CAPTION_PROMPT` + 256 tokens | Captioning | Wrong prompt, wrong config |
| MME 800px whole-image | MME Counting | Higher false-absence (68%), lower EM (15.3%) |
| MME 2×2 tiles (direct/exist) | MME Counting | Systematic overcounting, invalid outputs |

---

## Pre-Execution Checklist

### Routing (all tasks)
- [ ] Entry function matches Task Summary table above
- [ ] Input JSONL has all required fields (see Input Requirements)
- [ ] No rejected candidates active

### Grounding / Segmentation
- [ ] `metadata.obj_cls` populated for every sample in input JSONL
- [ ] Config: `configs/grounding_dino_swin-t_finetune_8xb4_20e_vrs.py`
- [ ] Weights: `weights/best_coco_bbox_mAP_epoch_13.pth`
- [ ] `--pred-score-thr 0.35`

### Detection
- [ ] `--pred-score-thr 0.25` (NOT 0.35)
- [ ] `--nms-iou-threshold 0.5`
- [ ] Instruction uses `" . "` separator (class prompt, not referring expression)

### Captioning
- [ ] Prompt MD5 = `1fd9439567c237e04e53ee6b022f48a5`
- [ ] `--max-new-tokens 200`
- [ ] NOT `DEFAULT_DETAILED_CAPTION_PROMPT`

### VQA
- [ ] `max_new_tokens=20`
- [ ] Type-aware preamble matches §5 (12 branches)
- [ ] Scene color-mode override is ONLY routing change
- [ ] Normalizer MD5s match §5

### MME Counting
- [ ] Prompt MD5 = `cb2aad80be9169eb4060caf5e91a21e1` (§6)
- [ ] Images pre-resized to 1200px max side (NOT 800px, NOT original)
- [ ] `max_new_tokens=10`
- [ ] Parser: first A-E letter extraction (case-insensitive)

### All Tasks
- [ ] Correct `--task` flag
- [ ] Correct Python env
- [ ] `--resume` enabled
- [ ] Image paths exist in input manifest
