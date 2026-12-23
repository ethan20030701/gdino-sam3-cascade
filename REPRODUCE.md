# gdino_remote_sensing 基线复现指南

本包是远程遥感多任务系统的可复现基线，包含代码、配置、manifest、模型权重，
用于组内成员"重新跑全流程"复现既有指标。

## 0. 包结构

```
gdino_remote_sensing_baseline/
├── gdino_remote_sensing/          # 项目代码（含 configs/、gdino_system/、scripts/、test_sets/、splits/）
│   ├── configs/
│   │   ├── grounding_dino_swin-t_finetune_8xb4_20e_vrs.py   # GDINO 推理 config
│   │   ├── grounding_dino_swin-t_pretrain_obj365.py
│   │   ├── paths.example.yaml      # 路径模板（复制为 paths.local.yaml 并填写）
│   │   └── tasks/                  # 任务参考 config（供查阅，非运行时加载）
│   ├── _base_/                     # mmdet config 模板（真实目录，非 symlink）
│   ├── weights/
│   │   ├── best_coco_bbox_mAP_epoch_13.pth   # GDINO checkpoint (752MB)
│   │   └── lora/change_detection/            # change detection/caption 共用 LoRA (25MB)
│   └── FROZEN_CONFIG.md            # 5 任务 + MME counting 冻结配置（权威参考）
├── sam3/                           # SAM3 源码 + checkpoints/sam3.pt (3.4GB)
├── mmdetection_gdino_vrsbench/     # mmdet 源码 (56MB)
├── envs/                           # 3 个 conda 环境 yml（sam3 已精简为 16 依赖，2026-08-20 重建）
├── qwen_model/                     # Qwen2.5-VL-7B-Instruct 权重 (16GB)
├── huggingface_cache/              # bert-base-uncased 文本编码器 (421MB，勿删！详见 §4)
├── envs/                           # 3 个 conda 环境 yml
└── REPRODUCE.md                    # 本文档
```

## 1. 路径映射（占位符 → 你的机器）

解压后，把包放到任意目录，记为 `<BASELINE>`。复制配置模板：

```bash
cp <BASELINE>/gdino_remote_sensing/configs/paths.example.yaml \
   <BASELINE>/gdino_remote_sensing/configs/paths.local.yaml
```

编辑 `paths.local.yaml`，把以下占位符替换为你的机器绝对路径：

| 占位符 | 含义 | 包内对应 |
|--------|------|---------|
| `<BASELINE>` | 解压后的包根目录 | 例如 `/home/you/gdino_remote_sensing_baseline` |
| `<CONDA>` | conda 安装目录（含 envs/） | 例如 `/home/you/anaconda3` |
| `<DATA>` | 图片数据集根目录（见 §2） | 例如 `/home/you/VRSBench_data` |
| `<NLTK_DATA>` | nltk 数据目录 | 例如 `/home/you/nltk_data` |
| `<HF_HOME>` | HuggingFace 缓存目录 | 例如 `/home/you/.cache/huggingface` |

## 2. 图片数据集（本包不包含，需自行准备）

本包 **不打包图片**（约 12.3GB）。需自行准备以下目录结构，并填写 `paths.local.yaml`：

```
<DATA>/
├── Images_train/          # 20,264 张训练图片（注意大写 I）
├── images_val/            # 9,350 张验证图片（小写 i）
├── VRSBench_EVAL_vqa.json          # VQA 评测 GT (37,409 题)
├── VRSBench_EVAL_Cap.json          # Caption 评测 GT
├── VRSBench_EVAL_referring (1).json # Referring 评测 GT
└── VRSBench_train.json             # 训练集标注
```

图片来源：VRSBench 官方数据集（https://github.com/lx709/VRSBench）。
标注 JSON 与图片目录需保持上述文件名。

## 3. Conda 环境重建

三个环境，每个都通过 `envs/*.yml` 重建：

```bash
conda env create -f <BASELINE>/envs/rs_foundation_gdino_vrsbench.yml
conda env create -f <BASELINE>/envs/sam3.yml
conda env create -f <BASELINE>/envs/satrs-vlm.yml
```

> `envs/sam3.yml` 与 `envs/rs_foundation_gdino_vrsbench.yml` 已于 2026-08-20 按依赖分析重建
> （sam3 173→16 / gdino 97→95，删 Jupyter 轨道、零 import 遗留、opencv 冲突、xgboost），
> 并经 uv 解析 dry-run + 现有 venv 交叉核验（WORK_LOG §2.16）。
> ⚠️ gdino yml 的 `mmcv==2.1.0` 无预编译轮子，需源码编译（cmake+ninja）；
> RTX 5060 (sm_120) 用户请直接走 ENV_FREEZE.md 的 torch 2.10+cu128 + fallback 路线。
> `satrs-vlm.yml` 不在本机范围（Qwen 环境，见 WORK_LOG）。

环境用途：

| 环境 | 用途 | Python |
|------|------|--------|
| `rs_foundation_gdino_vrsbench` | GDINO Grounding/Detection/Segmentation | 3.10.9 |
| `sam3` | SAM3 mask 生成 | — |
| `satrs-vlm` | Qwen2.5-VL（Captioning/VQA/MME/Change） | — |

> 环境 yml 已去除 `prefix:` 等机器相关路径，可迁移。

## 4. bert-base-uncased 文本编码器（GDINO 硬性依赖）

GDINO 加载时需要从 HuggingFace 下载 `bert-base-uncased`（文本编码器）。
本包已打包其缓存，放到你的 HF hub 缓存目录：

```bash
cp -r <BASELINE>/huggingface_cache/models--bert-base-uncased <HF_HOME>/hub/
```

或者把 `paths.local.yaml` 的 `hf_home` 指向包含该缓存的目录。

> 若无网络或未正确放置，GDINO 加载会报 `No route to host`（访问 huggingface.co 失败）。
> ⚠️ 2026-08-20 本机曾因该缓存被误删导致 GDINO 无法加载，已从原始交付包
> `gdino_remote_sensing_baseline.tar.gz` 恢复（WORK_LOG §2.15）。**请勿删除/移动此目录**。

## 5. mmdet 源码安装

GDINO 推理依赖 mmdet。安装打包内的 mmdet 源码（在 `rs_foundation_gdino_vrsbench` 环境）：

```bash
conda activate rs_foundation_gdino_vrsbench
pip install -e <BASELINE>/mmdetection_gdino_vrsbench
```

## 6. SAM3 源码安装

```bash
conda activate sam3
pip install -e <BASELINE>/sam3
```

## 7. 复现项目内全部任务

所有命令在 `<BASELINE>/gdino_remote_sensing/` 下执行，需设置 `PYTHONPATH`。

**权威配置与完整命令见 `gdino_remote_sensing/FROZEN_CONFIG.md`**。摘要如下：

### 7.1 Grounding（GDINO 指代表达框选）

```bash
PYTHONPATH=<BASELINE>/gdino_remote_sensing:$PYTHONPATH \
<CONDA>/envs/rs_foundation_gdino_vrsbench/bin/python scripts/run_task.py \
  --task grounding \
  --input-jsonl <input.jsonl> \
  --output-dir <results/> \
  --config configs/grounding_dino_swin-t_finetune_8xb4_20e_vrs.py \
  --weights weights/best_coco_bbox_mAP_epoch_13.pth \
  --pred-score-thr 0.35 --device cuda:0 --resume
```

### 7.2 Detection（开放词汇实例检测）

```bash
PYTHONPATH=<BASELINE>/gdino_remote_sensing:$PYTHONPATH \
<CONDA>/envs/rs_foundation_gdino_vrsbench/bin/python scripts/run_task.py \
  --task detection \
  --input-jsonl <input.jsonl> \
  --output-dir <results/> \
  --config configs/grounding_dino_swin-t_finetune_8xb4_20e_vrs.py \
  --weights weights/best_coco_bbox_mAP_epoch_13.pth \
  --pred-score-thr 0.25 --nms-iou-threshold 0.5 --device cuda:0 --resume
```

> ⚠️ Detection 用 0.25 阈值（不是 Grounding 的 0.35）。

### 7.3 Segmentation（GDINO → SAM3 两阶段）

```bash
PYTHONPATH=<BASELINE>/gdino_remote_sensing:$PYTHONPATH \
<CONDA>/envs/rs_foundation_gdino_vrsbench/bin/python scripts/run_task.py \
  --task segmentation \
  --input-jsonl <input.jsonl> \
  --output-dir <results/> \
  --config configs/grounding_dino_swin-t_finetune_8xb4_20e_vrs.py \
  --weights weights/best_coco_bbox_mAP_epoch_13.pth \
  --pred-score-thr 0.35 --device cuda:0 --resume
```

### 7.4 Captioning（Qwen2.5-VL，frozen v3-default）

```bash
PYTHONPATH=<BASELINE>/gdino_remote_sensing:$PYTHONPATH \
<CONDA>/envs/satrs-vlm/bin/python scripts/run_task.py \
  --task captioning \
  --input-jsonl <input.jsonl> \
  --output-dir <results/> \
  --max-new-tokens 200 --resume
```

> ⚠️ prompt 必须是 frozen v3-default（MD5 `1fd9439567c237e04e53ee6b022f48a5`），
> 不能用 `DEFAULT_DETAILED_CAPTION_PROMPT`。

### 7.5 VQA（Qwen2.5-VL，vqa-type-aware-v2）

```bash
PYTHONPATH=<BASELINE>/gdino_remote_sensing:$PYTHONPATH \
<CONDA>/envs/satrs-vlm/bin/python scripts/run_task.py \
  --task vqa \
  --input-jsonl <input.jsonl> \
  --output-dir <results/> \
  --resume
```

> `max_new_tokens=20`（task.py 硬编码），type-aware preamble 见 FROZEN_CONFIG.md §5。

### 7.6 MME（1200px MCQ，含 count/color/position）

```bash
PYTHONPATH=<BASELINE>/gdino_remote_sensing:$PYTHONPATH \
<CONDA>/envs/satrs-vlm/bin/python scripts/run_task.py \
  --task vqa \
  --input-jsonl test_sets/mme/mme_full_593_1200px.jsonl \
  --output-dir <results/> \
  --resume
```

> ⚠️ MME 图片需预先缩放至 1200px（原始 4096-7360px 会 OOM）。
> `max_new_tokens=10`，MCQ 格式，见 FROZEN_CONFIG.md §6。
> 子任务：count(196) + color(200) + position(197) = 593 题。

### 7.7 Change Detection / Change Caption（Qwen2.5-VL + LoRA）

```bash
# Change Detection（LEVIR-CC，两图对比判断 Yes/No）
PYTHONPATH=<BASELINE>/gdino_remote_sensing:$PYTHONPATH \
<CONDA>/envs/satrs-vlm/bin/python scripts/run_task.py \
  --task change_detection \
  --input-jsonl <input.jsonl> \
  --output-dir <results/> \
  --lora-adapter-path weights/lora/change_detection \
  --resume

# Change Caption（两图变化描述）
PYTHONPATH=<BASELINE>/gdino_remote_sensing:$PYTHONPATH \
<CONDA>/envs/satrs-vlm/bin/python scripts/run_task.py \
  --task change_caption \
  --input-jsonl <input.jsonl> \
  --output-dir <results/> \
  --lora-adapter-path weights/lora/change_detection \
  --resume
```

> Change Detection 与 Change Caption **共用同一 LoRA adapter**（`weights/lora/change_detection/`）。

## 8. 关于 scripts/ 内的开发机默认路径

部分评估/构建脚本（`scripts/eval_vqa_metrics.py`、`scripts/eval_caption_metrics.py`、
`scripts/build_vqa_input.py` 等）的 docstring 示例和 argparse 默认值里含有开发机路径
`/home/tanlala/...`。这些是**示例文档**，运行时需用 CLI 参数传入你的实际路径（如
`--gt /your/path/VRSBench_EVAL_vqa.json`），不会影响核心推理链路。

核心推理入口 `scripts/run_task.py` 的路径全部来自 CLI 参数 + `paths.local.yaml`，
无硬编码。

## 9. 复现基线指标（供核对）

| # | 任务 | 模型 | 关键指标 |
|---|------|------|---------|
| 1 | Grounding | GDINO Swin-T 微调 | Acc@0.5=57.37%, Acc@0.7=46.75%, Mean IoU=0.499（val_expand 8,099） |
| 2 | Detection | GDINO Swin-T | DIOR 跨域：精度 74% / 召回 6%（AP50 0.238，定性报告） |
| 3 | Segmentation | GDINO → SAM3 | 管线成功率 100%, GDINO Acc@0.5=62.0%（100 样本，23 类） |
| 4 | Captioning | Qwen2.5-VL-7B | BLEU-4=0.042, METEOR=0.303, ROUGE-L=0.257, CIDEr=0.068（Caption-500） |
| 5 | VQA | Qwen2.5-VL-7B | Raw EM=28.87%, Norm EM=45.21%（37,409 题） |
| 6 | Change Detection | Qwen2.5-VL-7B + LoRA | Change Acc=91.03%, Object Agree=84.11%, Direction Agree=83.31%（LEVIR-CC 1,929） |
| 7 | Change Caption | Qwen2.5-VL-7B + LoRA | BLEU-4=0.437, METEOR-exact=0.672, ROUGE-L=0.694, CIDEr=1.253 |
| 8 | MME | Qwen2.5-VL-7B | overall EM=42.66%（count 18.88% / color 48.5% / position 60.41%） |

### VQA 逐类 Norm EM（12 类）

| Question Type | 样本数 | Norm EM |
|--------------|-------:|--------:|
| object existence | 7,789 | 74.5% |
| rural or urban | 295 | 67.5% |
| reasoning | 902 | 60.8% |
| object color | 3,550 | 59.4% |
| image | 1,129 | 43.8% |
| object quantity | 6,374 | 40.8% |
| object size | 1,011 | 40.6% |
| object shape | 1,423 | 40.1% |
| object direction | 477 | 38.0% |
| scene type | 3,197 | 30.4% |
| object position | 5,828 | 27.4% |
| object category | 5,434 | 26.2% |

> 详细指标与逐类 breakdown 见各 `results/` 目录（本包不含 results，需自行跑推理复现）。

## 10. 环境要求

- GPU: NVIDIA（GDINO/SAM3 各约 1.5GB，Qwen2.5-VL-7B 约 14GB VRAM）
- CUDA 12.1 + torch 2.5.1（见 `ENVIRONMENT.txt`）
