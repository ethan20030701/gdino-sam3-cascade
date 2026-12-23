# REPRODUCTION_REPORT — GDINO + SAM3 遥感基线复现报告

> 完成日期: 2026-08-16 ｜ 更新: 2026-08-20（新增 §4.5 Detection COCO 标准指标；bert 缓存事故恢复见 WORK_LOG §2.15）
> 复现者: asus（RTX 5060 工作站）
> 原始工作: 队友微调的 GDINO Swin-T + SAM3 两段式遥感目标定位/分割基线
> 结论先行: **复现达成**。在队友的精确评测集（8,099 条 val_expand）上，三项指标全面吻合并略优
> （Acc@0.5 58.98% vs 57.37%；Acc@0.7 47.89% vs 46.75%；Mean IoU 0.5129 vs 0.499）；
> SAM3 分割链路功能级 30/30 跑通。跨环境逐样本 A/B 因指标级复现达成而取消（归档于 archive_ab_test/）。

---

## 1. 复现对象

| 项 | 内容 |
|----|------|
| 检测/定位模型 | GroundingDINO Swin-T（队友在 VRSBench 上微调 20 epoch），文本编码器 bert-base-uncased |
| 分割模型 | SAM3（861.2M 参数，几何提示驱动的掩码生成） |
| 管线 | referring expression → GDINO 选框 → 框转 cxcywh → SAM3 掩码 |
| 权重 | GDINO: `best_coco_bbox_mAP_epoch_13.pth`（SHA256 `efd8ea7eed6a08d3d13b52c2755dcc81b65497a967f749cc085cc2b98b819c46`，与队友声明一致）；SAM3: `sam3.pt`（3.45GB）；BERT: 项目内缓存 snapshot `86b5e093`（blobs 聚合哈希 `fd5e3d3007a04ba2...84aa`） |
| 对照指标 | 队友《各任务指标汇总.pdf》：grounding val_expand 8,099 条，Acc@0.5 57.37% / Acc@0.7 46.75% / Mean IoU 0.499 / 零预测 0 / pred_score_thr 0.35 |

## 2. 复现环境

### 2.1 硬件与系统

| 项 | 值 | 约束 |
|----|-----|------|
| GPU | NVIDIA RTX 5060，7.96GB，Blackwell **sm_120** | 仅支持 CUDA ≥ 12.8 → 无法使用队友的 torch 2.5.1+cu121 |
| 主机 RAM | 16GB（WSL2 默认上限 ~8GB） | SAM3 checkpoint 加载峰值 ~7GB，跑批时不可并行高内存应用 |
| 系统 | WSL2 Ubuntu，Windows 侧项目目录经 /mnt/c 访问 | 9p 文件系统较慢，大文件加载 ~27s 属正常 |

### 2.2 双 venv 结构（因依赖不兼容分进程）

两模型以**子进程 + JSON 行协议**（stdin/stdout）级联：GDINO 主进程持有 SAM3 worker 子进程。

| | GDINO venv | SAM3 venv |
|---|-----------|-----------|
| 路径 | `/home/asus/venvs/rs_foundation_gdino_vrsbench` | `/home/asus/venvs/sam3` |
| Python | 3.10.20 | 3.12.13 |
| 包数 | 79 | 55（最小集：16 直装 + 传递 + torch 栈 + editable sam3） |
| torch | 2.10.0+cu128 | 2.10.0+cu128 |
| 关键版本 | transformers 4.30.2 / tokenizers 0.13.3 / mmdet 3.3.0 (editable) / mmengine 0.10.7 / numpy 2.2.6 | numpy **1.26.4**（SAM3 官方约束 <2）/ timm 1.0.28 / ftfy 6.1.1 / sam3 0.1.0 (editable) |
| 完整清单 | ENV_FREEZE.md §4 | SAM3_DEP_ANALYSIS.md §5 |

### 2.3 与队友环境的差异清单（复现的有效性边界）

| 维度 | 队友 | 我们 | 影响评估 |
|------|------|------|----------|
| torch | 2.5.1+cu121 | 2.10.0+cu128 | 数值差异，指标 ±1~2pp 量级（见 §4.3） |
| mmcv | 2.1.0 CUDA 编译版 | 2.1.0 **纯 Python 源码 + fallback 垫片** | 结构性差异，详见 §2.4 |
| numpy | 1.26.4 | 2.2.6（GDINO 侧） | 实测无影响 |
| transformers / Python | 4.30.2 / 3.10 | 一致 | 无 |
| GPU | 服务器卡 | RTX 5060 sm_120 | kernel 选择差异，与 torch 项合并归因 |

### 2.4 mmcv fallback 机制（本复现的核心工程决策）

RTX 5060（sm_120）只能跑 CUDA 12.8，而 mmcv 2.1.0 没有 torch 2.10+cu128 的预编译轮子，
源码编译对 torch 2.10 头文件兼容风险高。采用方案：

- mmcv 2.1.0 **纯 Python 源码**（GitHub v2.1.0 tag，`/home/asus/mmcv-src`，Python 树哈希 `c122f37ca534e833...b5fd`）
- `_mmcv_fallback.py` 垫片：`load_ext()` 打桩、`IS_CUDA_AVAILABLE=False`
- GDINO 骨干必需的 MSDA（可变形注意力）等算子改用 **PyTorch 原生 `F.grid_sample`** 等价实现
  （torch 2.10 官方 wheel 自带 sm_120 支持）
- `_torch_compat.py`：处理 torch 2.6+ `weights_only` 默认值变更

即：**同一数学、两条执行路径**（他的 mmcv CUDA kernel vs 我们的 PyTorch 原生算子）。
数值验证与等价性证据链见 `FALLBACK_VERIFICATION.md` + 本报告 §4。

## 3. 评测设置

| 项 | 值 |
|----|-----|
| 评测集 | `splits/referring_val_expand_grounding.jsonl`（队友的精确评测集，**8,099 条**，4,659 张唯一图，含 obj_cls 与百分比 GT） |
| 置信度阈值 | pred_score_thr = 0.35（与队友 PDF 声明一致，task.py 默认值） |
| 后处理 | 面积先验 + 空间词解析 + 关系重排（postprocess.py，与队友同一套代码） |
| 脚本 | `scripts/benchmark_val_expand.py`（断点续跑，GT 按 x/y/w/h 百分比→像素 xyxy） |
| 图像 | 从 VRSBench zip 预解压 4,659 张至 `/home/asus/vrs_bench_imgs/` |

## 4. 结果

### 4.1 主结果：全量 grounding（8,099 条 val_expand）

| 指标 | 本复现（RTX 5060） | 队友报告（PDF） | 差值 |
|------|-------------------|----------------|------|
| **Acc@0.5** | **58.98%** | 57.37% | +1.61pp |
| **Acc@0.7** | **47.89%** | 46.75% | +1.14pp |
| **Mean IoU** | **0.5129** | 0.499 | +0.0139 |
| Median IoU | 0.6765 | — | — |
| 零预测 | **0** | 0 | 一致 |
| 速度 | 0.234 s/样本（全量约 32 分钟） | — | — |

数据: `/home/asus/bench_val_expand_full.json`（逐样本: `/home/asus/val_expand_progress.jsonl`）。

### 4.2 分割链路（SAM3）

| 实验 | 结果 |
|------|------|
| GPU 冒烟（单样本） | 加载 29.2s / 显存 3.33GB；推理 1.05+0.80s / 峰值 5.08GB；提示框与最高分框（0.9492）偏差 <0.3px |
| worker 协议 | ping/segment/quit 全通；提示框一致性选掩码逻辑正常；目检合格 |
| **30 样本级联** | **30/30 OK**；mask_bbox vs GT mean IoU **0.3682**（grounding 单段 0.3598，SAM3 段不劣化）；mask 在提示框内比率 mean **0.998**；级联框与单独基准**零漂移**；长驻 worker 显存全程平稳（7715→7684 MiB，无泄漏）；端到端 5.13 s/样本 |

数据: `/home/asus/bench_segmentation_cascade.json`，掩码 `/home/asus/cascade_masks/`。
注: VRSBench 无掩码级 GT，队友口径亦为辅助几何指标（其 100 样本 overlap=0.3406），逐口径对齐属后续工作。

### 4.3 与队友指标小幅正差（+1~1.6pp）的归因

同样本、同阈值、同权重下三项指标一致小幅偏高，模式指向**数值边缘效应**而非系统偏差：
torch 2.5→2.10 与 GPU 架构的 kernel 差异（含 mmcv fallback 路径）使少量压线样本越过 0.5/0.7 阈值；
另一可能来源为队友 PDF 记录的是早期版本代码的跑批。原计划用跨环境 A/B 逐样本定位此差值，
因指标级复现已达成而取消（工具包归档于 `archive_ab_test/`，可随时重启）。

### 4.4 环境自洽性证据

- 30 样本基准与全量为同一环境两次独立运行，级联 GDINO 框与基准**零漂移**（确定性）
- 冻结记录（ENV_FREEZE.md）当日复核：79+55 包清单、三个哈希锚点（GDINO ckpt / mmcv 树 / bert blobs）逐一比对一致

### 4.5 Detection 标准指标（COCO AP，partial GT）—— 2026-08-20 补充（8-20 晚更新为全候选集口径）

8/16 时队友口径为"所涉数据集无实例级 GT，出不了标准指标"；后确认 `cls_100` 测试集带
**partial GT**（每图 1 个 `source_bbox_xyxy`，25 类 × 4 图），故补做 COCO 标准评估：

- 脚本: `scripts/eval_detection_coco.py`（NMS 0.5 + **无分数截断（score_threshold=0.0）**，
  全候选集交 COCOeval 自行按分排序 → `scripts/dior_eval/evaluate_dior_detection.py`，
  pycocotools COCOeval）
- 规模: 100 图 / 25 类 / 100 GT 标注 / **10,807 预测**（全候选；冻结 thr 0.25 仅作 provenance
  记录在 manifest）；推理 40s
- **结果（全候选集口径，2026-08-20 晚）: AP@[0.50:0.95] 0.5135 ｜ AP50 0.7064 ｜
  AP75 0.5582 ｜ AR@10 0.6354**
  （AP_small/medium/large = 0.1594 / 0.3322 / 0.6859；
  Micro P/R/F1@0.35/0.5 = 0.7532 / 0.5800 / 0.6554；
  零检出类: container crane / golffield / harbor / helicopter / stadium / swimming pool
  —— 与 §4.2 辅助评估"高精度低召回"开放词汇行为一致）
- ⚠️ 口径说明: 早期版本在推理时按 0.25 截断候选集再算 AP（AP 0.4618 / AP50 0.6216，
  已归档 `frozen_8_16/det_coco_eval_v1_pre_fix/` 与项目内 `results_det_coco_v1_0.25truncated/`）；
  规范做法是**全候选集**（本次 0.5135 等）。固定阈值 P/R（0.35）在两种口径下数值一致
  （<0.35 的框均被排除）。引用本报告指标请注明"全候选集口径"。
- 数据: `/home/asus/det_coco_eval/`（manifest.json 含推理参数、metrics_summary.json/.txt、
  per_class_ap.csv、per_sample.json）；项目内副本 `gdino_remote_sensing/results_det_coco/`
- 注: partial GT（每图单实例）下 AP 数值偏高属协议特性，描述"单实例定位命中"而非
  全量检测精度；如需全量 AP 需补全实例级标注

**环境事故记录**: 本次跑批前发现 `huggingface_cache` 的 bert 权重缓存缺失
（仅剩 570B config.json，blobs/snapshot 全丢、网络不通无法重下），已从原始交付包
`C:\Users\asus\Desktop\gdino_remote_sensing_baseline.tar.gz`（16.3GB）提取恢复
（snapshot `86b5e093`，421MB，与 ENV_FREEZE.md 哈希一致）；详情见 WORK_LOG §2.15。

## 5. 复现步骤（本机速查）

```bash
# 1) grounding 全量（~32 分钟，断点续跑）
MSYS_NO_PATHCONV=1 wsl -- bash -c "/home/asus/venvs/rs_foundation_gdino_vrsbench/bin/python -u \
  /mnt/c/Users/asus/Desktop/gdino_remote_sensing_baseline/gdino_remote_sensing/scripts/benchmark_val_expand.py \
  > /home/asus/val_expand_run.log 2>&1; echo EXIT=\$?"

# 2) 30 样本级联（~5 分钟；跑前关闭高内存应用，见 WORK_LOG §2.9）
MSYS_NO_PATHCONV=1 wsl -- bash -c "/home/asus/venvs/rs_foundation_gdino_vrsbench/bin/python -u \
  /mnt/c/Users/asus/Desktop/gdino_remote_sensing_baseline/gdino_remote_sensing/scripts/benchmark_cascade.py \
  --num 30 > /home/asus/cascade_run.log 2>&1; echo EXIT=\$?"
```

环境搭建细节: ENV_FREEZE.md（GDINO 侧）、SAM3_DEP_ANALYSIS.md（SAM3 侧最小依赖）、
REPRODUCE.md（bert 缓存搬运等）。清理后的环境定义: `envs/sam3.yml`（16 依赖）与
`envs/rs_foundation_gdino_vrsbench.yml`（队友基线口径，95 依赖）。

## 6. 遗留与后续

| 项 | 状态 |
|----|------|
| Grounding 指标级复现 | ✅ 本报告 §4.1；另获师弟独立复现一致（第三方验证，2026-08-16 队友确认） |
| Detection 辅助评估（无 GT 口径） | ✅ 见 `DET_SEG_AUX_RESULTS.md` §二 |
| **Detection 标准指标（COCO AP，partial GT）** | ✅ 2026-08-20（全候选集口径）：AP 0.5135 / AP50 0.7064 / AP75 0.5582（§4.5） |
| bert 权重缓存（huggingface_cache） | ✅ 2026-08-20 从原始 tar 恢复并核验（WORK_LOG §2.15） |
| Segmentation 辅助评估（100 样本） | ✅ GDINO 定位三项与队友 PDF **逐位一致**（0.620/0.490/0.534）；见 `DET_SEG_AUX_RESULTS.md` §三 |
| 跨环境逐样本 A/B | 取消，归档 `archive_ab_test/` |
| 部署固化（uv lockfile / Docker） | ⬜ 后续 |
