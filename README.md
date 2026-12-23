# GDINO + SAM3 遥感两段式基线复现（VRSBench）

在消费级 GPU（RTX 5060 8GB, Blackwell sm_120）上，完整复现一套「GroundingDINO Swin-T（VRSBench 微调）→ SAM3 几何提示分割」的遥感开放词汇定位/分割级联基线，并补齐标准指标评测。

> 复现日期 2026-08-16 ～ 08-20 ｜ 本仓库于 2026-10-31 从会话存档复原重建（见 [RECOVERY_NOTES.md](RECOVERY_NOTES.md)）
> 原始工作：队友微调的 GDINO Swin-T + SAM3 两段式基线（VRSBench，NeurIPS 2024）

## 核心结果

### 1. Grounding 全量复现（val_expand，8,099 条 / 4,659 图）

| 指标 | 本复现（RTX 5060） | 队友报告 | 差值 |
|------|-------------------|----------|------|
| Acc@0.5 | **58.98%** | 57.37% | +1.61pp |
| Acc@0.7 | **47.89%** | 46.75% | +1.14pp |
| Mean IoU | **0.5129** | 0.499 | +0.0139 |
| 零预测 | 0 | 0 | 一致 |
| 速度 | 0.234 s/样本（全量约 32 分钟） | — | — |

数据：[results/grounding/bench_val_expand_full.json](results/grounding/bench_val_expand_full.json)（逐样本：[val_expand_progress.jsonl](results/grounding/val_expand_progress.jsonl)）。小幅正差的归因分析见 [REPRODUCTION_REPORT.md](REPRODUCTION_REPORT.md) §4.3。

### 2. 级联分割（GDINO 选框 → SAM3 掩码）

| 实验 | 结果 |
|------|------|
| 30 样本级联 | **30/30 OK**；mask_bbox vs GT mean IoU **0.3682**、recall@0.5 43.3%；两次运行精度**零漂移**（确定性） |
| 100 样本辅助评测 | GDINO 定位三项 **0.620 / 0.490 / 0.534 与队友逐位一致**；掩码-提示框贴合率 0.990；掩码-提示失配 **0** |
| 级联延迟 | 5.13 s/样本（8/16 轮）；8/20 复跑含显存探针 8.47 s，精度零漂移 |

数据：[results/cascade/](results/cascade/)（逐样本 JSON + 全部掩码/可视化 PNG）。

### 3. Detection 标准指标（COCO AP，partial GT，全候选集口径）

| 指标 | 值 |
|------|-----|
| AP@[0.50:0.95] | **0.5135** |
| AP50 / AP75 | 0.7064 / 0.5582 |
| AR@10 | 0.6354 |
| Micro F1（thr 0.35 / IoU 0.5） | 0.6554 |
| 推理规模 | 100 图 / 25 类 / 10,807 预测 / 40s |

数据：[results/detection/det_coco_eval/](results/detection/det_coco_eval/)（manifest 含推理参数、per-class AP、逐样本记录）。行为特征：高精度低召回、未知类零幻觉（[DET_SEG_AUX_RESULTS.md](DET_SEG_AUX_RESULTS.md) A1–A9）。

## 工程亮点

- **mmcv 2.1.0 纯 Python + PyTorch 原生算子 fallback**：sm_120 无 mmcv 预编译轮子，源码编译风险高；改用纯 Python 源码 + `F.grid_sample` 等价实现 MSDA（可变形注意力），同一数学两条执行路径，数值等价性证据链见 [FALLBACK_VERIFICATION.md](FALLBACK_VERIFICATION.md)
- **双 venv 子进程级联**：GDINO（Python 3.10 / transformers 4.30.2 / mmdet 3.3.0）与 SAM3（Python 3.12 / numpy<2）依赖不兼容，以 JSON 行协议（stdin/stdout）跨进程级联，长驻 worker 显存平稳无泄漏
- `_torch_compat.py` 处理 torch 2.6+ `weights_only` 默认值变更

## 环境

| 项 | 值 |
|----|-----|
| GPU | NVIDIA RTX 5060 8GB（sm_120，CUDA ≥ 12.8） |
| 系统 | WSL2 Ubuntu |
| GDINO venv | `/home/asus/venvs/rs_foundation_gdino_vrsbench`（torch 2.10.0+cu128） |
| SAM3 venv | `/home/asus/venvs/sam3`（torch 2.10.0+cu128，numpy 1.26.4） |
| 环境定义 | [envs/rs_foundation_gdino_vrsbench.yml](envs/rs_foundation_gdino_vrsbench.yml) ｜ [envs/sam3.yml](envs/sam3.yml)（16 依赖最小集） |

## 快速开始

```bash
# 1) 按 envs/ 两个 yml 建环境（或参照 docs 内 ENV_FREEZE / SAM3_DEP_ANALYSIS）
# 2) 准备数据与权重 —— 见 data/README.md
# 3) 跑任务（入口统一）
PYTHONPATH=<项目>/gdino_remote_sensing python gdino_remote_sensing/scripts/run_task.py \
    --task grounding|detection|segmentation --input-jsonl <in.jsonl> --output-dir <out/>
# 4) 复现评测
python gdino_remote_sensing/scripts/benchmark_val_expand.py      # grounding 全量
python gdino_remote_sensing/scripts/benchmark_cascade.py --num 30  # 级联
python gdino_remote_sensing/scripts/eval_detection_coco.py       # COCO AP
```

详细步骤与冻结参数（thr 0.35 / 0.25、NMS 0.5、prompt MD5 校验等）：[REPRODUCE.md](REPRODUCE.md) 与 [gdino_remote_sensing/FROZEN_CONFIG.md](gdino_remote_sensing/FROZEN_CONFIG.md)。

## 目录结构

```
├── gdino_remote_sensing/     # 系统主体：gdino_system/（任务/适配器/运行时/worker）、scripts/、configs/
├── mmdetection_gdino_vrsbench/  # mmdet bert.py 兼容补丁 + requirements
├── sam3/                     # SAM3 依赖闭包分析、GPU 冒烟测试
├── envs/                     # 两个 venv 的环境定义
├── archive_ab_test/          # 跨环境 A/B 对比工具包（复现达成后归档）
├── results/                  # 全部评测产物：grounding / cascade（含掩码图）/ detection / 运行日志
├── data/                     # 数据与权重获取说明（本仓库不含数据与权重）
├── REPRODUCTION_REPORT.md    # 复现报告（主文档，含指标、归因、遗留）
├── DET_SEG_AUX_RESULTS.md    # detection/segmentation 辅助指标设计 + 结果
├── FALLBACK_VERIFICATION.md  # mmcv fallback 数值等价性验证
├── WORK_LOG.md               # 全程工作日志（含 bert 缓存事故恢复）
└── RECOVERY_NOTES.md         # 本仓库从会话存档复原的说明与缺口清单
```

## 数据与权重

- 数据集：[VRSBench](https://github.com/lx709/VRSBench)（GitHub 侧 CC BY-SA 4.0；HF 镜像 cc-by-4.0）。`results/` 中的掩码/可视化为其衍生品，使用请注明原数据集出处。
- 权重：GDINO 微调 ckpt、SAM3 `sam3.pt`、bert-base-uncased 缓存**不随本仓库分发**，获取方式见 [data/README.md](data/README.md)。

## License

代码许可待定（建议 MIT）。VRSBench 数据衍生内容遵循其 CC BY-SA 4.0 并注明来源。GDINO/SAM3 模型权重各自遵循上游许可（Grounding DINO: Apache-2.0；SAM3: Meta SAM License）。
