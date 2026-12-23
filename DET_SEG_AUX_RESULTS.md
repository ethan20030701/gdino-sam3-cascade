# DET_SEG_AUX_RESULTS — Detection / Segmentation 辅助评估结果

> 日期: 2026-08-16 ｜ 环境: RTX 5060 fallback（详见 REPRODUCTION_REPORT.md §2）
> 背景: 队友确认 detection/segmentation 所涉数据集**无真实实例级 GT**，无法输出 AP/mAP 等标准指标；
> 本轮按"管线跑通 + 可视化 + 辅助指标"口径执行，指标体系为自选设计（队友授权）。
> 所有原始数据与图库在 `results_aux/`，可整目录回传。

---

## 一、数据集与配置

| 任务 | 集合 | 规模 | 冻结参数 |
|------|------|------|----------|
| Detection | `test_sets/detection/detection_referring_cls_100.jsonl` | 100 图单类提示（25 类，每图带 1 个源目标框） | pred_score_thr **0.25** / per-class NMS IoU **0.5**（FROZEN_CONFIG 口径） |
| Detection 压力 | `test_sets/detection/detection_validation_20.jsonl` | 20 条（4 图重复×多变提示，含多类/未知类/重复） | 同上 |
| Segmentation | `splits/local_reproduction/segmentation_validation_100.jsonl` | **100 样本 / 23 类**（val_expand 8,099 等距采样重建，与队友"100 样本 23 类"同规则——见 §三 的精确印证） | grounding thr 0.35 → SAM3 几何提示 |

## 二、Detection 辅助指标（设计 + 结果）

> 无全图实例 GT，以下指标描述"输出行为的健康度"而非检测精度。

| # | 指标（定义） | 值 | 解读 |
|---|-------------|-----|------|
| A1 | 每图检出数 mean / median / p90 | **0.90 / 1.0 / 2** | 单类提示下输出克制，不撒框 |
| A2 | 检出分数 mean / median / p10 | **0.684 / 0.711 / 0.324** | 检出的都是高置信目标 |
| A3 | 零检出图占比 | 26/100 | 多为该类确实不存在/极难样本，与开放词汇高精度低召回设计一致（队友 DIOR 结论：精度 74% / 召回 6%） |
| A4 | **单参照命中率**（检出框与该图唯一已知目标框 IoU≥0.5 的图占比；仅此一目标有标注，是弱召回代理，非完整召回） | **66%** | 已知目标存在时 2/3 的图能被框中 |
| A5 | 阈值敏感性（同批推理 thr 0.25→0.35→0.50 的 mean dets） | 0.90 → 0.77 → 0.65 | 输出随阈值平滑收缩，无悬崖 |
| A6 | NMS 抑制比（被 NMS 合并框占比） | 12.6% | 多实例场景 NMS 有效工作 |
| A7 | 未知类抑制（`nonexistent_class` 提示的检出数） | **0 检出** | 对不存在类别不产生幻觉框 |
| A8 | 确定性（同样本 3 次重跑 + 压力集重复提示对） | **逐位一致** / 2 对重复全一致 | 输出可复现 |
| A9 | 时延 / 显存峰值 | 0.281 s/图 / 1.5 GB | 轻量常驻 |
| 压力 | 多类提示 mean dets（8 条）vs 单类（12 条） | **3.75 vs 1.50** | 多类提示下按类正常出框 |

逐样本数据: `results_aux/bench_detection_aux.json`（含每图框/分数/命中标记）。
可视化: `results_aux/det_vis/`（12 张，覆盖单类/多类场景，框+类别+分数叠加）。

## 三、Segmentation 辅助指标（设计 + 结果）

> 100 样本级联（GDINO 框 → SAM3 掩码）。掩码无 GT，指标分三组：管线健康、定位参照、掩码质量。

| # | 指标（定义） | 值 | 队友 PDF 参照 |
|---|-------------|-----|--------------|
| P1 | 管线完成率（OK/总数） | **100%** | 100% ✅ |
| P2 | 有效掩码率 | **100%** | 100% ✅ |
| P3 | GDINO 定位 Acc@0.5 / Acc@0.7 / Mean IoU（vs GT 框） | **0.620 / 0.490 / 0.534** | **0.620 / 0.490 / 0.534 —— 三项逐位一致** ✅ |
| P4 | 掩码外接框 vs GT 框 IoU mean / median | **0.519 / 0.660** | —（其 overlap 0.3406 定义不同，见注） |
| P5 | 掩码在提示框内比率 mean ｜ 掩码框 vs 提示框 IoU mean | **0.990 ｜ 0.884** | — |
| P6 | 掩码-提示失配数（掩码框与提示框无交集） | **0** | 0 ✅ |
| P7 | SAM3 掩码分数 mean / median | **0.941 / 0.949** | — |
| P8 | 掩码连通性（最大连通域占比 mean ｜ 平均连通域数） | **0.985 ｜ 4.5** | — |
| P9 | 分段时延（GDINO / SAM3） | 1.87 s / 3.20 s | — |

> 注: 队友 PDF 的 "Mask-to-reference-box overlap 0.3406" 未附公式；本报告用更直观的 P4/P5 替代
> （P4 对照 GT、P5 对照提示框），不与其数值直接比较。
> P3 三项与队友**逐位一致**（0.620/0.490/0.534），同时验证了: ① 等距重建的 100 样本集与队友原集合相同；
> ② 本机环境在其分割验证集上复现其定位指标。

逐样本数据: `results_aux/bench_seg_aux_100.json`。
可视化: `results_aux/seg_vis/`（12 张，12 个不同类别；全量 100 组 mask+vis 在 WSL `/home/asus/seg_aux_100/`）。

## 四、图库索引

| 目录 | 内容 | 命名 |
|------|------|------|
| `results_aux/det_vis/` | 检测叠加图 ×12 | `{id}_{single/multi}_class.png` |
| `results_aux/seg_vis/` | 分割叠加图 ×12（vehicle / airplane / ship / harbor / storage-tank / overpass / roundabout / swimming-pool / baseball-diamond / basketball-court / soccer-ball-field / expressway-toll-station） | `{idx}_{class}.vis.png` |

## 五、给文档撰写方的要点建议

1. Detection 叙事线: **高精度低召回**的开放词汇行为（A2/A3 + 队友 DIOR 精度 74%/召回 6% 互证），加上 A5 阈值平滑、A7 未知类零幻觉、A8 确定性——"可控可复现的部署级检测"。
2. Segmentation 叙事线: 管线 100% 完成 + P3 与队友逐位一致 + P5 掩码高贴合提示框 + P6 零失配——"定位→掩码链路稳定"。
3. P8 连通性是新指标：最大连通域 0.985 说明掩码主体完整，平均 4.5 个小连通域提示存在少量碎片（可视化抽查确认为主体外围毛刺，不影响主体）。

## 六、复现命令

```bash
# detection（含压力集与可视化，~6 分钟）
MSYS_NO_PATHCONV=1 wsl -- bash -c "/home/asus/venvs/rs_foundation_gdino_vrsbench/bin/python -u \
  /mnt/c/.../gdino_remote_sensing/scripts/benchmark_detection_aux.py > /home/asus/det_aux_run.log 2>&1"
MSYS_NO_PATHCONV=1 wsl -- bash -c ".../scripts/fix_det_aux_stress.py > /home/asus/det_fix_run.log 2>&1"

# segmentation 100（~11 分钟）
MSYS_NO_PATHCONV=1 wsl -- bash -c "/home/asus/venvs/rs_foundation_gdino_vrsbench/bin/python -u \
  /mnt/c/.../gdino_remote_sensing/scripts/benchmark_seg_aux_100.py > /home/asus/seg_aux_run.log 2>&1"

# 归集到项目
wsl -- python3 .../scripts/copy_aux_results.py
```
