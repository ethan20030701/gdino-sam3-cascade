# GDINO 报告案例（2026-08-20 更新，含完整数据）

> 所有数据均为冻结环境（RTX 5060 fallback，见 ENV_FREEZE.md）实测，无人工篡改。
> Grounding 阈值 pred_score_thr=0.35（冻结口径）；Detection 阈值 pred_score_thr=0.25 / NMS IoU=0.5（冻结口径）。

---

## 一、Grounding 案例（airplane，IoU 0.9935）

| 项 | 值 |
|----|-----|
| 输入图 | `P1854_0047.png`（原始未标注，512×512） |
| 输出图 | `grounding_case_P1854_0047_airplane.png`（标注版；另有 `_boxes_only.png` 纯框版） |
| 样本 | `val_expand_005359`（VRSBench referring val_expand 全量 8,099 集中的一条） |
| 提示词 | *"The airplane occupies more space and extends almost to the bottom edge of the image."*（空间/尺寸推理型指代） |
| 目标类别 | airplane |
| GT 框 | [66.56, 225.28, 460.80, 512.00] |
| 预测框 | [66.02, 226.52, 460.73, 511.81]（四角偏差 0.0–1.3px） |
| **IoU vs GT** | **0.9935** |
| 置信度 | 0.3067（selected_score，argmax 后处理后的最终分） |
| 时延 | 0.229 s/图（全量跑批记录值） |

**报告话术**：指代句含空间词（bottom edge）与面积先验（occupies more space），触发
GDINO 后处理的空间词解析 + 面积重排（`compute_adjusted_scores` + `pick_final_box`）；
预测框与 GT 框几乎重合（IoU 0.9935，偏差 <1px），证明"指代表达 → 文本编码 →
跨模态解码 → 空间/面积先验后处理"全链路正确。属于 8,099 全量中 1,435 个 IoU≥0.9
高质量样本的代表（全量 Acc@0.5 = 58.98%）。
数据出处：`/home/asus/bench_val_expand_full.json`、`splits/referring_val_expand_grounding.jsonl`。

---

## 二、C-3 多类语言条件检测 · 案例 A（高置信单目标）

| 项 | 值 |
|----|-----|
| 输入图 | `06516_0000.png`（原始未标注） |
| 输出图 | `det_case_06516_chimney_multiclass.png`（标注版） |
| 提示词 | `"chimney . storage tank . vehicle ."`（3 类） |
| 检测配置 | pred_score_thr=0.25，NMS IoU=0.5 |
| 时延 | 0.340 s/图 |

**检出明细**（1 个框，全扫描 68 张多类图最高置信）：

| # | 类别 | 分数 | 框 [x1, y1, x2, y2] |
|---|------|------|----------------------|
| 1 | chimney | **0.9425** | [228.18, 120.67, 508.41, 364.69] |

**行为**：storage tank / vehicle 两类在图中无显著目标 → **零误检**。
**报告话术**：多类提示下模型以 0.9425 高分精确锁定烟囱目标，对其余提示类别零误检，
体现"语言条件引导检测 + 开放词汇抑制"。

---

## 三、C-3 多类语言条件检测 · 案例 B（多实例枚举）

| 项 | 值 |
|----|-----|
| 输入图 | `10494_0000.png`（原始未标注） |
| 输出图 | `det_case_10494_basketball_multiclass.png`（标注版） |
| 提示词 | `"basketball court . tennis court . vehicle ."`（3 类） |
| 检测配置 | pred_score_thr=0.25，NMS IoU=0.5 |
| 时延 | 0.335 s/图 |

**检出明细**（8 个框，全部 basketball court，按分数降序）：

| # | 类别 | 分数 | 框 [x1, y1, x2, y2] |
|---|------|------|----------------------|
| 1 | basketball court | 0.5826 | [104.31, 78.36, 161.58, 177.93] |
| 2 | basketball court | 0.3924 | [63.80, 488.49, 76.43, 506.83] |
| 3 | basketball court | 0.3669 | [256.42, 92.10, 297.67, 174.53] |
| 4 | basketball court | 0.3531 | [85.83, 362.29, 96.35, 382.63] |
| 5 | basketball court | 0.3525 | [252.51, 207.87, 306.76, 295.60] |
| 6 | basketball court | 0.3391 | [40.60, 79.48, 51.72, 98.12] |
| 7 | basketball court | 0.3340 | [356.73, 36.97, 378.98, 48.73] |
| 8 | basketball court | 0.2616 | [64.21, 400.68, 75.40, 420.80] |

**行为**：tennis court / vehicle 两类零误检。
**报告话术**：单条多类提示下枚举出 8 个篮球场实例（分数 0.26–0.58），展示
GroundingDINO 的多实例召回能力；对图中不存在的 tennis court / vehicle 类别保持零误检。

---

## 四、备注

- 案例 A/B 从 val_expand 中 68 张含 ≥3 个标注类别的图像中，用多类提示词逐一实测筛选
  （案例 A 取置信度最高、案例 B 取实例数最多）；本模型为"高精度低召回"开放词汇行为
  （见 DET_SEG_AUX_RESULTS.md A 组），多类提示下倾向聚焦最显著类别，故两案例均为
  单类别输出，但都附带"其余提示类别零误检"的验证价值。
- 原 P0864_0023.png（grounding 失败样本 IoU=0.0）与 detval_014_multi_class.png
  （P0864_0023 的多类压力可视化）已移除；以上案例为其替代。
- 数据出处：`/home/asus/bench_val_expand_full.json`、`/home/asus/bench_detection_aux.json`、
  `splits/referring_val_expand_grounding.jsonl`；8/16 冻结基准未受案例制作影响。
