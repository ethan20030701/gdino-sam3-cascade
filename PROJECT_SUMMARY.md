# PROJECT_SUMMARY — RTX 5060 遥感基线复现工作总结

> 生成日期: 2026-08-16（所有数据经当日实际复核，非转录）
> 更新: 2026-08-20（新增 §2⑨：bert 缓存事故恢复、Detection COCO 标准指标、Review 修复轮；详见 WORK_LOG §2.15/§2.16）
> 定位: 全部工作的顶层总结。操作细节见 WORK_LOG.md，哈希锚点见 ENV_FREEZE.md。

---

## 1. 任务与约束

**任务**: 在本机 RTX 5060 上复现队友的遥感目标基线系统——GDINO 检测/grounding（30 样本 referring 基准 + 后续全量）+ SAM3 分割（两段式：GDINO 框 → SAM3 掩码）。Qwen 7B 不在本机范围。

**硬约束**:
- RTX 5060 = Blackwell sm_120，**仅支持 CUDA 12.8**，队友的 torch 2.5.1+cu121 装了也跑不了 → 必须自建 torch 2.10+cu128 路线
- 队友 mmcv 2.1.0 是 CUDA 编译版，无 cu128 预编译轮子 → 自建纯 Python 源码 + fallback 方案
- WSL 的 /tmp 是 tmpfs，重启即失 → 所有持久物放 /home/asus/ 与项目目录

## 2. 完成的工作（七块）

### ① GDINO 环境搭建与基线跑通（最早完成）
- venv `/home/asus/venvs/rs_foundation_gdino_vrsbench`（Python 3.10.20，79 包）
- mmcv 2.1.0 纯源码（GitHub v2.1.0 tag → `/home/asus/mmcv-src`）+ `_mmcv_fallback.py` 垫片：`load_ext()` 打桩、`IS_CUDA_AVAILABLE=False`、MSDA 走 `F.grid_sample` 回退
- `_torch_compat.py` 处理 torch 2.6+ 的 `weights_only` 默认值变更
- mmdet 3.3.0 editable 指向项目内 `mmdetection_gdino_vrsbench/`
- **30 样本 referring benchmark 跑通**，结果 `/home/asus/bench_referring.json`（WSL 重启丢过一次 tmpfs，重跑结果一致）

### ② tmpfs 灾后恢复
- mmcv 源码从 GitHub 重新下载（pip download 会因 setup.py 崩，只能走 tag tarball）
- benchmark 重跑验证一致；全部 /tmp 路径迁移到 /home/asus/

### ③ A/B 对比包（已制备，后因指标级复现达成而**取消并归档**）
两段式 A/B（GDINO 框 / SAM3 掩码）工具包制备完整、双段自测 30/30——
但 §2⑧ 全量指标复现达成后，A/B 的门槛功能作废，2026-08-16 用户拍板砍掉。
全部工具与说明归档于 `archive_ab_test/`（含重启步骤）。

### ④ 环境冻结（用户定的工作纪律：先固化证据再重构）
`ENV_FREEZE.md`：72+ 包全清单、torch/CUDA/GPU 信息、双模型哈希、mmcv 树哈希、与队友环境差异表（torch 2.5.1↔2.10.0、编译版 mmcv↔fallback、numpy 1.26.4↔2.2.6）。

### ⑤ 队友 yml 遗留问题诊断与清理（应队友要求，已完成）
- 诊断: `sam3.yml` 173 个 pip 依赖中 **71 个是 Jupyter/jsonschema 轨道**；opencv 4.11 与 5.0 冲突共存；transformers/modelscope/supervision/lark 在整个 sam3 仓库**零 import**（跨项目混装遗留）。`rs_foundation_gdino_vrsbench.yml`：xgboost 零引用、opencv 冗余
- **清理已执行（2026-08-16，用户 review 通过）**: sam3.yml 173→16（依依赖分析留最小推理集），gdino yml 97→95（保守：删 xgboost+重复 opencv，保留 cmake/ninja/nltk/shapely）
- torch 版本保持原始口径（sam3 cu128 / gdino cu121+sm_120 警告注释），只改仓库文本、冻结 venv 零影响；详见 WORK_LOG §2.10
- 分析工具沉淀: `sam3/dep_closure_analysis.py`（AST 闭包三分类）+ `sam3/empirical_import_test.py`（缺包迭代实证）

### ⑥ SAM3 环境搭建与全链路跑通（本轮完成）
- 三层依赖分析（pyproject + AST + 实证）→ 最小清单 **16 直装 + 传递 ≈ 41 包**（队友 173 个的 1/4）
- 修正 numpy 违约（venv 原 2.5.2 → pyproject 要求 <2 → 钉 1.26.4）
- import 实证: **0 stub 缺失**
- `uv pip install -e sam3`（editable，零新增依赖，使 worker 的 `import sam3` 可用）
- **GPU 冒烟测试 PASSED**: 加载 29.2s / 显存 3.33GB；推理 1.05s + 0.80s / 峰值 5.08GB（8GB 卡安全）；GDINO 提示框 → SAM3 最高分 0.9492 框偏差 <0.3px，掩码 982px 落在框内
- **worker 全链路打通**: JSON-lines 协议 ping/segment/quit 全通，提示框一致性选掩码逻辑工作正常，可视化目检合格（红框+绿掩码紧贴同一车辆，无溢出）

### ⑦ 30 样本 Grounding→Segmentation 级联验证（本轮完成）脚本 `scripts/benchmark_cascade.py`，结果 `/home/asus/bench_segmentation_cascade.json`：
- **30/30 OK**（四态状态机：OK / NO_GROUNDING / SAM3_NO_MASK / SAM3_ERROR，本子集全部 OK）
- mask_bbox vs GT mean IoU **0.3682**（grounding 单段 0.3598 → SAM3 不劣化，R@0.75 还从 0.133 提到 0.2）
- mask 在提示框内比率 mean **0.998**，mask_bbox vs 提示框 IoU mean 0.896 — 提示一致性成立
- 级联 GDINO 框与冻结基准**零漂移**（确定性验证）
- 长驻 worker 显存全程平稳（探针 1/5/10/20/30：7715→7684 MiB）— **无泄漏**
- 端到端 mean 5.13s/样本
- 踩坑: 首跑 ENOMEM（用户打游戏 + WSL 8GB 上限 + ckpt staging 峰值 ~7GB 三者叠加），关游戏后原样重跑即过；详见 WORK_LOG §2.9

### ⑧ 全量 val_expand grounding 复现（本轮完成）——指标级复现达成
- 发现队友评测集就在项目内（`splits/referring_val_expand_grounding.jsonl`，8,099 条，`pred_score_thr=0.35` 一致），直接全量对 PDF 指标
- `scripts/benchmark_val_expand.py` 断点续跑，0.234s/样本，32 分钟跑完 8,099 条
- **结果: Acc@0.5 58.98%（PDF 57.37）、Acc@0.7 47.89%（PDF 46.75）、Mean IoU 0.5129（PDF 0.499）、零预测 0（=）**
- 同样本集同阈值下全面略优 +1~1.6pp → fallback 环境正确复现微调模型；小幅正差归因于 torch 版本数值/版本时点/跑次非确定性
- 结果: `/home/asus/bench_val_expand_full.json`；详见 WORK_LOG §2.12

### ⑨ 8/18–8/20 追加工作（2026-08-20 更新）
- **8/18**: `gdino_remote_sensing/results_aux.zip`（辅助评估结果打包，交付物）
- **8/20 bert 缓存事故与恢复**: `huggingface_cache/` 的 bert 权重意外丢失（只剩 config.json、
  网络不通），已从原始交付包 `gdino_remote_sensing_baseline.tar.gz`（16.3GB）提取恢复并核验
  （snapshot 86b5e093，421MB）；详见 WORK_LOG §2.15
- **8/20 Detection COCO 标准指标**: 新脚本 `scripts/eval_detection_coco.py`（cls_100 partial GT →
  pycocotools COCOeval）；修掉 `DetectionTask` 缺参 bug 后跑通；初版 AP 0.4618 / AP50 0.6216
  （0.25 截断候选集）；后经 Review 改为**全候选集口径**并重跑（见下 §2⑩/§4.5）
- **8/20 代码 Review 与修复轮**: 对 13 个核心文件逐行 review，修复①SAM3 worker 客户端
  （request_id 匹配/超时/崩溃/OOM 自愈/finally 关闭）②tiled 框分错位 ③COCO AP 口径
  ④重建 `envs/`（sam3.yml 16 依赖 / gdino yml 95 依赖，uv dry-run + venv 交叉核验）；
  详见 WORK_LOG §2.16

### ⑩ post-fix 验证（2026-08-20）
- 修复后重跑 30 样本级联（30/30 与冻结基准逐位一致，零漂移）/ 100 样本分割
  （100/100 逐位一致）/ COCO 评估（全候选集口径 AP 0.5135 / AP50 0.7064）；
  冻结基准归档 `/home/asus/frozen_8_16/`（8/16 结果未覆盖）；详见 WORK_LOG §2.16

## 3. 复核结果（2026-08-16 当日实测）

| 检查项 | 结果 |
|--------|------|
| GDINO venv | ✅ 79 包，torch 2.10.0+cu128 |
| SAM3 venv | ✅ 55 包（16 直装 + 传递依赖 + 原有 torch/CUDA 栈 + editable sam3），关键 pin 全对（numpy 1.26.4 / ftfy 6.1.1 / timm 1.0.28 / sam3 0.1.0 editable） |
| GDINO ckpt SHA256 | ✅ `efd8ea7eed6a08d3...` 与 A/B 包声明一致 |
| mmcv 树哈希 | ✅ `c122f37ca534e83...` 与 ENV_FREEZE.md 一致 |
| bert blobs 聚合哈希 | ✅ `fd5e3d3007a04ba2...` 一致 |
| bench_referring.json | ✅ 30 样本 |
| 冒烟产物 | ✅ /home/asus/sam3_smoke/ 四个文件 |
| worker 存活 | ✅ ping → `{"status": "ok"}` |
| A/B 包完整性 | ✅ 五件套齐全（已归档 archive_ab_test/） |
| bert 缓存（huggingface_cache） | ✅ 2026-08-20 从原始 tar 恢复并核验（snapshot 86b5e093，421MB） |
| Detection COCO 标准指标 | ✅ 2026-08-20 跑通；post-fix 全候选集口径重跑后更新（§4.5） |

## 4. 环境与关键路径速查

| 项 | 值 |
|----|-----|
| GDINO venv | `/home/asus/venvs/rs_foundation_gdino_vrsbench`（Py3.10.20） |
| SAM3 venv | `/home/asus/venvs/sam3`（Py3.12.13） |
| mmcv 源码 | `/home/asus/mmcv-src`（v2.1.0 tag） |
| GDINO ckpt | `gdino_remote_sensing/weights/best_coco_bbox_mAP_epoch_13.pth` |
| SAM3 ckpt | `sam3/checkpoints/sam3.pt`（3.45GB，加载 ~27s 因走 /mnt/c 的 9p） |
| bert 缓存 | `huggingface_cache/models--bert-base-uncased/`（snapshot 86b5e093） |
| 基准/图像 | `/home/asus/bench_referring.json`、`/home/asus/vrs_bench_imgs/` |
| 跑 WSL 命令 | 前缀 `MSYS_NO_PATHCONV=1`（防 Git Bash 路径转换） |

## 5. 文档索引

| 文档 | 用途 |
|------|------|
| **`REPRODUCTION_REPORT.md`** | **复现报告（主交付物）**：环境 + 差异 + 指标 vs PDF + 复现步骤 |
| `PROJECT_SUMMARY.md` | 顶层总结 |
| `WORK_LOG.md` | 操作日志 + 恢复命令（断点续传入口） |
| `ENV_FREEZE.md` | 环境冻结哈希锚点 |
| `SAM3_DEP_ANALYSIS.md` | SAM3 依赖分析与最小安装清单 |
| `FALLBACK_VERIFICATION.md` | mmcv fallback 验证 |
| `SETUP_PROGRESS.md` / `REPRODUCE.md` | 早期记录（部分被上面超越） |

## 6. 待办（按优先级）

1. ~~A/B~~ ❌ 已取消归档（指标级复现达成；archive_ab_test/）
2. ~~Detection benchmark~~ ✅ 2026-08-16 完成（新口径：辅助指标，无 GT；DET_SEG_AUX_RESULTS.md）
3. ~~全量 grounding 8,099 样本~~ ✅ 指标级复现达成（§2⑧）；另获师弟第三方一致验证
4. ~~分割 100 样本口径对齐~~ ✅ 2026-08-16 完成（GDINO 三项定位指标与队友逐位一致 0.620/0.490/0.534）
5. 部署固化: uv lockfile + Dockerfile（envs/ 两个 yml 已重建，见 §2⑨）
6. ~~重构 yml~~ ✅ 2026-08-16 完成（§2⑤）；envs/ 重建 2026-08-20（§2⑨）
7. ~~30 样本两段式级联~~ ✅ 2026-08-16 完成（§2⑦）；2026-08-20 健壮化后复测零漂移（§2⑩）
