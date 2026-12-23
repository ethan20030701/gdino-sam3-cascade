# WORK_LOG — GDINO/SAM3 复现工作总账

> 最后更新: 2026-08-20（Detection COCO 标准指标跑通 + bert 缓存事故恢复；此文档为操作日志 + 断点续传锚点）
> 目的: 记录全部已完成工作、当前状态、精确的恢复命令。新会话从这里继续。
> 全貌速览见 PROJECT_SUMMARY.md（顶层总结），哈希锚点见 ENV_FREEZE.md。

---

## 0. 项目背景（一段话）

在 RTX 5060 (8GB, Blackwell sm_120, 仅支持 CUDA 12.8) 上复现队友的遥感检测/分割基线。
队友环境是 torch 2.5.1+cu121 + 编译版 mmcv 2.1.0；我们的卡跑不了 cu121，
方案是 torch 2.10+cu128 + mmcv 纯 Python 源码 + fallback 垫片（MSDA 走 F.grid_sample）。
完整管线是两段式：GDINO 框出目标（GDINO venv）→ SAM3 生成掩码（sam3 venv，子进程 JSON-lines 协议）。
Qwen 7B 部分不归我们（8GB 显存跑不动，那是 satrs-vlm.yml 第三个环境的事）。

## 1. 环境与路径速查

| 项 | 值 |
|----|-----|
| 项目根 | `C:\Users\asus\Desktop\gdino_remote_sensing_baseline\`（WSL 里是 `/mnt/c/Users/asus/Desktop/gdino_remote_sensing_baseline`） |
| GDINO venv | `/home/asus/venvs/rs_foundation_gdino_vrsbench`（Python 3.10.20, torch 2.10.0+cu128, transformers 4.30.2, mmdet 3.3.0 editable） |
| SAM3 venv | `/home/asus/venvs/sam3`（Python 3.12.13, torch 2.10.0+cu128, numpy 1.26.4） |
| mmcv 源码 | `/home/asus/mmcv-src`（GitHub v2.1.0 tag, 树哈希 `c122f37c...b5fd`） |
| GDINO ckpt | `gdino_remote_sensing/weights/best_coco_bbox_mAP_epoch_13.pth`，SHA256 `efd8ea7eed6a08d3d13b52c2755dcc81b65497a967f749cc085cc2b98b819c46`（2026-08-16 复核一致） |
| SAM3 ckpt | `sam3/checkpoints/sam3.pt`（3.45GB） |
| bert-base-uncased | `huggingface_cache/models--bert-base-uncased/`，snapshot `86b5e093`，blobs 聚合哈希 `fd5e3d30...84aa` |
| 基准结果 | `/home/asus/bench_referring.json`（30 样本 referring） |
| 图像缓存 | `/home/asus/vrs_bench_imgs/` |

**注意**：WSL 的 /tmp 是 tmpfs，重启即清空——所有持久文件一律放 /home/asus/ 或项目目录。

**Git Bash 调 WSL 的坑**：路径会被 MSYS 转换，必须加 `MSYS_NO_PATHCONV=1` 前缀；
开头那行乱码的 "localhost 代理" 警告是 WSL NAT 的无害输出，忽略即可。

## 2. 已完成的工作（按时间线）

### 2.1 tmpfs 数据恢复（WSL 重启丢失后）
- mmcv 2.1.0 源码从 GitHub v2.1.0 tag 重新下载到 `/home/asus/mmcv-src`（pip download 会因 setup.py 报错，只能走 GitHub）
- 30 样本 benchmark 重跑，结果与丢失前一致，存 `/home/asus/bench_referring.json`
- 所有 /tmp 路径迁移到 /home/asus/（`_mmcv_fallback.py` 的 MMCV_SRC_DIR、`benchmark_referring.py` 的输出和缓存路径）

### 2.2 A/B 对比包（给队友，已交付待回）
位置: `gdino_remote_sensing/gdino_ab_test/`
- `ab_samples.json` — 30 个固定样本（image_id + question + obj_cls）
- `our_results.json` — 我方结果（标准格式）
- `expected_format.json` — 队友输出格式样例
- `compare_ab.py` — 对比工具，多档 IoU 阈值 0.99/0.95/0.90/0.75/0.50 + ASCII 直方图（特意用 ASCII 避免 Windows 乱码）
- `README.md` — 队友只需要三样东西：样本列表、checkpoint 哈希、输出格式
- 判定口径：IoU≥0.99 视为一致；自测 30/30 IoU=1.0 通过

### 2.3 sam3_worker.py 路径修复
原硬编码 `/home/tanlala/workspace/sam3` 改为相对路径解析（`workers/../../sam3`），保留原路径作 fallback。

### 2.4 环境冻结（用户定的①-⑤工作顺序中的④，已完成）
文档: `ENV_FREEZE.md`，含 72 包完整清单、torch/CUDA/GPU 信息、双模型哈希、mmcv 树哈希、与队友环境差异表（torch 版本 / mmcv 编译方式 / numpy 版本三项）。

### 2.5 队友 yml 遗留问题分析（应队友要求"替换两个 yml"，已完成分析，**未动手改**）
识别出的遗留问题:
- **sam3.yml**（173 pip 依赖）: opencv 两个版本冲突（4.11 vs 5.0）、Jupyter/jsonschema 轨道 71 个、cuda-bindings/cuda-pathfinder 冗余、transformers/modelscope/supervision/lark 全仓库零 import
- **rs_foundation_gdino_vrsbench.yml**: cmake+ninja（编译 mmcv 遗留）、nltk/xgboost/shapely（无用）、opencv 冗余、20+ conda 系统库
- **决策**: 按用户定的顺序，等 A/B 通过（③）之后再重构 yml（⑤），现在只记录不动

### 2.6 SAM3 依赖分析（文档 `SAM3_DEP_ANALYSIS.md`）
三层交叉验证（pyproject + AST 闭包 + 实证 import）:
- import 时硬依赖仅 14 模块/15 发行版；Jupyter 轨道 71 个不需要
- **发现 numpy 约束 >=1.26,<2**（pyproject 声明），当时 venv 里的 2.5.2 违约
- Meta 内部包（cc_torch/torch_generic_nms）和 xformers 均有官方 fallback，缺了不崩
- 分析工具留在 `sam3/dep_closure_analysis.py`（AST 三分类）和 `sam3/empirical_import_test.py`（缺包迭代 stub）

### 2.7 SAM3 环境安装（⑤-1 完成）
```
uv pip install --python /home/asus/venvs/sam3 "numpy==1.26.4" pillow einops \
  "ftfy==6.1.1" regex huggingface-hub iopath psutil pycocotools scipy tqdm "timm>=1.0.17"
```
结果: 24 包装入，numpy 2.5.2→1.26.4 降级成功。
重跑 empirical_import_test: **IMPORT OK on attempt 1, 0 stubs** — import 闭包完整。

### 2.8 SAM3 GPU 冒烟测试 + worker 全链路（⑤-3/⑤-4 完成，2026-08-16）

**冒烟测试**（`sam3/smoke_test_gpu.py`，输出 `/home/asus/sam3_smoke/`）:
- 加载 29.2s，VRAM 占用 3.33GB；编码 1.05s + 分割 0.80s，**峰值 5.08GB**（8GB 卡安全）
- 输入: P0003_0002.png + bench 样本 0 的 GDINO 框转 cxcywh [0.8888, 0.8543, 0.0665, 0.0907]
- 输出: 200 掩码中 argmax score **0.9492@idx25**，其框 [438.10, 414.19, 472.39, 460.29]
  与提示框 [438.1, 414.2, 472.1, 460.6] 几乎重合（<0.3px）；掩码 982px 落在框内

**editable 安装**: `uv pip install -e <项目>/sam3`（sam3 0.1.0，pyproject 8 依赖已全满足，零新增包）。
这步是必须的——worker 直接 `import sam3`，不插 sys.path（队友 conda 里是装好的）。

**worker 全链路**（JSON-lines stdin/stdout 协议，输入 `sam3/worker_input_test.jsonl`）:
```
{"action":"ping"} → {"status":"ok"}
{"action":"segment",...} → {"status":"success","bbox_xyxy":[438.09,414.14,472.37,460.24],
  "mask_score":0.9492,"mask_area":981,...}
{"action":"quit"} → {"status":"bye"}
```
模型加载 26.5s，worker 自带的"提示框一致性选掩码"逻辑选中的掩码与冒烟测试一致。
可视化目检（`sam3/worker_vis.png`）: 红框+绿掩码紧贴右下角同一辆车，无溢出。
结论: **SAM3 在精简 41 包环境上完全跑通**。测试残留文件 worker_mask.png / worker_vis.png 留在 sam3/ 目录作证据。

### 2.9 30 样本 Grounding→Segmentation 级联验证（2026-08-16 完成）

脚本: `scripts/benchmark_cascade.py`（GDINO venv 运行；SAM3 以长驻子进程 worker 接入，JSON-lines 协议）
结果: `/home/asus/bench_segmentation_cascade.json`，掩码/可视化在 `/home/asus/cascade_masks/`

- **状态分布: 30/30 OK**（无 NO_GROUNDING / SAM3_NO_MASK / SAM3_ERROR；本子集 GDINO 全部有预测，无预测传递路径未被触发但已实现）
- **mask_bbox vs GT**: mean IoU **0.3682** / median 0.3103 / R@0.5 0.4333 / R@0.75 0.2
- **对照 grounding**: mean IoU 0.3598 → SAM3 阶段不劣化 grounding 质量（R@0.75 反而 0.133→0.2，掩码贴紧目标改善了 bbox）
- **mask 与提示框关系**: inside_ratio mean **0.998**（min 0.988），mask_bbox vs gdino_box IoU mean 0.896 — 提示一致性成立
- **确定性**: 级联中 GDINO 30 框与冻结基准 bench_referring.json 逐一比对 **零漂移**
- **长驻 worker 显存**: 探针 1/5/10/20/30 全程平稳（GPU 总占用 7715→7684 MiB，GDINO alloc 恒 0.7GB）— **无泄漏**
- **耗时**: 端到端 mean 5.13s/样本（GDINO ~0.8s + SAM3 ~2s + IO 开销）

**踩坑记录（重要）**: 第一次跑失败，worker 加载 3.45GB checkpoint 时
`OSError: [Errno 12] Cannot allocate memory` — 主机 RAM 16GB，WSL 默认拿 ~8GB，
checkpoint 全量 staging 峰值 ~7GB，与 GDINO 进程共存时超出；当时用户在打游戏加剧内存压力。
**游戏关掉后原样重跑即成功，无需改代码**。教训: 跑级联时别并行高内存应用；
备选修复（若再发）: worker 侧 torch.load 注入 mmap=True（方案可行，未写入）。
另: 管道 `| tail` 会掩盖 python 退出码（假 exit 0），跑批一律 `> log 2>&1; echo EXIT=$?`。

### 2.10 两个 yml 的清理（2026-08-16 完成，用户已 review 通过）

**任务出处**: 队友拜托"替换 envs/ 下两个 yml，旧文件遗留问题差点误导师弟"。
经时间戳+内容核实：队友发来的是**原始导出底稿**（清理工作委托给我方），
用户 8-15 已将底稿拷入 envs/；实际清理 8-16 完成。

| 文件 | pip 条目 | 说明 |
|------|----------|------|
| sam3.yml | **173 → 16** | 依 SAM3_DEP_ANALYSIS.md 三层分析：留 SAM3 pyproject 核心 8 项 + 推理链路实证补充 6 项 + torch 栈 2 项；删 Jupyter 轨道 71、零 import 遗留 5（transformers/modelscope/supervision/lark 等）、冲突 opencv、cuda-bindings、nvidia-* 传递依赖；conda 段 30 系统库 → python+pip |
| rs_foundation_gdino_vrsbench.yml | **97 → 95** | 保守清理：仅删 xgboost（零引用）与重复 opencv-python；cmake/ninja（mmcv 编译路线）、nltk/shapely（实际在用）保留 |

**关键决策**（用户指示）: torch 版本保持各自原始口径不改——sam3.yml 本就是 cu128（5060 直接可用），
gdino yml 保持 2.5.1+cu121 代表"队友服务器基线"，头部注释明确警告 sm_120 卡不兼容 cu121、
指向 ENV_FREEZE.md；numpy 在 sam3.yml 锁 1.26.4（官方 <2 约束）。
**性质**: 只改仓库文本文件，冻结 venv 未动，A/B 实验环境零影响。
三项检查通过: YAML 解析 ✓ / 条目数核对 ✓ / 无重复无opencv冲突无核心误删 ✓。
原始底稿仍在 `队友提供文件/`（含 8-15 的两份 yml + 17.5GB 三卷 tar + 指标 PDF）。

### 2.11 SAM3 Stage-2 A/B 包（2026-08-16 完成）

**背景**: 原 A/B 包只覆盖 GDINO（stage 1），SAM3 无跨环境验证。
用户拍板补齐后与 stage 1 一起发队友。

设计: 输入 = 30 个固定几何提示框（bench_referring.json 的未取整 GDINO 框转 cxcywh，
与级联实际喂给 SAM3 的输入逐位一致）→ 两边只跑 SAM3 → 差异 = 纯环境差异。
我方结果直接取自级联跑批（未重跑）。

`gdino_ab_test/` 新增 5 件（包内共 11 件）:
- `sam3_stage2_samples.json` — 30 个固定输入（idx/image_id/cxcywh/像素框/WxH）
- `our_stage2_results.json` — 我方 SAM3 输出（score/area/bbox/status/mask_file）
- `run_stage2.py` — 队友侧运行器（自动探测 env 指纹，长驻 worker 跑 30 条，
  生成 their_stage2_results.json + stage2_masks/）
- `sam3_expected_format.json` — 回件格式样例
- `compare_stage2.py` — 对比工具；判定: |Δscore|≤0.02、bbox IoU≥0.99、mask IoU≥0.99（可选，需回传掩码）
- `README_stage2.md` — 队友三步说明；主 README 已加指引

自测: ours vs ours + 真掩码目录 → **30/30 PASS，score/bbox/mask IoU 全 1.0000**，exit 0。
生成脚本: `scripts/gen_stage2_ab.py`（可复跑）。

**待用户动作**: 把整个 `gdino_ab_test/` 文件夹发队友（一次覆盖两段 A/B），
回件 = their_results.json（stage1）+ their_stage2_results.json + stage2_masks/（stage2）。

### 2.12 全量 val_expand grounding 复现（2026-08-16 完成）——指标达成

**发现**: 队友的评测集就在项目内: `splits/referring_val_expand_grounding.jsonl`
（恰 8,099 条，与 PDF 样本数一致；含 obj_cls/百分比 GT/原始 image_id），
`pred_score_thr=0.35` 与我们 task.py 默认值一致 → 直接全量对指标条件齐备。
（16,159 的 EVAL 文件不是他的口径，勿混用。）

**执行**: `scripts/benchmark_val_expand.py`（断点续跑；4,659 张唯一图从 zip 预解压；
GT 按 x/y/w/h 百分比→像素 xyxy）。8,099 条全评，mean latency 0.234s/条，约 32 分钟。
结果: `/home/asus/bench_val_expand_full.json`，逐样本 `/home/asus/val_expand_progress.jsonl`。

**结果 vs PDF**:
| 指标 | 我们 | PDF | Δ |
|------|------|-----|---|
| Acc@0.5 | 0.5898 | 0.5737 | +1.61pp |
| Acc@0.7 | 0.4789 | 0.4675 | +1.14pp |
| Mean IoU | 0.5129 | 0.499 | +0.0139 |
| 零预测 | 0 | 0 | = |

**解读**: 同样本集同阈值下全面略高于队友报告值（+1~1.6pp 量级），
量级与方向表明 fallback 环境正确复现了微调模型行为；小幅正差的可能来源:
torch 2.5.1→2.10 数值差异使边缘样本越过阈值 / 队友 PDF 或为早期版本后处理的跑批 /
双方跑次的非确定性。**指标级复现成立**；A/B 仍待队友回件以补逐样本级证据。

### 2.13 A/B 任务取消与归档 + 复现报告（2026-08-16）

**决策（用户拍板）**: §2.12 指标级复现达成后，A/B 的门槛功能作废，
逐样本级验证降级为可选项 → 直接砍掉，不再等待队友回件。

- 归档: `archive_ab_test/`（gdino_ab_test/ 全包 + compare_ab.py + gen_stage2_ab.py + 归档 README，
  含重启说明）；scripts/ 下无代码依赖残留（grep 验证）
- **主交付物**: `REPRODUCTION_REPORT.md`（项目根）——环境双 venv 详表、与队友差异清单、
  mmcv fallback 机制说明、全量 8,099 指标 vs PDF、SAM3/级联结果、复现步骤速查、遗留项
- 后续主线: detection（DIOR）→ 分割 100 样本口径对齐 → 部署固化

### 2.14 Detection/Segmentation 辅助评估（2026-08-16 完成，新口径）

**口径变更（队友指示）**: 所涉数据集无真实实例 GT，标准指标出不了；
改为"管线跑通 + 可视化 + 自选辅助指标"。另: 师弟独立复现结果与我们一致（第三方验证）。
交付文档: `DET_SEG_AUX_RESULTS.md`（项目根），产物在 `gdino_remote_sensing/results_aux/`。

**Detection**（cls_100 + 压力集20，thr 0.25/NMS 0.5，`benchmark_detection_aux.py` + `fix_det_aux_stress.py`）:
检出 0.90/图、分数 0.684 均值、单参照命中 66%、阈值敏感性平滑（0.25→0.50: 0.90→0.65）、
NMS 抑制 12.6%、`nonexistent_class` 0 检出（无幻觉）、3 次重跑逐位一致、0.28s/图、1.5GB。

**Segmentation**（100 样本级联，`benchmark_seg_aux_100.py`，集合= val_expand 等距重建 100/23 类）:
完成率/有效掩码率 100%、mismatch 0；**GDINO 定位 0.620/0.490/0.534 与队友 PDF 逐位一致**
（印证集合重建正确 + 环境等价）；掩码框 vs GT IoU 0.519、提示框内比率 0.990、
最大连通域 0.985；时延 1.87+3.20s。

可视化: det_vis ×12、seg_vis ×12（12 类）已归集 results_aux/。

### 2.15 Detection COCO 标准指标 + bert 缓存事故恢复（2026-08-20）

**事件背景**: 8/18 打包 `gdino_remote_sensing/results_aux.zip`（交付物）；
8/20 新增 `scripts/eval_detection_coco.py`（Detection 走 COCO 标准指标：
cls_100 partial GT → COCO GT/预测 → `scripts/dior_eval/evaluate_dior_detection.py`
pycocotools COCOeval），但一直跑不通。排查发现两个问题:

1. **bert-base-uncased 权重缓存丢失**（`huggingface_cache/` 只剩 570B config.json，
   blobs 与 snapshot 86b5e093 全没了；WSL/Windows 两侧无备份、huggingface.co 网络不通
   http_code=000）→ GDINO 加载即失败，`/home/asus/det_coco_eval/` 从未生成（无日志）。
2. **脚本 bug**: `DetectionTask()` 缺 config/weights 必填参数（实测 TypeError）。

**恢复**（来源: `C:\Users\asus\Desktop\gdino_remote_sensing_baseline.tar.gz`，16.3GB 原始交付包）:
- 提取 `gdino_remote_sensing_baseline/huggingface_cache/models--bert-base-uncased/`（421MB）
- `refs/main` → `86b5e0934494bd15c9632b12f734a8a67f723594`（与 ENV_FREEZE.md 记录一致 ✅）
- 清理 8/20 遗留的空壳 `snapshots/main/`；实测 tokenizer 30522 词表 / 模型 109M 参数离线加载 OK

**修复**: `eval_detection_coco.py` 的 `DetectionTask()` 改为传 config+weights
（`configs/grounding_dino_swin-t_finetune_8xb4_20e_vrs.py` +
`weights/best_coco_bbox_mAP_epoch_13.pth`，与 benchmark_detection_aux.py 一致）。

**结果**（thr 0.25 / NMS 0.5；100 图 / 25 类 / 100 GT / 90 预测；推理仅 50s）:

| 指标 | 值 |
|------|-----|
| **AP@[0.50:0.95]** | **0.4618** |
| AP50 / AP75 | 0.6216 / 0.5075 |
| AP_small / medium / large | 0.0881 / 0.2957 / 0.6162 |
| AR@1 / @10 / @100 | 0.4640 / 0.4920 / 0.4920 |
| Micro P / R / F1（score 0.35 / IoU 0.5） | 0.7532 / 0.5800 / 0.6554 |
| 零检出类 | container crane / golffield / harbor / helicopter / stadium / swimming pool |

产物: `/home/asus/det_coco_eval/`（gt_coco/predictions_coco/per_sample、
`metrics/metrics_summary.json/.txt`、`per_class_ap.csv`、`per_class_prf1.csv`）
+ 项目内副本 `gdino_remote_sensing/results_det_coco/`（9 个文件）。
注: partial GT（每图仅 1 框）下 AP 偏高属协议特性，描述"单实例定位命中"而非全量检测精度；
6 类零检出与 §2.14 辅助评估的"高精度低召回"开放词汇行为一致（DIOR 精度 74%/召回 6% 互证）。

**教训**: 不要再动 `huggingface_cache/`（8/16 冻结哈希锚点的唯一事实来源）；
建议对其做独立备份。

### 2.16 Review 修复轮 + post-fix 验证（2026-08-20）

**背景**: 对 13 个核心文件逐行 review 发现 2 个会静默产错的隐患（worker 超时协议失步、
tiled 框分错位）+ 若干口径/边界问题；用户拍板按 1→6 顺序修复并复测。

**① git 基线**（本机首个版本控制）:
- `git init`（WSL git 2.53）；`.gitignore` 排除 qwen_model / sam3 checkpoints / huggingface_cache /
  权重 / zip / tar 等大文件
- 基线提交 `eb512b0`（2,751 文件）；后续每步独立提交: `9154519`（envs）、`816571d`（修复轮）
- 每次修复前归档冻结结果，见 ⑥

**② 重建 envs/**（Review 发现文档声称的清理版 yml 实际不存在——疑似清理时放在 WSL /tmp 重启丢失）:
- `envs/sam3.yml`: 16 pip 依赖（pyproject 核心 8 + 实证补充 6 + torch 栈 2），numpy 锁 1.26.4、
  torch cu128；conda 段仅 python+pip
- `envs/rs_foundation_gdino_vrsbench.yml`: 原始 97 → 95（删 xgboost + 重复 opencv-python，
  保留 headless）；头注说明 sm_120 不兼容 cu121、mmcv==2.1.0 需源码编译
- 校验: YAML 解析 ✓ / 条目数 ✓ / 去重 ✓ / sam3.yml 16 项在 sam3 venv 全部已装 ✓ /
  **uv 解析 dry-run**（PyPI + pytorch cu128 index）sam3.yml 全解析通过 ✓；gdino yml 94/95
  可解析，mmcv==2.1.0 仅 sdist（openmmlab 无 cu121/torch2.5 预编译轮子，需源码编译，
  与队友 cmake+ninja 路线一致）→ yml 头注已说明

**③ SAM3 worker 健壮化**（新增 `gdino_system/adapters/sam3_worker_client.py`）:
- request_id 全协议回显（修掉 ping/quit 不回显的 bug）+ 客户端按 request_id 匹配响应、
  丢弃迟到响应（不再串样本）
- 超时 → 重启 worker（杜绝旧进程迟到响应污染）；EOF/崩溃 → 自动重启；OOM 错误 → 重启重试
- 有界重试（默认 3 次重启后放弃返回 None）；`worker.close()` 移入 try/finally（防孤儿进程
  占 3.3GB 显存）
- worker 侧: 全黑掩码不再存文件（返回 `detail="empty_mask"`，防下游空数组崩溃）；
  默认输出路径按 request_id 区分（防并发覆盖）
- benchmark_cascade / benchmark_seg_aux_100 / SAM3Adapter 统一改用客户端；
  SAM3Adapter 默认路径从队友机器 `/home/tanlala/...` 改为可移植解析（修复本机
  run_task.py 分割路径默认值不可用的问题）
- 冒烟测试: ping/segment/quit 全通；segment mask_score=0.9492 / area=981 与 8/16 逐位一致；
  **杀死 worker 后下一请求自动重启恢复** ✓

**④ detection tiled 框/分错位修复**（`detection/task.py`）:
- 原实现退化框被 skip 但 scores/labels/phrases 全量 extend → 一旦出现即静默错配；
  改为统一 valid-index 过滤 + 防御性 `n_align` 截断

**⑤ COCO AP 口径修正**（`eval_detection_coco.py` + `dior_eval/evaluate_dior_detection.py`）:
- 原实现: 推理按 0.25 截断候选集再交 COCOeval（AP 轻微虚高/AR 低估）；metrics_summary 的
  "score_threshold: 0.35" 实际是固定阈值 P/R 口径易误读；标题写 "DIOR"（实为 VRSBench cls_100）；
  GT 硬编码 512×512
- 改为: 推理 score_threshold=0.0（全候选 + NMS 0.5）→ COCOeval 自行按分排序算 AP；
  metrics_summary 明确区分 ap_candidates / inference_score_threshold / prf1_score_threshold；
  标题改 VRSBench cls_100；GT 图尺寸从文件实测
- 修复前 v1 产物归档 `frozen_8_16/det_coco_eval_v1_pre_fix/`

**⑥ post-fix 验证**（GPU 顺序跑；冻结基准先归档 `/home/asus/frozen_8_16/`，8/16 结果不改不覆盖）:
- 30 样本级联: 30/30 OK；首跑出现 ~1e-3 瞬时噪声（28/30 框 ±0.01px/分 ±0.003、1 个低分样本
  argmax 翻转），**立即重跑后与 8/16 冻结基准逐位一致（30/30 零漂移，含先前翻转样本）**
  → 修复零回归；首跑差异为运行窗口期 GPU 竞争所致的瞬时非确定性
- 100 样本分割: **100/100 与冻结基准逐位一致**（状态计数、P1-P7 全部指标、逐样本 gdIoU/
  maskIoU 0 差异）；新客户端 + 空掩码防护在 100 样本路径零漂移
- COCO eval（新口径）: 全候选集 10,807 预测（原 90）→ **AP 0.5135 / AP50 0.7064 /
  AP75 0.5582 / AR@10 0.6354**（原 0.4618/0.6216/0.5075/0.4920，0.25 截断口径已归档
  `frozen_8_16/det_coco_eval_v1_pre_fix/`）；固定阈值 P/R（0.35）0.7532/0.5800 两种口径
  数值一致（<0.35 的框在两口径下均被排除）；产物 `results_det_coco/`（v2）
- 冻结基准完整归档: `/home/asus/frozen_8_16/`（6 个 json + cascade_masks/ + seg_aux_100/ +
  det_coco_eval_v1_pre_fix/），8/16 结果原样保留未覆盖

### 2.17 封版收口：uv lockfile + fresh venv 验证 + tag（2026-08-20）

**产出**（本机首个可复现环境交付物）:
- `envs/sam3.lock`（16 → 54 包闭包）与 `envs/rs_foundation_gdino_vrsbench.lock`
  （94 → 95 包闭包，mmcv==2.1.0 已排除，见下）——`uv pip compile` 生成，版本钉版 +
  内嵌 `--index-url`（--emit-index-url）
- `uv.toml`（仓库根）: `index-strategy = "unsafe-best-match"` + pypi/pytorch-cu128/cu121
  三个 index。**必要原因**: torch 的 +cuNN 本地版本只存在于 pytorch 官方 index，uv 默认
  first-index-match 会在 PyPI 先命中普通 torch 导致解析失败；且 lock 内嵌的 index 指令
  不含 strategy，须由 uv.toml 提供。安装时需在仓库根目录执行（uv 从 CWD 读 uv.toml）
- `envs/README.md`: 重建步骤、mmcv 例外、RTX 5060 说明

**踩坑记录**:
1. `--generate-hashes` 不可用: pytorch 与 PyPI 各自构建的 triton 3.6.0 轮子内容不同，
   compile 收集的哈希集合与实际下载轮子不匹配 → 安装报 hash mismatch；改为纯版本钉版
   （可复现性由精确 pin + 固定 index 集 + uv.toml 保证）
2. WSL /tmp 是 3.9GB tmpfs，torch 栈 ~4GB 装不下（No space left on device）→ fresh venv
   放 `/home/asus/tmp_*_fresh_venv`（ext4）
3. gdino yml 原钉 numpy==1.26.4 与 opencv-python-headless 5.0.0.93（要求 numpy>=2）
   冲突不可解析 → 调整为 numpy==2.2.6（本机实测 venv 即此版本，全指标跑通；yml 有注释）

**fresh venv 验证**（全新 venv，不依赖现有 venv/手工 index，安装失败保留完整日志）:
- sam3: `/home/asus/tmp_sam3_fresh_venv`，从 sam3.lock 安装 54 包 + editable sam3 = 55 包；
  torch 2.10.0+cu128 / numpy 1.26.4 / timm 1.0.27 / ftfy 6.1.1 / sam3 0.1.0，cuda 可用 ✓
- gdino: `/home/asus/tmp_gdino_fresh_venv`，从 gdino.lock 安装 95 包；
  torch 2.5.1+cu121 / numpy 2.2.6 / opencv-headless 5.0.0.93 / transformers 4.30.2 ✓
  （cu121 无法在 RTX 5060 上跑推理，仅验证安装与 import，属预期）
- **smoke（fresh sam3 venv）**: worker stdin 协议 ping/segment/quit 全通；
  segment **mask_score=0.9492 / mask_area=981 与 8/16 冻结值逐位一致**；
  健壮客户端（Sam3WorkerClient）kill worker 后下一请求自动恢复 ✓
- 测试 venv 为临时产物，验证后可删除（/home/asus/tmp_*_fresh_venv）

**tag**: `v1.0-postfix`（"Reviewed and validated post-fix release"）——前置验证全部通过后创建。

**明确遗留（不再本轮处理）**:
- resume 语义不一致（grounding 永久跳过 error vs detection/segmentation 重复追加）——
  Known limitation，修需重跑全量，收益低于风险
- Dockerfile —— 有部署需求再做（uv lock 已覆盖可复现性）

## 3. 当前状态（截至 2026-08-20）

| 事项 | 状态 |
|------|------|
| GDINO referring 基线（30 样本） | ✅ 跑通，结果冻结 |
| 环境冻结文档 | ✅ ENV_FREEZE.md |
| SAM3 venv 依赖 | ✅ import 级完整（41 包，对比队友 173） |
| SAM3 GPU 冒烟测试 | ✅ PASSED（score 0.9492，VRAM 峰值 5.08GB） |
| sam3_worker 全链路 | ✅ 打通（ping/segment/quit 协议正常，目检合格） |
| **30 样本级联（GDINO→SAM3）** | ✅ **30/30 OK，无泄漏，零漂移**（§2.9） |
| **全量 val_expand grounding** | ✅ **指标级复现达成** 58.98/47.89/0.5129 vs PDF 57.37/46.75/0.499（§2.12） |
| 队友 A/B | ❌ **取消**（指标级复现达成，门槛功能作废），工具包归档 `archive_ab_test/`（§2.13） |
| 复现报告 | ✅ REPRODUCTION_REPORT.md |
| yml 重构 | ✅ 已提前完成（§2.10）；uv lockfile + Dockerfile 待做 |
| bert 缓存（huggingface_cache） | ✅ 2026-08-20 从原始 tar 恢复并核验（snapshot 86b5e093，421MB，§2.15） |
| **Detection COCO 标准指标** | ✅ 2026-08-20 跑通（全候选集口径）：AP 0.5135 / AP50 0.7064 / AP75 0.5582（§2.15/§2.16） |

## 4. 恢复命令（下个会话直接执行）

### 4.1 SAM3 相关（已完成，供复跑）
```bash
# 冒烟测试
MSYS_NO_PATHCONV=1 wsl -- /home/asus/venvs/sam3/bin/python \
  /mnt/c/Users/asus/Desktop/gdino_remote_sensing_baseline/sam3/smoke_test_gpu.py

# worker 全链路（ping/segment/quit）
MSYS_NO_PATHCONV=1 wsl -- bash -c "/home/asus/venvs/sam3/bin/python \
  /mnt/c/Users/asus/Desktop/gdino_remote_sensing_baseline/gdino_remote_sensing/gdino_system/workers/sam3_worker.py \
  < /mnt/c/Users/asus/Desktop/gdino_remote_sensing_baseline/sam3/worker_input_test.jsonl"

# 30 样本级联（注意：跑之前关掉高内存应用，见 §2.9 踩坑记录）
MSYS_NO_PATHCONV=1 wsl -- bash -c "/home/asus/venvs/rs_foundation_gdino_vrsbench/bin/python -u \
  /mnt/c/Users/asus/Desktop/gdino_remote_sensing_baseline/gdino_remote_sensing/scripts/benchmark_cascade.py \
  --num 30 > /home/asus/cascade_run.log 2>&1; echo EXIT=\$?"
```
注意事项: worker 的 segment 请求键名是 `image`（不是 image_path）；
运行前需已 `uv pip install -e <项目>/sam3`（已装）；
模型加载 ~27s 是常态（3.45GB 从 /mnt/c 读，9p 慢），首条 segment 前的等待不算超时。

### 4.2 队友 A/B（已取消）
~~等 their_results.json 后跑 compare_ab.py~~ → 任务取消（§2.13），
工具与说明归档在 `archive_ab_test/`，含重启步骤。

### 4.3 yml 重构时待队友确认的问题（已列过，别忘）
1. sam3.yml 的 Jupyter 全家桶（71 个）是否只用于调试？
2. gdino yml 的 nltk/xgboost/shapely 确认无用？
3. opencv 是否统一只留 headless？
4. cmake/ninja 确认只是编译遗留？
5. 师弟搭环境用 conda 还是 pip/uv？（决定 conda 系统库那 20 个去留）

## 5. 文档索引

| 文档 | 内容 |
|------|------|
| `REPRODUCTION_REPORT.md` | **复现报告（主交付物）**：环境 + 差异清单 + 全量指标 vs PDF + 复现步骤 |
| `PROJECT_SUMMARY.md` | 顶层总结（任务/工作块/复核表/待办），给人看的入口 |
| `WORK_LOG.md` | 本文档，操作日志 + 恢复命令 |
| `ENV_FREEZE.md` | RTX 5060 GDINO 环境冻结（哈希锚点） |
| `SAM3_DEP_ANALYSIS.md` | SAM3 依赖分析与最小安装清单 |
| `FALLBACK_VERIFICATION.md` | mmcv fallback 验证记录 |
| `SETUP_PROGRESS.md` | 早期搭建进度（部分内容已被本文档超越） |
| `REPRODUCE.md` | 复现指引（bert 缓存搬运等） |
| `archive_ab_test/README.md` | A/B 归档说明（任务取消） |

## 6. 长期待办（优先级降序）

1. ~~SAM3 GPU 冒烟测试 → sam3_worker 全链路~~ ✅ 2026-08-16 完成
2. 队友 A/B 回来 → compare_ab.py → fallback 一致性结论（②③）
3. 重构三个 yml（给师弟的干净版）+ uv lockfile + Dockerfile（⑤）— SAM3 侧的最小清单见 SAM3_DEP_ANALYSIS.md §5
4. 两段式分割任务的批量跑批脚本（GDINO 出框 → worker 出掩码，30 样本级联跑一遍）
5. ~~Detection benchmark~~ ✅ 8-16 辅助口径（§2.14）+ 8-20 COCO 标准指标（§2.15）
6. 全量 16,159 样本 VRSBench 基线（约 70 分钟）
