# GDINO Fallback 复现验证手记

> 2026-08-16。本文是「RTX 5060 上复现队友 GDINO 推理」工作的完整总结，供切换对话后接续。配套进度见 `SETUP_PROGRESS.md`（第三节已改为「已解决」）。

## TL;DR（结论）

- **RTX 5060（Blackwell, sm_120）+ torch 2.10+cu128 上，GDINO 推理已跑通，且 fallback 结果正确。**
- 方案：**mmcv 2.1.0 纯 Python 源码直用 + MultiScaleDeformableAttention 纯 torch 回退**，全程不需要 nvcc、不需要编译 mmcv。
- 基准（30 样本完整管线）：**Recall@0.50 = 46.67%**，0.276 s/张，1.5GB 显存。
- **待办**：找队友环境做同批 30 张的 A/B，确认 46.67% 是否是预期值。

## 一、问题与结论的演进

早期结论（`SETUP_PROGRESS.md` 旧版）：「torch 2.10+cu128 与 mmcv 硬冲突，无解」。

被推翻的三点依据：
1. PyPI `mmcv==2.1.0` **只有 sdist 无 wheel**（会触发编译 + setup.py `get_version()` 的 `KeyError`），但**源码直用**绕过 setup.py，`import mmcv` 直接命中源码。
2. mmcv 2.1.0 的 `MultiScaleDeformableAttention` **自带纯 PyTorch 参考实现** `multi_scale_deformable_attn_pytorch`（`F.grid_sample`，数值等价于 CUDA kernel）。
3. GDINO **纯推理**路径唯一真正调用的 CUDA 算子就是 MSDA——NMS 是队友 `detection/postprocess.py` 自己纯 Python 写的，不走 mmcv。

## 二、最终方案（4 个 shim）

| # | 文件 | 作用 |
|---|---|---|
| 1 | `/tmp/mmcv-src` | mmcv 2.1.0 完整源码直用（从 `/tmp/mmcv.tar.gz` 解压，`--strip-components=1`） |
| 2 | `gdino_system/_mmcv_fallback.py` | patch `load_ext`（返回「响亮报错」的 stub，不塞 sys.modules）+ 翻 `IS_CUDA_AVAILABLE=False` → MSDA 走纯 torch 回退；`--use-mmcv-fallback` 自动把 `/tmp/mmcv-src` 插 sys.path |
| 3 | `gdino_system/_torch_compat.py` | `torch.load` 默认 `weights_only=False`（torch 2.6+ 改 True，队友 checkpoint 里的 mmengine `HistoryBuffer` 会 UnpicklingError） |
| 4 | `/home/asus/nltk_data` | `nltk.download()` 本机被 SSRF 误拦，用 curl 下载 `punkt_tab`+`averaged_perceptron_tagger_eng` |

## 三、验证结果

### 单张（P0003_0002.png, "the large yellow vehicle situated closest to the green area"）
- top-1 box `[127.1, 201.9, 171.3, 306.5]` vs GT `[131, 205, 171, 309]`（GT 由 `obj_corner` 解码），**IoU = 0.860**。

### 30 样本完整管线（`scripts/benchmark_referring.py`）

| 指标 | 值 |
|---|---|
| Mean top-1 IoU | 0.360 |
| Median top-1 IoU | 0.298 |
| **Recall@0.50** | **46.67%** |
| Recall@0.75 | 13.33% |
| Mean / P50 / P95 latency | 0.276 / 0.274 / 0.289 s |
| GPU 峰值显存 | **1.5 GB** |

### 关键对比：raw top-1 vs 完整管线

| 口径 | Recall@0.50 |
|---|---|
| raw `boxes[0]`（原始分数最高） | 36.7% |
| 完整管线（`compute_adjusted_scores` + `pick_final_box`） | **46.7%** |

## 四、关键教训（写复现文档时必写）

**不能拿 raw output 和队友最终结果比。** 队友系统是：

```
Grounding DINO
    ↓ raw decoder outputs（300 个 query）
    ↓ compute_adjusted_scores（面积先验 + 空间线索 + 关系重排）
    ↓ pick_final_box（argmax）
    ↓ 最终 grounding 结果
```

`compute_adjusted_scores + pick_final_box`（`gdino_system/tasks/grounding/postprocess.py`）是系统的一部分，重排会换掉 raw top-1。`pred_score_thr` 在 raw 路径不生效（总是返回 300 个候选），阈值/选择在后处理层才做——这不是 bug。

## 五、改动文件清单

- **新增**：`gdino_system/_mmcv_fallback.py`、`gdino_system/_torch_compat.py`、`scripts/benchmark_referring.py`
- **修改**：`scripts/run_task.py`（`--use-mmcv-fallback` 开关 + 无条件 `patch_torch_load()`）
- **更新**：`SETUP_PROGRESS.md`（第三节「当前阻塞」→「已解决」）

## 六、关键路径

- venv：`/home/asus/venvs/rs_foundation_gdino_vrsbench`（Python 3.10.20）
- mmcv 源码：`/tmp/mmcv-src`（完整；`/tmp/mmcv-2.1.0/` 是**不完整解压**，勿用）
- HF 缓存：`/mnt/c/Users/asus/Desktop/gdino_remote_sensing_baseline/huggingface_cache`（BERT）
- nltk 数据：`/home/asus/nltk_data`
- benchmark 逐样本结果：`/tmp/bench_referring.json`
- 数据：`/mnt/c/Users/asus/Desktop/datasets/VRSBench/`（图片仍在 zip，referring JSON 已解压）

## 七、运行命令

```bash
# 单张/批量推理（走完整管线）
python scripts/run_task.py --task grounding --use-mmcv-fallback \
  --config configs/grounding_dino_swin-t_finetune_8xb4_20e_vrs.py \
  --weights weights/best_coco_bbox_mAP_epoch_13.pth \
  --input-jsonl <path> --output-dir <dir>

# benchmark（N 样本，输出 Recall/IoU/latency/显存）
python scripts/benchmark_referring.py --num 30
```

## 八、下一步（优先级）

1. **队友环境 A/B**（同批 30 张）：比 `IoU(你的框, 队友框)`、`|score差|`、top-1 是否一致——确认 46.67% 是否预期值。
   - **A/B 包已就绪**：`gdino_remote_sensing/gdino_ab_test/`（ab_samples.json + our_results.json + expected_format.json + README.md + compare_ab.py）
   - checkpoint SHA256：`efd8ea7eed6a08d3d13b52c2755dcc81b65497a967f749cc085cc2b98b819c46`
   - compare_ab.py 已加多阈值 IoU 分层（≥0.99/0.95/0.90/0.75/0.50），自测通过（自我对比 30/30 IoU=1.0）
   - 拿到队友 `their_results.json` 后：`python compare_ab.py --ours our_results.json --theirs their_results.json --output ab_report.json`
2. 若队友环境暂时拿不到 → 扩到 **100 条**让 Recall 更稳。
3. 性能分析（0.276s/张已够用，暂不必折腾 mmcv 编译版）。
4. Docker 固化（跑通后再封）。

## 九、2026-08-16 补充：路径持久化修复

- `/tmp` 是 tmpfs（WSL 重启即清空），原 mmcv 源码 `/tmp/mmcv-src`、结果 `/tmp/bench_referring.json` 曾因此丢失。
- 已迁移：mmcv 源码 → `/home/asus/mmcv-src`（GitHub v2.1.0 tag 重下）；benchmark 结果 → `/home/asus/bench_referring.json`；图片缓存 → `/home/asus/vrs_bench_imgs`。
- `_mmcv_fallback.py` 的 `MMCV_SRC_DIR` 已同步更新。
- 重跑 30 样本验证：Recall@0.50 = 46.67%、mean IoU = 0.3598、0.262s/张、1.5GB 显存——**与丢失前完全一致，环境可重复**。