# GDINO A/B 对比测试包

> **另有 Stage-2（SAM3 掩码的跨环境 A/B）**：见 `README_stage2.md`，一次回件可覆盖两段。

## 目的

验证 RTX 5060（PyTorch fallback）与队友原环境（CUDA MSDA）的 GDINO referring 推理结果一致性。

## 文件清单

| 文件 | 说明 |
|------|------|
| `ab_samples.json` | 30 条固定样本（image_id + question + obj_cls），双方共用 |
| `our_results.json` | 我们这边跑完的结果（供队友先看，也用于 compare_ab.py 的 `--ours`） |
| `compare_ab.py` | A/B 对比脚本，计算逐样本 box IoU / \|Δscore\| / top-1 一致率 |
| `expected_format.json` | 队友输出格式示例 |

## Checkpoint 信息

```
文件：best_coco_bbox_mAP_epoch_13.pth
SHA256：efd8ea7eed6a08d3d13b52c2755dcc81b65497a967f749cc085cc2b98b819c46
```

请确认你使用的 checkpoint hash 与上方一致。

## 队友需要做的

### 1. 确认环境

- 使用你的 GDINO 原环境（有完整 mmcv CUDA 编译版的那个）
- 确认 checkpoint hash 一致

### 2. 跑 30 条样本

读取 `ab_samples.json`，对每条样本执行**完整 referring pipeline**：

```
GDINO inference
  → compute_adjusted_scores (面积先验 + 空间线索 + 关系重排)
  → pick_final_box (argmax of adjusted_scores)
  → selected_box + selected_score
```

### 3. 输出 JSON

保存为 `their_results.json`，格式如下（见 `expected_format.json`）：

```json
{
  "checkpoint_sha256": "efd8ea7ee...",
  "environment": "描述你的环境（CUDA 版本、GPU 型号等）",
  "samples": [
    {
      "image_id": "P0003_0002.png",
      "question": "The large yellow vehicle...",
      "obj_cls": "vehicle",
      "selected_box": [x1, y1, x2, y2],
      "selected_score": 0.543,
      "status": "success"
    },
    ...
  ]
}
```

**字段要求**：
- `selected_box`：像素坐标 `[x1, y1, x2, y2]`（xyxy 格式）
- `selected_score`：`pick_final_box` 后的 adjusted_score（不是 raw score）
- `status`：`"success"` 或 `"no_prediction"`
- `image_id` + `question`：与 `ab_samples.json` 一一对应，**顺序和内容不能变**

### 4. 发回结果

把 `their_results.json` 发回来即可。

## 注意事项

- **不要**用 raw decoder output（`boxes[0]`）作为最终结果。必须走 `compute_adjusted_scores` + `pick_final_box`。
- **不要**改变样本顺序或跳过样本。
- 如果某条样本你那边没有检测结果（no_prediction），`selected_box` 填 `null`，`selected_score` 填 `0`，`status` 填 `"no_prediction"`。
- 图片来自 VRSBench `Images_val.zip`，按 `image_id` 文件名查找。

## 对比方法（我们这边执行）

拿到 `their_results.json` 后：

```bash
python compare_ab.py \
  --ours our_results.json \
  --theirs their_results.json \
  --output ab_report.json
```

输出包含：
- 逐样本 box IoU、\|Δscore\|
- 多阈值 IoU 分层（≥0.99 / ≥0.95 / ≥0.90 / ≥0.75 / ≥0.50）
- top-1 一致率
- 诊断结论
