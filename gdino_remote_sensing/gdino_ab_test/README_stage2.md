# SAM3 Stage-2 A/B — 队友操作说明

Stage-1（GDINO 框的 A/B）见 README.md。本文件是 **Stage-2：SAM3 掩码的跨环境 A/B**。

## 是什么

我们把 30 个固定的几何提示框（我们 GDINO 选出的框，`box_cxcywh_norm`）发给 SAM3。
你用**你自己的 sam3 环境**跑同样的 30 个输入，返回 SAM3 的输出（score / 面积 / bbox / 掩码 PNG）。
两边输入逐位一致，所以输出差异 = 纯环境差异。

## 你需要做的（三步）

```bash
# 1. 确认图像目录（VRSBench 里能找到 P0003_0002.png 这些文件的目录）

# 2. 跑（把两个路径换成你的实际路径；--python 必须是你的 sam3 环境）
python run_stage2.py \
    --img-dir /path/to/VRSBench/Images_val \
    --python /home/tanlala/anaconda3/envs/sam3/bin/python

# 首条请求会加载模型约 30-60s，之后每条约 2s，总共几分钟。

# 3. 回传两个东西
#    their_stage2_results.json
#    stage2_masks/            （整个文件夹，30 个 mask + 30 个 vis）
```

## 输出格式

自动生成，格式见 `sam3_expected_format.json`（无需手写）。

## 判定口径（我们这边跑 compare_stage2.py）

- 掩码分数差 |Δ| ≤ 0.02
- SAM3 输出框 IoU ≥ 0.99
- 掩码 IoU ≥ 0.99（需要回传 stage2_masks/ 才算这项）

## 文件清单

| 文件 | 给谁用 |
|------|--------|
| sam3_stage2_samples.json | 你（run_stage2.py 自动读取） |
| run_stage2.py | 你（跑这个） |
| sam3_expected_format.json | 参考 |
| our_stage2_results.json | 我方结果（已含，供比对） |
| compare_stage2.py | 任意一方（拿到两边结果后跑） |
