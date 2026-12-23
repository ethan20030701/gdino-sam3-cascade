# 数据与权重获取说明

本仓库**不含**数据集与模型权重。以下为复现所需的全部外部资源。

## 1. VRSBench 数据集

- 论文：*VRSBench: A Versatile Vision-Language Benchmark Dataset for Remote Sensing Image Understanding*（NeurIPS 2024 D&B，[arXiv:2406.12384](https://arxiv.org/abs/2406.12384)）
- 官方 GitHub：<https://github.com/lx709/VRSBench>（许可 **CC BY-SA 4.0**）
- HuggingFace 镜像：<https://huggingface.co/datasets/xiang709/VRSBench>（标记 cc-by-4.0；两处许可口径略有出入，商用前请与作者确认）

本复现用到的部分：

| 内容 | 用途 | 本机曾存放 |
|------|------|-----------|
| 图像（约 4,659 张，504×504） | grounding/级联/检测全部评测 | `~/vrs_bench_imgs/`（2.0GB，不入库） |
| referring 表达 + GT（x/y/w/h 百分比） | grounding 全量 8,099 条（`val_expand`） | 交付包内 `splits/referring_val_expand_grounding.jsonl` |
| cls_100 单类提示清单（25 类 × 4 图，含 partial GT `source_bbox_xyxy`） | detection COCO 评测 | 交付包内 `test_sets/detection/detection_referring_cls_100.jsonl` |
| 分割验证 100 样本清单（23 类，val_expand 等距采样） | seg 辅助评测 | 交付包内 `splits/local_reproduction/segmentation_validation_100.jsonl` |

> ⚠️ 三份输入清单 jsonl 原在交付包内，本机交付包已删，未随仓库复原；GT 逐样本数值已内嵌于 `results/` 各 bench JSON（`gt_pct` / `gt_coco.json`），可反向重建。

## 2. 模型权重

| 权重 | 规格 | SHA256 / 锚点 | 获取方式 |
|------|------|---------------|----------|
| GDINO Swin-T 微调（VRSBench 20 epoch） | `best_coco_bbox_mAP_epoch_13.pth` | `efd8ea7eed6a08d3d13b52c2755dcc81b65497a967f749cc085cc2b98b819c46` | **向原作者（队友）获取**（原始交付包 16.3GB 已从本机删除） |
| SAM3 | `sam3.pt`（861.2M 参数，3.45GB） | — | 官方 SAM3 发布渠道 / 向原作者获取 |
| bert-base-uncased 文本编码器缓存 | HuggingFace snapshot `86b5e093`（421MB） | blobs 聚合哈希 `fd5e3d3007a04ba2...84aa` | <https://huggingface.co/google-bert/bert-base-uncased> |

放入路径（`configs/paths.local.yaml` 指向）：

```
gdino_remote_sensing/weights/best_coco_bbox_mAP_epoch_13.pth
sam3/checkpoints/sam3.pt
huggingface_cache/hub/models--google-bert--bert-base-uncased/snapshots/86b5e093.../
```

## 3. 期望目录布局

```
<repo>/
├── gdino_remote_sensing/
│   ├── weights/                  # GDINO ckpt（不入库）
│   ├── configs/paths.local.yaml  # 本机路径（不入库，模板见 paths.example.yaml）
│   ├── splits/                   # 输入清单 jsonl（见上表）
│   └── test_sets/
├── sam3/checkpoints/             # sam3.pt（不入库）
└── huggingface_cache/            # bert 缓存（不入库）
```

## 4. 引用

如使用本仓库结果，请引用 VRSBench 并注明「GDINO 微调权重与基线由原作者提供，指标为第三方复现」。
