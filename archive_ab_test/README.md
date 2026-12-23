# A/B 跨环境验证包 —— 归档（已取消）

> 归档日期: 2026-08-16
> 状态: **任务取消**。包完整保留在此，如需重启随时可用。

## 这是什么

为验证"RTX 5060 fallback 环境"与"队友原环境"输出一致性而准备的两段式 A/B 工具包：

| 内容 | 说明 |
|------|------|
| `gdino_ab_test/` | Stage-1（GDINO 框）+ Stage-2（SAM3 掩码）完整包：固定样本表、我方结果、队友侧运行器（run_stage2.py）、格式规约、双段对比工具（compare_ab.py / compare_stage2.py）、说明文档 |
| `compare_ab.py` | Stage-1 对比工具（多档 IoU 阈值 + ASCII 直方图），从 scripts/ 移入 |
| `gen_stage2_ab.py` | Stage-2 样本生成脚本（从级联结果提取），从 scripts/ 移入 |

自测记录: 双段均 30/30 PASS（IoU=1.000）。

## 为什么取消

原设计中 A/B 是全量跑批**之前**的门槛（先证明环境等价，再信大批量数字）。
2026-08-16 我们在队友的**确切评测集**（val_expand 8,099 条，同阈值同权重）上完成了全量复现，
三项指标全面吻合（Acc@0.5 58.98% vs 57.37%，Acc@0.7 47.89% vs 46.75%，Mean IoU 0.5129 vs 0.499），
**指标级复现直接达成，A/B 的门槛功能作废**。逐样本级验证降级为可选项，决定不再等待队友回件。

复现结论与证据见项目根目录 `REPRODUCTION_REPORT.md`。

## 如果将来想重启

把 `gdino_ab_test/` 发给队友即可（README.md / README_stage2.md 有三步说明）；
我方结果文件（our_results.json / our_stage2_results.json）仍有效，
掩码在 WSL `/home/asus/cascade_masks/`。
