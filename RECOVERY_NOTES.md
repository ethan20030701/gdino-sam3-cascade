# RECOVERY_NOTES — 本仓库的复原说明

> 2026-10-31。原始项目目录 `C:\Users\asus\Desktop\gdino_remote_sensing_baseline\` 已在 9 月被删除
> （连同含全部权重的 16.3GB 交付包 `gdino_remote_sensing_baseline.tar.gz`），本仓库由**会话存档重放复原**。

## 复原来源

| 来源 | 内容 | 位置 |
|------|------|------|
| DeepSeek Harness 会话归档（zstd） | 8/20 检测 COCO 评测 + postfix 全程的 write/edit/read | `~/.dsh/sessions/--C-Users-asus-Desktop-gdino_remote_sensing_baseline--/` |
| ZCode sqlite（message/part 表） | 8/16 主会话（Grounding 复现、基准编写）与其子代理、8/16 深夜续作 | `~/.zcode/cli/db/db.sqlite` |
| ZCode 子代理转录（jsonl） | 8/16 凌晨两次项目勘察 | `~/.zcode/cli/agents/sess_abedcc34.../` |
| WSL 家目录实物 | 全部评测产物（bench JSON、掩码图、COCO eval、运行日志）、venv | `~/`（这些是当时运行的真实输出，未经转写） |

## 复原方法

1. 从上述来源抽取全部 `write` / `edit` / `read` 工具事件（read 的结果即当时文件全文快照）；
2. 按时间戳排序重放：write/read 设定内容，edit 做精确串替换；
3. 每文件取「最长快照」为基底（规避 Read 截断页脚与部分读取），再叠加其后的 edit；
4. 结果文件与 `~/` 下的运行日志、报告交叉核对（报告中的文件名、指标、CLI 参数逐一对上）。

**校验**：63 个 `.py` 全部通过 `py_compile` 语法检查；`REPRODUCTION_REPORT.md`、`FROZEN_CONFIG.md`、`WORK_LOG.md` 等文档与家目录产物一致。

## 缺口清单（复原不完整、发布时须知）

| 项 | 状态 |
|----|------|
| 全部权重（GDINO ckpt / sam3.pt / bert 缓存） | ❌ 交付包 tar 已删，见 [data/README.md](data/README.md) |
| 输入清单 jsonl（splits/、test_sets/ 下三个） | ❌ 未被任何会话读过；GT 数值可从 results/ 反向重建 |
| `scripts/dior_eval/evaluate_dior_detection.py` | ⚠️ 仅存前半（约 14.7KB，缺尾部约 110 行），为避免损坏 `eval_detection_coco.py` 的调用，**未收录**（如需可向复原者索取残件） |
| `WORK_LOG.md` 5 处 edit、`envs/*.yml` 2 处 edit | ⚠️ 未命中基串（基线版本早于最早存档），文件为最后一次完整快照状态 |
| mmdetection 其余源码 | 仅收录了被修改过的 `bert.py` 与 requirements（完整 mmdet 请按 requirements 自装） |

## 本仓库新增文件（非复原）

`README.md`、本文件、`data/README.md`、`results/`（由 `~/` 实物归集）。其余文件均为 2026-08 时点原状。

## 复原工具

抽取/重放脚本保留在 ZCode 会话工作区 `recovery/tools/`（`extract_scripts.py`、`reconstruct.py`），可复查复原过程。
