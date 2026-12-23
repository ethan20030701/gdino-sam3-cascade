# envs/ — 环境定义与锁文件

本目录是 GDINO + SAM3 复现的环境交付物（2026-08-20 重建，替代此前丢失的清理版 yml）。

| 文件 | 用途 | 说明 |
|------|------|------|
| `sam3.yml` | SAM3 掩码生成环境 | **173 → 16** pip 依赖（pyproject 核心 8 + 实证补充 6 + torch 栈 2），numpy 锁 1.26.4（官方 <2 约束），torch cu128；conda 段仅 python+pip。清理依据 `SAM3_DEP_ANALYSIS.md` |
| `rs_foundation_gdino_vrsbench.yml` | GDINO 环境（队友服务器基线） | **97 → 95**：仅删 xgboost（零引用）与重复 opencv-python（保留 headless）。torch 2.5.1+cu121 为队友口径，**RTX 5060 (sm_120) 不兼容**，见文件头注 |
| `sam3.lock` | sam3.yml 的解析锁（uv pip compile，含 index 指令） | **已在全新 venv 实测通过**（安装 → import sam3 → worker 冒烟，见 WORK_LOG §2.17） |
| `rs_foundation_gdino_vrsbench.lock` | gdino yml 的解析锁 | cu121 + PyPI 解析；**mmcv==2.1.0 已排除**（无预编译轮子、仅 sdist 源码编译；本机复现走 mmcv 纯源码 + fallback，见 ENV_FREEZE.md / FALLBACK_VERIFICATION.md） |

> **锁文件说明**: ① lock 为**版本钉版**（无 sha256 哈希）——多 index（pytorch 官方
> 与 PyPI 各自构建的 triton 3.6.0 轮子内容不同）下 `--generate-hashes` 收集的哈希集合
> 与实际下载轮子对不上，实测安装报 hash mismatch；可复现性由"精确版本 pin + 固定 index
> 集 + uv.toml"保证。② 仓库根 `uv.toml` 配置 `index-strategy = "unsafe-best-match"`
> （torch 的 +cuNN 本地版本只存在于 pytorch index，默认 first-index-match 会在 PyPI
> 先命中普通 torch 导致解析失败）；**安装时需在仓库根目录执行**（uv 从 CWD 读 uv.toml）。

## 重建方法

### SAM3（RTX 5060 实测路线，推荐 uv）

```bash
uv venv --python 3.12 /path/to/venvs/sam3
uv pip install --python /path/to/venvs/sam3 -r envs/sam3.lock
uv pip install --python /path/to/venvs/sam3 -e <BASELINE>/sam3   # worker 直接 import sam3
# 验证：worker 冒烟（见 WORK_LOG §2.8/§2.17）
```

### GDINO（本机复现路线 = torch 2.10+cu128 + mmcv fallback）

本机实际跑通全部 benchmark 的 venv 状态（79 包，含 torch 2.10.0+cu128，mmcv 不在 venv 内）
以 `ENV_FREEZE.md` §4 为权威记录；mmcv 源码 + fallback 见 `FALLBACK_VERIFICATION.md`。

### GDINO（队友服务器 conda 路线，cu121）

```bash
conda env create -f envs/rs_foundation_gdino_vrsbench.yml
# mmcv==2.1.0 需源码编译（cmake+ninja，setuptools 69.5.1 提供 pkg_resources）
pip install -e <BASELINE>/mmdetection_gdino_vrsbench
```

## 遗留

- `satrs-vlm.yml`（Qwen 环境）不在本机范围，未重建（见 WORK_LOG）。
- Dockerfile：有部署需求时再做（uv lock 已覆盖可复现性）。
