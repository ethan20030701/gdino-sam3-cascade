# SAM3 依赖分析 — 为 ⑤ 精简环境做准备

> 分析日期: 2026-08-16。**只分析，未改动任何环境。**
> 结论先行：队友 sam3.yml 的 173 个 pip 依赖里，SAM3 图像推理路径真正需要的直装包约 **15 个**；
> 71 个是 Jupyter/jsonschema 轨道；transformers/modelscope/supervision/lark 在整个 sam3 仓库 **零 import**。

## 1. 分析方法（三层交叉验证）

1. **官方声明**: `sam3/pyproject.toml` 的 `dependencies`（核心仅 8 项）
2. **静态闭包**: `dep_closure_analysis.py` — 从推理入口递归追踪 `sam3.*` 内部 import，
   区分模块级 / try 守卫 / 函数级懒加载（60 个 sam3 模块入闭包）
3. **实证导入**: `empirical_import_test.py` — 在缺包的 sam3 venv 里实际 import 入口，
   缺什么记什么（验证到 stub 被真代码调用为止，与静态结果吻合）

推理入口（`gdino_system/workers/sam3_worker.py` 实际调用链）:
```
sam3_worker.py
  └─ sam3.model_builder.build_sam3_image_model()
  └─ sam3.model.sam3_image_processor.Sam3Processor
```
（worker 自身只用 stdlib + numpy + torch + PIL）

## 2. 实证的依赖分层

### A. import 时硬依赖（缺了入口直接崩）— 14 个模块 / 15 个发行版

| 模块 | 发行版 | 首次引入位置 | 备注 |
|------|--------|--------------|------|
| torch | torch 2.10+cu128 | image_processor | 已装 ✓ |
| torchvision | torchvision 0.25+cu128 | image_processor | 已装 ✓ |
| numpy | **numpy>=1.26,<2** | image_processor | **当前 venv 是 2.5.2，违反约束 ✗** |
| PIL | pillow | image_processor | |
| einops | einops | sam/rope.py | |
| ftfy | ftfy==6.1.1 | tokenizer_ve.py | pyproject 钉死版本 |
| regex | regex | tokenizer_ve.py | |
| huggingface_hub | huggingface-hub | model_builder.py | |
| iopath | iopath | model_builder.py | |
| psutil | psutil | sam3_video_predictor.py | 经闭包拉入（视频模块被 model_builder 引用） |
| pycocotools | pycocotools | train/masks_ops.py | 掩码 ops 需要 |
| scipy | scipy | train/matcher.py | |
| tqdm | tqdm | sam3_multiplex_tracking.py | |
| triton | triton | perflib/triton/connected_components.py | torch 依赖，已随 torch 装 |

### B. try 守卫（有 fallback，缺了不崩）

| 模块 | 说明 |
|------|------|
| timm | pyproject 核心依赖（>=1.0.17），ViT backbone 构建要用，**应当装** |
| typing_extensions | torch 传递依赖，自动带上 |
| xformers | 性能优化，缺了走普通 attention，**可不装** |
| cc_torch / torch_generic_nms | Meta 内部包，PyPI 没有；代码已有 PyTorch fallback，**装不了也不需要** |

### C. 函数级懒加载（只在特定代码路径触发）

| 模块 | 触发路径 | 图像推理需要？ |
|------|----------|----------------|
| cv2 | 可视化/视频 | worker 用 PIL 画图，**暂不需要**（冒烟测试若报错再装 opencv-python-headless） |
| decord | 视频解码 | 否 |
| torchcodec | 视频解码 | 否 |
| hydra / omegaconf | 训练配置 | 否 |
| skimage | 部分图像工具 | 否 |
| flash_attn_interface | FA3 加速 | 否（Blackwell 上 FA3 编译困难，fallback 走 SDPA） |
| openai / pandas / matplotlib / sklearn | agent / eval / 可视化 | 否（不在闭包内，全仓库 import 但仅 agent/eval 路径） |

## 3. 队友 sam3.yml 173 个 pip 依赖的分类

| 类别 | 数量 | 内容 |
|------|------|------|
| **Jupyter/jsonschema 轨道** | **71** | jupyter*, notebook*, ipy*, nb*, comm, debugpy, pyzmq, tornado, traitlets, jsonschema 系, rfc*-validator 系, bleach/mistune/pandocfilters 等 — 来自 pyproject 的 `notebooks` extra，推理用不到 |
| torch/CUDA 栈 | ~25 | torch, torchvision, triton, nvidia-cu12 系列 — 需要，但 pip 装 torch 时自动带入 |
| **A+B 必需直装** | **~16** | §2.A 的 14 个 + timm + typing-extensions |
| 传递依赖 | ~30 | filelock, fsspec, jinja2, sympy, networkx, requests 系, joblib, pillow 相关 — 装 A 类时自动解析 |
| **零 import 遗留** | **5+** | **transformers, modelscope, modelscope-hub, supervision, lark** — 整个 sam3 仓库（含 qwen_sam3_system、scripts）grep 无任何 import；是队友环境跨项目混装的遗留 |
| 其他遗留 | ~26 | click/typer/rich（modelscope 的 CLI 依赖）、ninja（编译遗留）、cuda-bindings/cuda-pathfinder、addict、yapf、pydeprecate、imageio/tifffile（skimage 伴生）、matplotlib 系（contourpy/cycler/fonttools/kiwisolver）等 |

## 4. 关键发现

1. **transformers 不需要装进 sam3 环境**。Qwen VLM 走的是第三个环境 `satrs-vlm.yml`；
   我们的两段式管线里 GDINO 在 GDINO venv（transformers 4.30.2 已有），SAM3 worker 只做掩码生成。
2. **numpy 版本约束**：pyproject 声明 `numpy>=1.26,<2`。队友 1.26.4 ✓；
   我们当前 sam3 venv 装了 numpy 2.5.2 ✗——真正安装时要钉 1.26.4（GDINO venv 用 numpy 2.2.6 跑通了，但 sam3 官方明确 <2，别赌）。
3. **Meta 内部包有现成 fallback**（cc_torch、torch_generic_nms → PyTorch 原生实现），xformers 也可缺省——与 GDINO 侧 mmcv fallback 是同一个思路。
4. **pyproject 的 `notebooks` extra 是 Jupyter 全家桶的来源**，队友当时大概率 `pip install -e ".[notebooks]"` 或手动补了可视化依赖。
5. torch 2.10+cu128 与我们 RTX 5060 的约束一致，sam3 venv 已装好且 CUDA 可用 ✓。

## 5. ⑤ 的推荐最小安装清单（待 A/B 通过后执行，现在不动）

```bash
uv pip install --python /home/asus/venvs/sam3 \
  "numpy==1.26.4" \
  pillow einops "ftfy==6.1.1" regex huggingface-hub iopath \
  psutil pycocotools scipy tqdm "timm>=1.0.17"
# torch 2.10.0+cu128 / torchvision / triton 已在 venv 中，勿重复安装
# 预计直装 ~16 个 + 传递 ~25 个 ≈ 41 包，对比队友 173 个
```

冒烟测试（加载 sam3.pt 推理一张）后按需补充：`opencv-python-headless`（若 worker 路径触发了 cv2）。

## 6. 分析工具（保留复用）

- `sam3/dep_closure_analysis.py` — AST 闭包分析（模块级/守卫/懒加载三分类）
- `sam3/empirical_import_test.py` — 实证 import 测试（缺包迭代 stub）
- ⑤ 执行后可重跑 `empirical_import_test.py` 验证：期望 stub 数为 0（全部真包可导入）
