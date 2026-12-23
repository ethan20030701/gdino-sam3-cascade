# ENV_FREEZE — RTX 5060 GDINO 环境冻结记录

> 冻结日期: 2026-08-16 ｜ 更新: 2026-08-20（A/B 已取消收尾；bert 缓存事故恢复；见 §6/§9）
> 目的: 在重构/精简环境（⑤）之前，先固化"当前已跑通 benchmark 的环境"的完整证据。
> 原则: 本文档只记录、不修改。A/B 已于 2026-08-16 取消（指标级复现达成，见 WORK_LOG §2.13），
> GDINO venv 继续原样保留作为冻结证据，直到有明确理由才重建。

## 1. 硬件 / 系统

| 项目 | 值 |
|------|-----|
| GPU | NVIDIA GeForce RTX 5060 (Blackwell) |
| 显存 | 7.96 GB |
| CUDA capability | sm_120 (12, 0) |
| 约束 | 仅支持 CUDA 12.8 → 必须 torch 2.10+cu128（torch 2.5.1+cu121 无法在此卡上跑） |
| 系统 | WSL2 (Ubuntu), 用户 asus |

## 2. venv 位置与解释器

```
/home/asus/venvs/rs_foundation_gdino_vrsbench/bin/python
Python 3.10.20
```

注意：venv 名叫 `rs_foundation_gdino_vrsbench`（与队友 yml 同名），不是 `gdino`。

## 3. 核心版本

| 包 | 版本 | 备注 |
|----|------|------|
| torch | 2.10.0+cu128 | RTX 5060 要求；队友是 2.5.1+cu121 |
| torchvision | 0.25.0+cu128 | |
| transformers | 4.30.2 | 与队友一致；GDINO 硬依赖此版本行为 |
| tokenizers | 0.13.3 | 与 transformers 4.30.2 配套 |
| mmdet | 3.3.0 | editable 安装，源码位于 `mmdetection_gdino_vrsbench/` |
| mmengine | 0.10.7 | |
| numpy | 2.2.6 | 注意：队友 yml 写 1.26.4，我们用 2.2.6 跑通了 |
| mmcv | 2.1.0 | **不在 venv 内**，见 §5 |

CUDA 验证: `torch.cuda.is_available() == True`, `torch.version.cuda == '12.8'`。

## 4. 完整包清单 (uv pip list)

共 79 个包（2026-08-16 复核：与 venv 实际逐包一致，仅此清单为权威）。完整清单（按字母序）：

```
addict==2.4.0
certifi==2026.7.22
charset-normalizer==3.5.1
click==8.4.2
contourpy==1.3.2
cuda-bindings==12.9.4
cuda-pathfinder==1.6.0
cycler==0.12.1
defusedxml==0.7.1
einops==0.8.2
fairscale==0.4.13
filelock==3.32.3
fonttools==4.63.0
fsspec==2026.7.0
hf-xet==1.6.0
huggingface-hub==0.36.2
idna==3.18
jinja2==3.1.6
joblib==1.5.3
kiwisolver==1.5.0
markdown-it-py==4.2.0
markupsafe==3.0.3
matplotlib==3.10.9
mdurl==0.1.2
mmdet==3.3.0  (editable: /mnt/c/Users/asus/Desktop/gdino_remote_sensing_baseline/mmdetection_gdino_vrsbench)
mmengine==0.10.7
mpmath==1.3.0
networkx==3.4.2
nltk==3.10.0
numpy==2.2.6
nvidia-cublas-cu12==12.8.4.1
nvidia-cuda-cupti-cu12==12.8.90
nvidia-cuda-nvrtc-cu12==12.8.93
nvidia-cuda-runtime-cu12==12.8.90
nvidia-cudnn-cu12==9.10.2.21
nvidia-cufft-cu12==11.3.3.83
nvidia-cufile-cu12==1.13.1.3
nvidia-curand-cu12==10.3.9.90
nvidia-cusolver-cu12==11.7.3.90
nvidia-cusparse-cu12==12.5.8.93
nvidia-cusparselt-cu12==0.7.1
nvidia-nccl-cu12==2.27.5
nvidia-nvjitlink-cu12==12.8.93
nvidia-nvshmem-cu12==3.4.5
nvidia-nvtx-cu12==12.8.90
opencv-python==5.0.0.93
opencv-python-headless==5.0.0.93
packaging==26.3
pillow==12.3.0
platformdirs==4.11.3
pycocotools==2.0.11
pydeprecate==0.9.0
pygments==2.20.0
pyparsing==3.3.2
python-dateutil==2.9.0.post0
pyyaml==6.0.3
regex==2026.7.19
requests==2.34.2
rich==15.0.0
safetensors==0.8.0
scipy==1.15.3
setuptools==84.0.0
shapely==2.1.2
six==1.17.0
supervision==0.29.1
sympy==1.14.0
termcolor==3.3.0
terminaltables==3.1.10
tokenizers==0.13.3
tomli==2.4.1
torch==2.10.0+cu128
torchvision==0.25.0+cu128
tqdm==4.70.0
transformers==4.30.2
triton==3.6.0
typing-extensions==4.16.0
urllib3==2.7.0
wheel==0.48.0
yapf==0.43.0
```

（venv 由 uv 创建，无内置 pip；用 `uv pip list --python /home/asus/venvs/rs_foundation_gdino_vrsbench` 复核。）

## 5. mmcv 源码（fallback 模式）

mmcv **不通过 pip 安装**，而是源码方式加载 + `_mmcv_fallback.py` 垫片：
- 源码位置: `/home/asus/mmcv-src/`（持久路径，勿放 /tmp）
- 来源: GitHub `open-mmlab/mmcv` 的 **v2.1.0 tag**（tarball 解压，非 git clone，无 .git）
- 版本: `mmcv.__version__ == '2.1.0'`
- **Python 源码树哈希**（`find mmcv -name '*.py' | sort | xargs sha256sum | sha256sum`）:
  ```
  c122f37ca534e833b01ed69fdaacc879fca9bd7e31aedf5c35a7d2cdb675b5fd
  ```
- fallback 机制: `_mmcv_fallback.py` 把 `load_ext()` 替换为报错桩、置 `IS_CUDA_AVAILABLE=False`，MSDA 等 CUDA 算子走 PyTorch 原生 `F.grid_sample` 回退。详见 `FALLBACK_VERIFICATION.md`。

## 6. 模型权重哈希

### GDINO checkpoint

```
文件: gdino_remote_sensing/weights/best_coco_bbox_mAP_epoch_13.pth
SHA256: efd8ea7eed6a08d3d13b52c2755dcc81b65497a967f749cc085cc2b98b819c46
```
（2026-08-16 重新计算，与 A/B 包中声明的哈希一致。）

### bert-base-uncased (GDINO 文本编码器)

```
缓存目录: huggingface_cache/models--bert-base-uncased/
snapshot revision: 86b5e0934494bd15c9632b12f734a8a67f723594
文件: config.json, model.safetensors, tokenizer.json, tokenizer_config.json, vocab.txt
blobs 聚合 SHA256: fd5e3d3007a04ba272d9ff62776a6fc6e52b5f71be771c85b8663a65336c84aa
model.safetensors blob: 68d45e234eb4a928074dfd868cead0219ab85354cc53d20e772753c6bb9169d3 (440MB)
```
加载方式: benchmark 脚本设置 `HF_HUB_CACHE` 指向项目内 `huggingface_cache/`，并 `HF_HUB_OFFLINE=1`。
⚠️ 2026-08-20 该缓存曾丢失（只剩 570B config.json，网络不通无法重下），
已从原始交付包 `C:\Users\asus\Desktop\gdino_remote_sensing_baseline.tar.gz` 提取恢复并核验
（WORK_LOG §2.15）。**勿再改动此目录**，建议单独备份。

## 7. 与队友环境的已知差异（A/B 验证时注意）

| 维度 | 队友 | 我们 (RTX 5060) | 风险 |
|------|------|-----------------|------|
| torch | 2.5.1+cu121 | 2.10.0+cu128 | 数值差异可能导致框坐标微小偏移 |
| mmcv | 编译版 (cmake+ninja) | 纯 Python 源码 + fallback | MSDA 走 F.grid_sample 回退 |
| numpy | 1.26.4 | 2.2.6 | 极低 |
| transformers | 4.30.2 | 4.30.2 | 一致 |
| Python | 3.10.20 | 3.10.20 | 一致 |
| GPU | (服务器卡) | RTX 5060 sm_120 | 非确定性 kernel 选择 |

A/B 判定标准见 `gdino_ab_test/` 包内 README（IoU≥0.99 视为一致，多档阈值 0.99/0.95/0.90/0.75/0.50）。

## 8. 基准结果锚点

- 30 样本 referring benchmark 结果: `/home/asus/bench_referring.json`（WSL 持久路径）
- 图像缓存: `/home/asus/vrs_bench_imgs/`
- compare 工具: 归档于 `archive_ab_test/`（A/B 已取消，2026-08-16；`scripts/compare_ab.py` 已移出）

## 9. 冻结后的下一步（2026-08-20 更新）

1. ~~② 等队友返回 their_results.json~~ —— A/B 已取消（指标级复现达成，WORK_LOG §2.13）
2. ~~③ compare_ab.py 对比 fallback 一致性~~ —— 同上，工具归档 `archive_ab_test/`
3. ⑤ 精简 yml: 已重建于 `envs/`（sam3.yml 16 依赖 / rs_foundation yml 95 依赖，2026-08-20，
   经 uv 解析 dry-run 与 venv 交叉核验，WORK_LOG §2.16）；**uv lockfile + Dockerfile 待做**
4. 本机 venv 原样保留即冻结证据；任何环境重建必须能复现本文件（§4/§5/§6）的哈希锚点
