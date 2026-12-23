# GDINO 环境搭建进度存档

> 最后更新：2026-08-16。**已跑通单张 + 30 样本 benchmark**——mmcv 源码直用 + MSDA 纯 torch 回退方案验证成功，见第三节；完整总结见 `FALLBACK_VERIFICATION.md`。新对话里说「读 SETUP_PROGRESS.md」即可接上。
>
> **2026-08-16 路径修复**：mmcv 源码从 `/tmp/mmcv-src`（tmpfs，重启丢失）迁到 `/home/asus/mmcv-src`（持久），`_mmcv_fallback.py` 已更新。benchmark 结果默认存 `/home/asus/bench_referring.json`。
> **2026-08-16 A/B 包就绪**：`gdino_remote_sensing/gdino_ab_test/` 含 30 条固定样本清单、我方结果、格式示例、README、compare_ab.py（已自测通过，30/30 IoU=1.0）。checkpoint SHA256 = `efd8ea7e...b819c46`。**就差队友的 `their_results.json`**。

## 一、背景与目标

- **任务**：在 WSL2 里用 **uv**（非 conda）搭建「遥感多任务基线」环境，本地复现 **Grounding / Detection / Segmentation** 三个 GDINO 任务（Qwen 7B 的 5 个任务因显存 8GB 跑不了，跳过）。
- **硬件**：NVIDIA **RTX 5060（8GB，Blackwell 架构，sm_120）**。只认 **CUDA 12.8（cu128）**。
- **队友给的包**已解压到 `/mnt/c/Users/asus/Desktop/gdino_remote_sensing_baseline`（约 20GB）。

## 二、已完成（按顺序）

1. **文件传输恢复**：三片分片（part00/01/02）合并解压成功。
   - part01 正确 MD5 = `5bd98678e8c7af7289cfcd0ad54321a4`（8 GiB）；part00/part02 也校验一致。
   - 根因：QQ 传 8GB 大文件在固定位置插入了 ~1.36 GiB 坏块，重传后解决。
2. **env yml 替换**：队友发来新版的 `envs/rs_foundation_gdino_vrsbench.yml` 和 `envs/sam3.yml`，已覆盖。改动是删除了遗留 pip 包 `groundingdino==0.1.0`、`mmdet==3.3.0`、`sam3==0.1.0`（这些应走源码 `-e` 安装）。
3. **建 venv**（用 uv，放在 Linux 原生目录避免 NTFS 慢）：
   - `/home/asus/venvs/rs_foundation_gdino_vrsbench`（Python 3.10.20）
   - `/home/asus/venvs/sam3`（Python 3.12.13）
4. **GDINO 环境装 torch（已成功，GPU 冒烟测试通过）**：
   - `torch==2.10.0+cu128` + `torchvision==0.25.0+cu128`
   - 验证：`torch.cuda.is_available()=True`，GPU 矩阵运算成功（sm_120 跑通）。
   - 关键命令（cu128 源 + 必须加 `--index-strategy unsafe-best-match`）：
     ```bash
     uv pip install --python /home/asus/venvs/rs_foundation_gdino_vrsbench \
       --index-url https://download.pytorch.org/whl/cu128 \
       --extra-index-url https://pypi.org/simple \
       --index-strategy unsafe-best-match \
       torch==2.10.0+cu128 torchvision==0.25.0+cu128
     ```
5. **依赖清单抽取**：`/tmp/uv_setup/` 下有
   - `rs_foundation_gdino_vrsbench.req`（97 包，torch 已升 cu128）
   - `sam3.req`（173 包）
   - `*.clean.req`（去掉了 torch/torchvision/triton/nvidia-*/mmcv 的版本，待 mmcv 处理后再装）

## 三、✅ 已解决（2026-08-15 验证通过）：mmcv 源码直用 + MSDA 纯 torch 回退

**原「无解」结论已推翻。** RTX 5060 上 GDINO 已跑通单张推理（不需要 nvcc、不需要编译 mmcv）。

**方案四步**：
1. **mmcv 2.1.0 纯 Python 源码直用**：完整源码在 `/home/asus/mmcv-src`（GitHub v2.1.0 tag），`import mmcv` 命中源码（不跑 setup.py、不编译 `_ext`）。
2. **MSDA 纯 torch 回退**：`gdino_system/_mmcv_fallback.py` patch `mmcv.utils.ext_loader.load_ext`（返回响亮报错的 stub，不塞 sys.modules）+ 把 `multi_scale_deform_attn.IS_CUDA_AVAILABLE` 翻 False → `MultiScaleDeformableAttention` 走 mmcv 自带 `multi_scale_deformable_attn_pytorch`（`F.grid_sample`，数值等价）。
3. **torch.load 兼容**：`gdino_system/_torch_compat.py` 把 `torch.load` 默认 `weights_only=False`（torch 2.6+ 改默认 True，队友 checkpoint 里的 mmengine `HistoryBuffer` 会 UnpicklingError）。
4. **nltk 数据**：`nltk.download()` 本机被 SSRF 保护误拦（返回 False），改用 curl 下载 `punkt_tab` + `averaged_perceptron_tagger_eng` 到 `/home/asus/nltk_data`。

**关键事实纠正**：
- mmcv 2.1.0 的 `MultiScaleDeformableAttention` 自带纯 PyTorch 回退；GDINO **纯推理**路径唯一真正调用的 CUDA 算子就是它（NMS 是队友 `postprocess.py` 自己纯 Python 写的，不走 mmcv）。
- PyPI `mmcv==2.1.0` **只有 sdist 无 wheel**（编译会触发 setup.py `get_version()` 的 `KeyError`），所以不 `pip install mmcv`，走源码直用。
- 队友也锁 `mmengine==0.10.7` + `opencv 5.0.0.93`（两个 opencv 都有）+ `transformers==4.30.2`，与本方案一致。

**实测**：模型加载 9.5s / 显存 0.69GB；单张推理 5.2s，正常输出 bbox + score。

**入口开关**：`python scripts/run_task.py --use-mmcv-fallback ...`（`_mmcv_fallback.py` 自动把 `/tmp/mmcv-src` 插到 sys.path）。

## 四、已查明的关键技术事实（供 workaround 参考）

mmcv 2.1.0 源码（`mmcv/ops/multi_scale_deform_attn.py`）：
- **存在纯 PyTorch 回退** `multi_scale_deformable_attn_pytorch`（约第 109 行）。
- forward 里（约第 370 行）：
  ```python
  if ((IS_CUDA_AVAILABLE and value.is_cuda) or ...):
      output = MultiScaleDeformableAttnFunction.apply(...)   # 编译 CUDA 算子
  else:
      output = multi_scale_deformable_attn_pytorch(...)       # 纯 torch 回退
  ```
- `IS_CUDA_AVAILABLE = mmengine.device.is_cuda_available()` = `torch.cuda.is_available()`（用户机器为 True）。
- `ext_loader.load_ext('_ext', [...])` 在 `mmcv._ext` 缺失时会 `importlib.import_module` 失败 → `from mmcv.ops import ...` 直接 ImportError。
- 源码包在 `/home/asus/mmcv-src`（从 GitHub v2.1.0 tag 下载，持久化）。

## 五、待办（更新 2026-08-16）

| 优先级 | 事项 | 说明 |
|---|---|---|
| 1 | **等队友跑 A/B** | 包已发给队友：`gdino_ab_test/`（30 条样本 + checkpoint SHA256 + 输出格式）。拿回 `their_results.json` 后跑 `compare_ab.py`，看 IoU 分层（≥0.99/0.95/0.90/0.75）与 top-1 一致率 |
| 2 | 100 条 baseline | 若队友环境暂时拿不到，扩到 100 条让 Recall 更稳 |
| 3 | 性能分析 | 0.276s/张已够用，暂不必折腾 mmcv 编译版 |
| 4 | Docker 固化 | 环境跑通后再封 |
| 5 | SAM3 环境 | torch 2.10+cu128 + 155 包（sam3.clean.req），还未装 |
| 6 | 解压数据 | VRSBench 图片 Images_train.zip / Images_val.zip |

## 六、关键路径

```
项目根：/mnt/c/Users/asus/Desktop/gdino_remote_sensing_baseline
  ├── gdino_remote_sensing/           # GDINO 项目代码（configs/weights/scripts）
  ├── sam3/                            # SAM3 源码 + checkpoints/sam3.pt
  ├── mmdetection_gdino_vrsbench/      # mmdet 源码（version 3.3.0）
  ├── qwen_model/                      # Qwen2.5-VL-7B（8GB 显存跑不了）
  ├── huggingface_cache/               # bert-base-uncased
  └── envs/                            # 3 个 yml（已更新前两个）
数据：/mnt/c/Users/asus/Desktop/datasets/VRSBench（JSON 齐全，图片仍是 zip）
venv：/home/asus/venvs/rs_foundation_gdino_vrsbench 和 /home/asus/venvs/sam3
mmcv 源码：/home/asus/mmcv-src（持久化，不再放 /tmp）
benchmark 结果：/home/asus/bench_referring.json（持久化）
A/B 对比脚本：gdino_remote_sensing/scripts/compare_ab.py
HF 缓存：/mnt/c/Users/asus/.cache/huggingface
依赖清单：/tmp/uv_setup/
```

## 七、其他备忘

- uv 版本 0.12.1。conda 未装（本次用 uv 替代）。
- 桌面 `gdino_remote_sensing_baseline.tar.gz`（17.5GB 合并包）和三片分片目前**保留未删**（用户要求先留，省得出错）。
- 队友给的两个新文件 `rs_foundation_gdino_vrsbench.yml`、`sam3.yml` 在分片目录 `/mnt/c/Users/asus/Desktop/gdino_remote_sensing_baseline.tar.gz等3项文件/`。
- GDINO 三个任务显存需求：GDINO ~1.5GB、SAM3 ~1.5GB，8GB 够用。