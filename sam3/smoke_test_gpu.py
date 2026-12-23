"""SAM3 GPU smoke test — load sam3.pt, run geometric-prompt inference on one image.

Mirrors the exact call chain of gdino_system/workers/sam3_worker.py:
  build_sam3_image_model(bpe_path, checkpoint_path, load_from_HF=False, device='cuda')
  Sam3Processor(model, confidence_threshold=0.0)
  set_image() -> add_geometric_prompt(box=cxcywh_norm)
"""
import json
import sys
import time
from pathlib import Path

REPO = Path("/mnt/c/Users/asus/Desktop/gdino_remote_sensing_baseline/sam3")
sys.path.insert(0, str(REPO))

import numpy as np
import torch
from PIL import Image

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

CKPT = REPO / "checkpoints" / "sam3.pt"
BPE = REPO / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz"
IMG = Path("/home/asus/vrs_bench_imgs/P0003_0002.png")
BENCH = Path("/home/asus/bench_referring.json")
OUT_DIR = Path("/home/asus/sam3_smoke")
OUT_DIR.mkdir(exist_ok=True)

print(f"torch {torch.__version__} | cuda {torch.version.cuda} | {torch.cuda.get_device_name(0)}")

# --- box prompt from GDINO benchmark result (sample 0) ---
bench = json.loads(BENCH.read_text())
s0 = bench["samples"][0]
x1, y1, x2, y2 = s0["selected_box"]
image = Image.open(IMG).convert("RGB")
w, h = image.size
cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
bw, bh = (x2 - x1) / w, (y2 - y1) / h
box_cxcywh = [cx, cy, bw, bh]
print(f"image {w}x{h}, gdino_box_xyxy={[round(v,1) for v in s0['selected_box']]}, prompt cxcywh={[round(v,4) for v in box_cxcywh]}")

# --- load model ---
t0 = time.perf_counter()
model = build_sam3_image_model(
    bpe_path=str(BPE),
    checkpoint_path=str(CKPT),
    load_from_HF=False,
    device="cuda",
    eval_mode=True,
)
t_load = time.perf_counter() - t0
vram_gb = torch.cuda.memory_allocated() / 1024**3
print(f"model loaded in {t_load:.1f}s, VRAM allocated {vram_gb:.2f} GB")

processor = Sam3Processor(model, confidence_threshold=0.0)

# --- inference (same autocast pattern as worker) ---
t0 = time.perf_counter()
with torch.inference_mode():
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        state = processor.set_image(image)
        t_enc = time.perf_counter() - t0
        t1 = time.perf_counter()
        state = processor.add_geometric_prompt(box=list(box_cxcywh), label=True, state=state)
        t_seg = time.perf_counter() - t1

masks = state.get("masks")
boxes = state.get("boxes")
scores = state.get("scores")
print(f"encode {t_enc:.2f}s | segment {t_seg:.2f}s | VRAM peak {torch.cuda.max_memory_allocated()/1024**3:.2f} GB")
n = 0 if masks is None else len(masks)
print(f"masks: {None if masks is None else (type(masks).__name__, tuple(masks.shape))}")
if scores is not None:
    s = scores.detach().float().cpu()
    bi = int(s.argmax())
    print(f"scores: n={len(s)} max={s[bi]:.4f}@{bi} top5={sorted(s.tolist(), reverse=True)[:5]}")
if boxes is not None:
    bx = boxes.detach().float().cpu()
    print(f"argmax box xyxy: {[round(v,2) for v in bx[bi].tolist()]}")

if masks is not None and len(masks) > 0:
    # (N,1,H,W) cuda bf16 -> (N,H,W) numpy
    m_all = masks.detach().float().cpu().numpy()
    if m_all.ndim == 4 and m_all.shape[1] == 1:
        m_all = m_all[:, 0, :, :]
    s_all = scores.detach().float().cpu().numpy().reshape(-1)
    # worker-style prompt-consistency selection (simplified: argmax score,
    # verified argmax box matches prompt in practice)
    best_idx = int(s_all.argmax())
    m0 = m_all[best_idx] > 0.5
    area = int(m0.sum())
    print(f"best_idx={best_idx} score={s_all[best_idx]:.4f} "
          f"mask: shape={m0.shape} area_px={area} ({area/(w*h)*100:.1f}% of image)")
    Image.fromarray((m0.astype(np.uint8) * 255)).save(OUT_DIR / "mask0.png")
    # quick vis overlay
    vis = image.copy()
    arr = np.array(vis)
    arr[m0] = (arr[m0] // 2) + (0, 128, 0) // 2
    Image.fromarray(arr).save(OUT_DIR / "vis0.png")
    print(f"saved {OUT_DIR}/mask0.png and vis0.png")
    print("SMOKE TEST PASSED")
else:
    print("no masks produced -> SMOKE TEST FAILED (but pipeline ran)")
