"""Print installed dist count + key versions (run under each venv's python)."""
import importlib.metadata as m

dists = list(m.distributions())
print("TOTAL_DISTS", len(dists))

for p in ["torch", "transformers", "tokenizers", "mmdet", "mmengine", "mmcv",
          "numpy", "Pillow", "tqdm", "nltk", "shapely", "timm", "ftfy",
          "sam3", "pycocotools", "huggingface-hub", "iopath", "einops"]:
    try:
        print(p, m.version(p))
    except Exception:
        print(p, "MISSING")
