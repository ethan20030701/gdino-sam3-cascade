"""Quick check: can bert-base-uncased be loaded from the local HF cache (offline)?"""
import os

os.environ["HF_HUB_CACHE"] = "/mnt/c/Users/asus/Desktop/gdino_remote_sensing_baseline/huggingface_cache"
os.environ["TRANSFORMERS_CACHE"] = os.environ["HF_HUB_CACHE"]
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from transformers import AutoTokenizer, AutoModel  # noqa: E402

try:
    t = AutoTokenizer.from_pretrained("bert-base-uncased")
    print("TOKENIZER OK, vocab_size:", len(t))
except Exception as e:  # noqa: BLE001
    print("TOKENIZER FAIL:", type(e).__name__, str(e)[:300])

try:
    m = AutoModel.from_pretrained("bert-base-uncased")
    print("MODEL OK, params:", sum(p.numel() for p in m.parameters()))
except Exception as e:  # noqa: BLE001
    print("MODEL FAIL:", type(e).__name__, str(e)[:300])
