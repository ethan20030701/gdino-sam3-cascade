"""Validate rebuilt envs/*.yml (offline structural + venv cross-check)."""
import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path("/mnt/c/Users/asus/Desktop/gdino_remote_sensing_baseline")


def pip_entries(yml_path: Path):
    doc = yaml.safe_load(yml_path.read_text(encoding="utf-8"))
    deps = doc["dependencies"]
    pip = [d for d in deps if isinstance(d, dict) and "pip" in d][0]["pip"]
    return doc, pip


def main() -> int:
    fails = []

    # ---- sam3.yml ----
    doc, pip = pip_entries(ROOT / "envs/sam3.yml")
    assert doc["name"] == "sam3"
    conda = [d for d in doc["dependencies"] if isinstance(d, str)]
    assert conda == ["python=3.12.13", "pip=26.1.2"], conda
    assert len(pip) == 16, f"sam3 pip entries = {len(pip)}"
    assert len(set(pip)) == len(pip), "duplicates in sam3.yml"
    expected = {
        "einops==0.8.2", "ftfy==6.1.1", "huggingface-hub==1.23.0",
        "iopath==0.1.10", "numpy==1.26.4", "pillow==12.2.0", "psutil==7.2.2",
        "pycocotools==2.0.11", "regex==2026.7.10", "scipy==1.17.1",
        "timm==1.0.27", "torch==2.10.0+cu128", "torchvision==0.25.0+cu128",
        "tqdm==4.68.4", "triton==3.6.0", "typing-extensions==4.15.0",
    }
    if set(pip) != expected:
        fails.append(f"sam3.yml set mismatch: {set(pip) ^ expected}")
    print(f"sam3.yml OK: 16 pip entries, conda=[python=3.12.13, pip=26.1.2]")

    # ---- cross-check: all 16 importable in the sam3 venv ----
    import importlib.metadata as md

    missing = []
    for entry in pip:
        pkg = re.split(r"[=<>!~]", entry)[0].replace("_", "-")
        try:
            md.version(pkg)
        except Exception:
            missing.append(entry)
    if missing:
        fails.append(f"sam3 venv missing: {missing}")
    else:
        print("sam3.yml -> sam3 venv: all 16 packages installed")

    # ---- gdino yml ----
    doc2, pip2 = pip_entries(ROOT / "envs/rs_foundation_gdino_vrsbench.yml")
    assert doc2["name"] == "rs_foundation_gdino_vrsbench"
    assert len(pip2) == 95, f"gdino pip entries = {len(pip2)}"
    assert len(set(pip2)) == len(pip2), "duplicates in gdino yml"
    assert not any(p.startswith("xgboost") for p in pip2), "xgboost not removed!"
    assert "opencv-python==5.0.0.93" not in pip2, "duplicate opencv-python not removed!"
    assert "opencv-python-headless==5.0.0.93" in pip2, "headless opencv missing!"
    assert "cmake==4.4.0" in pip2 and "ninja==1.13.0" in pip2, "cmake/ninja lost!"
    assert "nltk==3.10.0" in pip2 and "shapely==2.1.2" in pip2, "nltk/shapely lost!"
    print(f"gdino yml OK: 95 pip entries, xgboost+dup-opencv removed, headless kept")

    if fails:
        print("\nFAILURES:")
        for f in fails:
            print(" -", f)
        return 1
    print("\nALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
