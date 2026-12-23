"""Static import-closure analysis v2 for the SAM3 inference entry path.

Read-only AST walk. From the entry modules, recursively follows sam3-internal
imports and classifies every third-party import as:
  - MODULE-LEVEL: fires at import time (missing -> ImportError on entry import)
  - GUARDED:      inside try/except (optional / has fallback)
  - LAZY:         inside a function body (fires only if that code path runs)
"""
import ast
import sys
from pathlib import Path

STDLIB = {
    "__future__", "abc", "argparse", "atexit", "base64", "collections",
    "colorsys", "contextlib", "copy", "csv", "dataclasses", "datetime",
    "enum", "fnmatch", "functools", "gc", "gzip", "heapq", "html", "importlib",
    "inspect", "io", "itertools", "json", "logging", "math", "multiprocessing",
    "numbers", "operator", "os", "pathlib", "pickle", "queue", "random", "re",
    "shutil", "signal", "socket", "string", "subprocess", "sys", "tempfile",
    "textwrap", "threading", "time", "traceback", "types", "typing", "unittest",
    "uuid", "warnings", "weakref", "zipfile", "ctypes", "platform",
}

SIBLING_HACKS = {  # imported via sys.path tricks, actually sam3-internal
    "act_ckpt_utils", "box_ops", "common", "data_misc", "geometry_encoders",
    "model_builder", "model_misc", "necks", "sam3_image_dataset", "sam3_infer",
}

MODULE_TO_DIST = {
    "PIL": "pillow", "cv2": "opencv(-headless)", "decord": "decord",
    "einops": "einops", "ftfy": "ftfy", "huggingface_hub": "huggingface-hub",
    "hydra": "hydra-core", "iopath": "iopath", "matplotlib": "matplotlib",
    "numba": "numba", "numpy": "numpy", "omegaconf": "omegaconf",
    "open_clip": "open-clip-torch", "openai": "openai", "pandas": "pandas",
    "psutil": "psutil", "pycocotools": "pycocotools", "rapidjson": "python-rapidjson",
    "scipy": "scipy", "skimage": "scikit-image", "sklearn": "scikit-learn",
    "timm": "timm", "torch": "torch", "torchvision": "torchvision",
    "tqdm": "tqdm", "triton": "triton", "typing_extensions": "typing-extensions",
    "xformers": "xformers", "tensordict": "tensordict", "torchcodec": "torchcodec",
    "torchmetrics": "torchmetrics", "submitit": "submitit",
    "cc_torch": "(meta-internal)", "torch_generic_nms": "(meta-internal)",
    "flash_attn_interface": "flash-attn(FA3)", "detectron2": "detectron2",
}


def module_to_path(root: Path, module: str) -> Path | None:
    parts = module.split(".")
    if parts[0] != "sam3":
        return None
    pkg = root.joinpath(*parts)
    if pkg.with_suffix(".py").is_file():
        return pkg.with_suffix(".py")
    if (pkg / "__init__.py").is_file():
        return pkg / "__init__.py"
    return None


def analyze(root: Path, entries: list[str]):
    module_level, guarded, lazy = {}, set(), set()  # name -> first file
    seen, queue = set(), [f"sam3.{e}" for e in entries]

    while queue:
        mod = queue.pop()
        if mod in seen:
            continue
        seen.add(mod)
        path = module_to_path(root, mod)
        if path is None:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        rel = str(path.relative_to(root))

        def walk(node, depth_try, depth_func):
            for ch in ast.iter_child_nodes(node):
                if isinstance(ch, ast.Try):
                    walk(ch, depth_try + 1, depth_func)
                elif isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                    walk(ch, depth_try, depth_func + 1)
                elif isinstance(ch, ast.ClassDef):
                    walk(ch, depth_try, depth_func)  # class body ≈ module scope
                elif isinstance(ch, ast.Import):
                    for a in ch.names:
                        rec(a.name)
                elif isinstance(ch, ast.ImportFrom):
                    if ch.module and ch.level == 0:
                        rec(ch.module)
                else:
                    walk(ch, depth_try, depth_func)

        def rec(name):
            top = name.split(".")[0]
            if top == "sam3":
                if module_to_path(root, name) or module_to_path(root, name.rsplit(".", 1)[0]):
                    queue.append(name)
                return
            if top in STDLIB or top in SIBLING_HACKS:
                return
            kind = "guarded" if depth_try > 0 else ("lazy" if depth_func > 0 else "module")
            # closure trick: rec defined inside analyze loop, use current walk vars
            rec._ctx = (rel, kind)  # type: ignore[attr-defined]
            if kind == "module":
                module_level.setdefault(top, (rel, depth_try > 0))
                if depth_try > 0:
                    guarded.add(top)
            elif kind == "lazy":
                lazy.add(top)
            else:
                guarded.add(top)

        # bind depth context per walk call
        def make_rec(rel, kind):
            pass

        class W:
            def __init__(self, rel):
                self.rel = rel

            def walk(self, node, dt, df):
                for ch in ast.iter_child_nodes(node):
                    if isinstance(ch, ast.Try):
                        self.walk(ch, dt + 1, df)
                    elif isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                        self.walk(ch, dt, df + 1)
                    elif isinstance(ch, ast.ClassDef):
                        self.walk(ch, dt, df)
                    elif isinstance(ch, ast.Import):
                        for a in ch.names:
                            self.rec(a.name, dt, df)
                    elif isinstance(ch, ast.ImportFrom):
                        if ch.module and ch.level == 0:
                            self.rec(ch.module, dt, df)
                    else:
                        self.walk(ch, dt, df)

            def rec(self, name, dt, df):
                top = name.split(".")[0]
                if top == "sam3":
                    if module_to_path(root, name):
                        queue.append(name)
                    else:
                        parent = name.rsplit(".", 1)[0]
                        if module_to_path(root, parent):
                            queue.append(parent)
                    return
                if top in STDLIB or top in SIBLING_HACKS:
                    return
                if df > 0:
                    lazy.add(top)
                elif dt > 0:
                    guarded.add(top)
                else:
                    module_level.setdefault(top, self.rel)

        W(rel).walk(tree, 0, 0)

    return module_level, guarded, lazy, seen


if __name__ == "__main__":
    root = Path(sys.argv[1])
    entries = sys.argv[2:]
    ml, gd, lz, seen = analyze(root, entries)
    ml_only = {k for k in ml if k not in gd}
    print(f"closure: {len(seen)} sam3 modules reached")
    print(f"\n=== MODULE-LEVEL unguarded ({len(ml_only)}) — import crashes if missing ===")
    for m in sorted(ml_only):
        print(f"  {m:22s} -> {MODULE_TO_DIST.get(m, '?'):26s} first: {ml[m]}")
    print(f"\n=== TRY-GUARDED ({len(gd)}) — has fallback ===")
    for m in sorted(gd):
        print(f"  {m:22s} -> {MODULE_TO_DIST.get(m, '?')}")
    print(f"\n=== LAZY/function-level ({len(lz)}) — only if that code path runs ===")
    for m in sorted(lz):
        print(f"  {m:22s} -> {MODULE_TO_DIST.get(m, '?')}")
