"""Pure-PyTorch fallback for mmcv ``MultiScaleDeformableAttention``.

Why this exists
---------------
RTX 5060 (Blackwell, sm_120) only runs CUDA 12.8, so we must use
``torch 2.10+cu128``. mmcv 2.1.0 has **no prebuilt wheel** for that
torch/CUDA combo, and its compiled ``mmcv._ext`` is unavailable.

Our GDINO runs in **inference-only** mode (load a pretrained checkpoint, no
optimizer/backward), and after auditing the runtime path, the **only** mmcv
CUDA op actually *called* is ``MultiScaleDeformableAttention``. That op ships
a pure-PyTorch reference implementation
(``multi_scale_deformable_attn_pytorch``, built on ``F.grid_sample``) which is
numerically equivalent to the CUDA kernel. This module makes the import land
on that fallback branch.

Everything else (NMS, bbox filtering) is already pure Python in
``gdino_system/tasks/detection/postprocess.py``, so nothing else needs
patching.

Why the ``mmcv._ext`` stub is unavoidable
-----------------------------------------
``mmcv/ops/__init__.py`` (v2.1.0) eagerly imports *all* ~80 op modules, and
each one runs ``ext_loader.load_ext('_ext', [...])`` at import time:

    def load_ext(name, funcs):
        ext = importlib.import_module('mmcv.' + name)   # -> needs mmcv._ext
        for fun in funcs:
            assert hasattr(ext, fun)
        return ext

So ``from mmcv.ops import MultiScaleDeformableAttention`` **cannot succeed
without an importable ``mmcv._ext``** -- the eager import hits it before it
even reaches the deform-attention module.

We therefore inject a *loud* placeholder: it satisfies the import-time
``hasattr`` checks, but any actual *call* to a compiled op raises a clear
error instead of silently returning garbage. This is the opposite of a
silent dummy -- a wrongly-used CUDA op fails fast and greppably.

Usage
-----
Call **before** any ``import mmcv`` / ``import mmdet``::

    from gdino_system._mmcv_fallback import enable_fallback, verify_fallback
    enable_fallback()
    verify_fallback()   # optional: assert the patch took effect

Or via the ``--use-mmcv-fallback`` flag on ``scripts/run_task.py``.
"""

from __future__ import annotations

import os
import sys
import types

# Directory containing the pure-Python mmcv 2.1.0 source (extracted from the
# sdist). ``import mmcv`` is made to resolve here so we never run setup.py and
# never build the compiled ``mmcv._ext``. Inserted first to shadow site-packages.
MMCV_SRC_DIR = "/home/asus/mmcv-src"

_ENABLED = False


class _DisabledExt:
    """Stand-in returned by ``load_ext('_ext', ...)`` instead of a real module.

    Non-dunder attribute access returns a callable that raises loudly; this
    satisfies the ``hasattr`` probes the op modules perform, while *using* an
    unpatched compiled op is a hard error. We deliberately do NOT register this
    object in ``sys.modules``: keeping ``mmcv._ext`` absent lets
    ``pkgutil.find_loader`` / ``mmcv_full_available()`` report ``False`` (which
    is true — we have no compiled ops) instead of crashing on
    ``mmcv._ext.__spec__ is None``.
    """

    def __getattr__(self, name: str):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)

        def _disabled_op(*args, **kwargs):
            raise RuntimeError(
                f"mmcv fallback: compiled CUDA op `mmcv._ext.{name}` was "
                "called, but it is not available (no compiled mmcv._ext for "
                "torch 2.10+cu128). The fallback only covers "
                "MultiScaleDeformableAttention (pure-PyTorch path). If you "
                "reach this, `{name}` is actually used at runtime and must be "
                "handled separately."
            )

        return _disabled_op


def enable_fallback() -> None:
    """Enable the pure-PyTorch fallback (idempotent).

    Must be called before the first ``import mmcv`` / ``import mmdet``.
    """
    global _ENABLED
    if _ENABLED:
        return

    # 0) Make `import mmcv` resolve to the pure-Python source dir.
    if not os.path.isdir(MMCV_SRC_DIR):
        raise RuntimeError(
            "mmcv fallback: source dir not found: %s. Re-extract it first." %
            MMCV_SRC_DIR)
    if MMCV_SRC_DIR not in sys.path:
        sys.path.insert(0, MMCV_SRC_DIR)

    # 1) Patch ``load_ext`` so the eager ``mmcv.ops`` import gets a stub instead
    #    of trying to import the (non-existent) compiled ``mmcv._ext``.
    import mmcv.utils.ext_loader as _ext_loader
    _orig_load_ext = _ext_loader.load_ext

    def _patched_load_ext(name, funcs):
        if name == "_ext":
            return _DisabledExt()
        return _orig_load_ext(name, funcs)

    _ext_loader.load_ext = _patched_load_ext

    # 2) Import the deform-attention module and force its forward() to take the
    #    ``else`` branch (``multi_scale_deformable_attn_pytorch``) instead of
    #    the compiled ``MultiScaleDeformableAttnFunction.apply``.
    try:
        import mmcv.ops.multi_scale_deform_attn as _msda
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "mmcv fallback: failed to import mmcv.ops.multi_scale_deform_attn. "
            "Is `mmcv==2.1.0` (the pure-Python/lite wheel) installed in this "
            "environment? Original error: %s" % exc
        ) from exc

    _msda.IS_CUDA_AVAILABLE = False
    _msda.IS_MLU_AVAILABLE = False
    _ENABLED = True


def verify_fallback() -> None:
    """Assert the fallback took effect (raises if not)."""
    import mmcv.ops.multi_scale_deform_attn as _msda
    from mmcv.ops import MultiScaleDeformableAttention

    assert not _msda.IS_CUDA_AVAILABLE, "IS_CUDA_AVAILABLE should be False"
    assert isinstance(MultiScaleDeformableAttention, type), (
        "MultiScaleDeformableAttention should be a real class, got %r"
        % (MultiScaleDeformableAttention,)
    )


def is_enabled() -> bool:
    """Whether the fallback has been enabled."""
    return _ENABLED
