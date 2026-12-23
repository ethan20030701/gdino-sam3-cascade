"""Compatibility shims for running 2024-era mmdet/mmengine code on torch 2.10.

PyTorch 2.6 changed ``torch.load``'s default ``weights_only`` from ``False`` to
``True``. mmengine 0.10.7's checkpoint loader calls ``torch.load`` without that
flag, so loading the teammate's checkpoint (which contains mmengine objects such
as ``HistoryBuffer``) fails with ``UnpicklingError``. We restore the pre-2.6
default for this trusted, local checkpoint.
"""

from __future__ import annotations

import torch

_ORIGINAL_TORCH_LOAD = torch.load
_patched = False


def patch_torch_load() -> None:
    """Make ``torch.load`` default to ``weights_only=False`` (pre-2.6 behavior).

    Idempotent. Only apply this when the checkpoints come from a trusted source.
    """
    global _patched
    if _patched:
        return

    def _patched_torch_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _ORIGINAL_TORCH_LOAD(*args, **kwargs)

    torch.load = _patched_torch_load
    _patched = True


def is_patched() -> bool:
    return _patched
