# SPDX-License-Identifier: Apache-2.0
"""The one switch of Inkling 2 Mini's Blackwell kernels: CUDA MoE kernels for IQ1_S / IQ2_S / IQ3_XXS / IQ4_NL
experts, the fast ITQ expert kernels (128B-coalesced decode, split-K GEMV, int8 prefill, fused epilogues), the fused
CUDA glue / attention kernels, the zero-workspace convolutions and the lighter profile run.

KAILLM_INKLING_BLACKWELL_FAST:
  auto (default)  on for compute capability 12.0 only (RTX 5090, RTX PRO 6000); every other GPU runs main's paths;
  1               on for every GPU the native builds support (sm_86 / sm_120 / sm_121; validated on sm_120 only);
  0               off everywhere.
The per-path switches (KAILLM_INKLING_FUSED_MIX, KAILLM_INKLING_FAST_IQ_MOE, ...) still turn one path off while this
switch is on.  Code that checks enabled() takes main's code when it returns False.
"""

from __future__ import annotations

import os
from functools import lru_cache

import torch

ENV = "KAILLM_INKLING_BLACKWELL_FAST"
TARGET = (12, 0)


@lru_cache(maxsize=None)
def _capability(index: int):
    try:
        return tuple(torch.cuda.get_device_capability(index))
    except Exception:  # no usable CUDA device (CPU tests, mocks)
        return None


def enabled(t) -> bool:
    """True when the Blackwell paths run for a tensor (or torch.device) t."""
    device = getattr(t, "device", t)
    if getattr(device, "type", None) != "cuda":
        return False
    mode = os.environ.get(ENV, "auto").strip().lower()
    if mode == "0":
        return False
    index = getattr(device, "index", None)
    if index is None:
        try:
            index = torch.cuda.current_device()
        except Exception:
            return False
    capability = _capability(int(index))
    if capability is None:
        return False
    if mode == "1":
        from ..native.cuda_architecture import SUPPORTED
        return capability in SUPPORTED
    return capability == TARGET
