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

Off as well, for every step of the process (singleton decode included), while a row-stable DSpark verifier mode is
enabled: the chimachima XS verifier (KAILLM_INKLING_CHIMA_XS_ROW_STABLE_DS5=1, RTX 5090) or a DGX Spark DSpark5 row
mode (KAILLM_SPARK_DSPARK5_ROW_* / MIXTURE_FMA4 / CHIMACHIMA_*=1).  Their verification rows reproduce main's singleton
arithmetic, so singleton decode must keep it.
"""

from __future__ import annotations

import os
from functools import lru_cache

import torch

ENV = "KAILLM_INKLING_BLACKWELL_FAST"
TARGET = (12, 0)
# row-stable DSpark verifier modes (inkling/chima_verifier.py, inkling/spark_verify_router.py, glue.py, inkling2_loop.py,
# triton_attention.py): any of them set to "1" keeps main's arithmetic everywhere
VERIFIER_ENVS = (
    "KAILLM_INKLING_CHIMA_XS_ROW_STABLE_DS5",
    "KAILLM_SPARK_DSPARK5_ROW_ROUTER", "KAILLM_SPARK_DSPARK5_ROW_POST", "KAILLM_SPARK_DSPARK5_ROW_ATTN_RMS",
    "KAILLM_SPARK_DSPARK5_ROW_EMBEDDING", "KAILLM_SPARK_DSPARK5_ROW_FULL_ROUTER", "KAILLM_SPARK_DSPARK5_ROW_MIXTURE",
    "KAILLM_SPARK_DSPARK5_ROW_SINK", "KAILLM_SPARK_DSPARK5_ROW_DYNAMIC_CONV", "KAILLM_SPARK_DSPARK5_ROW_BIAS",
    "KAILLM_SPARK_DSPARK5_MIXTURE_FMA4", "KAILLM_SPARK_DSPARK5_CHIMACHIMA_XS", "KAILLM_SPARK_DSPARK5_CHIMACHIMA_S",
)


@lru_cache(maxsize=None)
def _capability(index: int):
    try:
        return tuple(torch.cuda.get_device_capability(index))
    except Exception:  # no usable CUDA device (CPU tests, mocks)
        return None


def verifier_rows() -> bool:
    """A row-stable DSpark verifier mode is enabled for this process."""
    return any(os.environ.get(name) == "1" for name in VERIFIER_ENVS)


def enabled(t) -> bool:
    """True when the Blackwell paths run for a tensor (or torch.device) t."""
    device = getattr(t, "device", t)
    if getattr(device, "type", None) != "cuda":
        return False
    mode = os.environ.get(ENV, "auto").strip().lower()
    if mode == "0" or verifier_rows():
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
