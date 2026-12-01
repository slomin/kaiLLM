# SPDX-License-Identifier: Apache-2.0
"""GPU memory checkpoints in the server log (KAILLM_MEMLOG=1): after model loading, the profile run, KV-cache
allocation and CUDA graph capture -- torch allocated / reserved / peak and the driver's free / total, to find VRAM that
is neither weights, KV cache nor graphs (cached free blocks, workspaces).

Also (KAILLM_RELEASE_PROFILE_MEMORY, default 1): with an explicit KV size (kv_cache_memory_bytes), vLLM still runs the
profile forward pass at max_num_batched_tokens and then allocates the KV cache while the pass's activations are still
held by PyTorch's caching allocator; on a 12 GB card that start-up transient was 1.0-1.5 GB on top of weights + KV.
Returning those cached blocks to the driver right after the profile run (torch.cuda.empty_cache) removes the
transient; it changes no numerics (the next prefill allocates its activations again)."""
from __future__ import annotations

import os
import sys


def _report(what: str) -> None:
    import torch

    if not torch.cuda.is_available():
        return
    free, total = torch.cuda.mem_get_info()
    gib = 2 ** 30
    print(f"kaiLLM memlog [{what}]: allocated {torch.cuda.memory_allocated() / gib:.3f} GiB, reserved "
          f"{torch.cuda.memory_reserved() / gib:.3f} GiB, peak allocated {torch.cuda.max_memory_allocated() / gib:.3f} "
          f"GiB, driver free {free / gib:.3f} / {total / gib:.3f} GiB", file=sys.stderr, flush=True)


def _runner_classes():
    for module_name in ("vllm.v1.worker.gpu.model_runner", "vllm.v1.worker.gpu_model_runner"):
        try:
            module = __import__(module_name, fromlist=["GPUModelRunner"])
        except ImportError:
            continue
        cls = getattr(module, "GPUModelRunner", None)
        if cls is not None:
            yield cls


def install_profile_release() -> bool:
    """Release the profile run's cached activation blocks before the KV cache is allocated, when the KV size is
    explicit (kv_cache_memory_bytes); see the module docstring."""
    if os.getenv("KAILLM_RELEASE_PROFILE_MEMORY", "1") != "1":
        return False
    hooked = False
    for cls in _runner_classes():
        original = getattr(cls, "profile_run", None)
        if original is None or getattr(cls, "_kai_profile_release", False):
            continue

        def wrapped(self, *args, __original=original, **kwargs):
            result = __original(self, *args, **kwargs)
            try:
                explicit = bool(self.vllm_config.cache_config.kv_cache_memory_bytes)
            except AttributeError:
                explicit = False
            if explicit:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    if os.getenv("KAILLM_MEMLOG", "0") == "1":
                        _report("after profile_run, before releasing its cached blocks")
                    torch.cuda.empty_cache()
                    if os.getenv("KAILLM_MEMLOG", "0") == "1":
                        _report("after profile_run, cached blocks released")
            return result

        cls.profile_run = wrapped
        cls._kai_profile_release = True
        hooked = True
    return hooked


def install() -> bool:
    install_profile_release()
    if os.getenv("KAILLM_MEMLOG", "0") != "1":
        return False
    hooked = False
    for module_name in ("vllm.v1.worker.gpu.model_runner", "vllm.v1.worker.gpu_model_runner"):
        try:
            module = __import__(module_name, fromlist=["GPUModelRunner"])
        except ImportError:
            continue
        cls = getattr(module, "GPUModelRunner", None)
        if cls is None or getattr(cls, "_kai_memlog", False):
            continue
        for name in ("load_model", "profile_run", "initialize_kv_cache", "capture_model"):
            original = getattr(cls, name, None)
            if original is None:
                continue

            def wrapped(self, *args, __original=original, __name=name, **kwargs):
                result = __original(self, *args, **kwargs)
                _report(f"after {__name}")
                return result

            setattr(cls, name, wrapped)
        cls._kai_memlog = True
        hooked = True
    if hooked:
        try:
            from .host_tables import host_bytes

            import atexit

            atexit.register(lambda: print(f"kaiLLM memlog: pinned host tables {host_bytes() / 2**20:.1f} MiB",
                                          file=sys.stderr, flush=True))
        except ImportError:
            pass
    return hooked
