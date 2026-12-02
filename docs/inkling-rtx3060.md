# Inkling 2 Mini on 12 GB RTX 30-series GPUs

Since December 1, 2026, `main` runs Inkling 2 Mini faster on GPUs with compute
capability 8.6, such as the RTX 30-series. It was measured on an RTX 3060 12 GB.
The new kernels and defaults apply to sm_86 only for now. Other GPUs keep their
earlier paths, except for the changes listed at the end.

## What changed on sm_86

- **Prefill.** The IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS and IQ2_S gate/up experts and
  the Q2_0, Q1_0 and NVFP4 down experts run as grouped GEMMs on int8 tensor
  cores, with llama.cpp's MMQ products: Q8_1 activations and the weights'
  exact int8 codes. Before, these IQ experts ran one routed row at a time.
- **Decode.** The IQ MoE dot-product kernels handle 4 rows per warp and 4 warps
  per block, Q1_0 experts get their own decode tile, and the Chimachima ITQ
  experts get a compiled epilogue and an occupancy-sized GEMV grid.
- **FP8 KV cache.** Triton has no FP8 E4M3 type below sm_89, so
  `--kv-cache-dtype fp8_e4m3` failed on these GPUs. The attention kernels now
  read the cache bytes and convert them in software.
- **Memory.** The memory of vLLM's start-up profile pass is released before
  the KV cache is allocated (0.9 to 1.5 GB less at start-up on a 12 GB card),
  and expert tensors move to the GPU as they load.
- **GGUF CUDA extension.** The decode kernels and the int8 code workspace of
  the IQ prefill are in kaiLLM's GGUF CUDA extension, which the release
  archive doesn't include. `bash install.sh` builds it on these GPUs with the
  installed CUDA compiler, and `kaillm doctor` reports it as
  `GGUF_CUDA_extension`. Without it, decode falls back to Triton kernels and
  runs about 4x slower.

## Results

RTX 3060 12 GB, Linux, one GPU. llama.cpp is the b12870 release, with flash
attention and an F16 KV cache.

| File | Cell | llama.cpp | kaiLLM |
|---|---|---:|---:|
| Dondon `Q2_K_XXS` (6.5 GB) | Prefill, 512 / 2,048 tokens | 649 / 674 | 738 / 995 |
| Dondon `Q2_K_XXS` (6.5 GB) | Decode, batch 1 / 8 / 16 | 52.1 / 102.1 / 105.4 | 58.3 / 145.8 / 165.5 |
| Dondon `Q2_K_S` (8 GB) | Prefill, 512 / 2,048 tokens | 686 / 692 | 641 / 729 |
| Dondon `Q2_K_S` (8 GB) | Decode, batch 1 / 4 / 8 | 47.0 / 82.2 / 91.0 | 55.1 / 105.7 / 127.4 |
| Dondon `Q2_K_S` (8 GB) | 76,000-token prompt: prefill / decode | 458 / 32.7 | 413 / 35.6 |
| Chimachima `Q2_K_XXS` (6.5 GB) | Prefill, 512 / 2,048 tokens | - | 521 / 663 |
| Chimachima `Q2_K_XXS` (6.5 GB) | Decode, batch 1 / 8 | - | 48.8 / 124.3 |

All numbers are tokens per second. Prefill is one request with a prompt of 512
or 2,048 tokens of real text and one output token. Decode is the steady
aggregate rate of 1 to 16 concurrent chat requests of 512 tokens each. kaiLLM's
servers used 2,048-token prefill chunks (256 for the decode cells) and a BF16 KV
cache for Dondon `Q2_K_XXS`, 1,024-token chunks and an FP8 KV cache for
`Q2_K_S`, and 1,024-token chunks and a BF16 KV cache for Chimachima. For the
76,000-token cell, kaiLLM's FP8 KV cache holds 77,787 tokens, llama.cpp used a
q8_0 KV cache, and the card still had 1 GiB free with a desktop running on it.
With a desktop using about 1 GB, these servers brought the card to 10.6 to 11.0
GiB at start-up, so on a 12 GB card that also drives a display they keep 1 GiB
free only while the desktop stays near 1 GB. With a heavier desktop,
`--max-num-batched-tokens 1024` lowers the start-up peak by about 1.5 GB (Dondon
`Q2_K_XXS` then prefills 2,048 tokens at 849 tok/s), and a smaller
`--kv-cache-memory-bytes` helps for `Q2_K_S`. llama.cpp can't load Chimachima.
On the same card, `main` before this update prefilled Dondon `Q2_K_XXS` at about
208 tok/s at both lengths, and Chimachima at 485 / 584 tok/s with decode at
47.5 / 122.2 tok/s.

Accuracy on 64 held-out text windows against the BF16 model (KL divergence over
the top-10 tokens, lower is better):

| File | llama.cpp | Before | After |
|---|---:|---:|---:|
| Dondon `Q2_K_XXS` (6.5 GB) | 0.0993 | 0.0996 | 0.0998 |
| Dondon `Q2_K_S` (8 GB) | 0.0689 | 0.0693 | 0.0690 |
| Chimachima `Q2_K_XXS` (6.5 GB) | - | 0.0610 | 0.0615 |

## Switches

The main switches, read from the environment. Set one to `0` to turn its path
off, or to `1` to force it on another GPU:

| Variable | Path |
|---|---|
| `KAILLM_INKLING_IQ_MMQ` | int8 prefill GEMM for the IQ experts |
| `KAILLM_INKLING_NT_MMQ` | int8 prefill GEMM for the Q2_0, Q1_0 and NVFP4 experts |
| `KAILLM_INKLING_IQ_I8W` | int8 code workspace above 8,192 routed rows |
| `KAILLM_MOE_VEC_MULTI` | rows per warp of the IQ decode kernels (`1`, `2` or `4`) |
| `KAILLM_INKLING_FP8_SOFT` | software FP8 E4M3 decode in the attention kernels |
| `KAILLM_ITQ_GLUE` | compiled ITQ epilogue |

## Changes on every GPU

- The MoE combine (routing weights times expert outputs, summed over the 8
  slots) runs as eager PyTorch operations. With the fixed compile
  configurations, the compiled combine got a very slow tile. The eager
  operations are deterministic. Set `KAILLM_INKLING_EAGER_MAX_T=combine:0` to
  compile it again.
- The release of the profile pass's memory and the expert streaming at load
  time. Neither changes the numerics.
- The IQ dequantize kernels launch 8 warps per block. The outputs are the same.
