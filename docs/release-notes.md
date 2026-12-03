# December 3, 2026

Cross-architecture Inkling 2 Mini optimization release spanning Blackwell (`sm_120` RTX 5090, `sm_121` DGX Spark GB10) and Ampere (`sm_86` RTX 3080 10 GB and RTX 3050 6 GB), strictly preserving an exact BF16 KV cache across every GPU, track, and `--trust-me-bro` level.

- **Triton Tensor-Core Split-K paged draft attention & 4-bit Markov head (`--dspark`).** Replaced boolean-masked draft SDPA with `_flash_draft_local_tc` (`dspark_attention.py`, zero KV copy), cutting 3-layer draft attention by **19.4×** at batch 1 (`450.5 → 23.3 us`) and **9.8×** at batch 4 (`492.7 → 50.4 us`) on RTX 5090 (**9.6× / 5.8×** on DGX Spark), paired with fused `markov_gru_step_256` and `KAILLM_DSPARK_MARKOV_BITS=4`. On RTX 5090, lossless `--dspark --spec-tokens 5` rises to **363.0 / 438.4 tok/s** (sampled / greedy coding B1, `Chimachima Q2_K_XS`, `+10.1%` sampled, `+17.5%` at 57k) and **283.2 / 348.7 tok/s** (`+21.2%` sampled) on `UD-Q4_K_M`.
- **Inlined ITQ `(4,4)` decode & concurrent hybrid ITQ+NVFP4 side-stream.** Moved `case 4:` (55–72% of `gate_up` experts in `Chimachima Q2_K_XXS`) out of `__noinline__` rare dispatch, added race-free `itq_moe_gemv_all_fast` with concurrent NVFP4 side-stream overlap (`KAILLM_ITQ_HYBRID_STREAM=1` default on Blackwell, `0` on Ampere), and locked `BM8_MIN_R=1024` across all 21 GGUF quant types. On RTX 5090 exact mode, `Chimachima Q2_K_XXS` rises to **193.9 / 196.2 tok/s** B1 (`+12.0% / +12.6%`), **846.6 / 873.8 tok/s** B16, **1,047.8 / 1,079.6 tok/s** B32, and **166.1 / 167.5 tok/s** at 57k context (Prose / Coding).
- **DGX Spark (`sm_121` GB10) L2-aware tuning & batch-64 exact serving.** Enabled `sm_121` in `blackwell.py`, eliminated 48-SM attention wave quantization (`B>=32` `S=4`, `B=1` global `S=16`), tuned L2-resident FP16 GGUF expert chunking (`e_chunk=2` for 2304×2304 fits 24 MiB L2, `+19–25%`), full INT8 ITQ decode, and Zipfian per-type `GROUPED_MIN_R`. Exact prefill jumps **3.15×** on `Chimachima Q2_K_XXS` (`729 → 2,296 tok/s`), **10.8×** on `Dondon Q2_K_XXS` (`166.6 → 1,795 tok/s`, decode **3.22×** `18.1 → 58.2 tok/s`), and **2.86×** on `UD-Q4_K_M` (`612 → 1,751 tok/s`). All seven Inkling checkpoints—including 22 GB `UD-Q8_K_XL`—serve 64 concurrent 8k requests (`238.8–380.9 tok/s` burst) on exact BF16 KV with zero OOMs.
- **Ampere `sm_86` exact-only optimizations (RTX 3080 10 GB).** Enabled `sm_86` in `blackwell.py` with 68-SM warm attention split schedules, 85 MiB shared prefill workspace chunking (`ec=16/32` ITQ, `ec=8/16` GGUF), exact `bf16` ITQ prefill default, per-type Ampere `GROUPED_MIN_R`, and `params.clear()` + host embedding VRAM recovery (`+577–653 MiB`). Exact decoding on RTX 3080 jumps **2.00×** prefill / **+52%** B1 decode on `Chimachima Q2_K_XXS` (`859 → 1,715` pf, `65.8 → 100.3` B1, plus newly unlocked B4 `210.9/215.0` and 57k `82.7/83.8`), **+31%** B1 / **+25%** 57k on `Dondon Q2_K_XXS`, and unlocks 100%-GPU `Chimachima Q2_K_XS` (`1,999` pf / `105.3` B1), `Dondon Q2_K_XS`, 8.6 GB `UD-Q2_K_XL`, and lossless `--dspark K=5` (`156.1` sampled / `209.0` greedy coding B1, `3.12×` vs stock T1).
- **Exact CPU-RAM expert offloading & host embeddings (`inkling/expert_offload.py`, `inkling_offload_cuda.cu`).** On low-VRAM GPUs where stock `main` boots 0 of 5 models (all OOM on a 6 GB RTX 3050), two-phase post-Humming live VRAM measurement, Looped-First partial-layer placement (pinning Inkling's 3×-visited looped core `L6..17` first), untied pinned-host zero-copy `embed_tokens`, a persistent AVX2+FMA+F16C CUDA-Graph HostNode engine supporting all 21 GGML formats + hybrid ITQ/NVFP4 with 30 ms adaptive spin-then-sleep (eliminating CPU C6/P-state wakeup stalls), and fused double-buffered async PCIe DMA prefill (99.8% of PCIe x4 wire speed) unlock all six Inkling checkpoints with exact BF16 KV cache: `Chimachima Q2_K_XXS` reaches **408–464 tok/s** prefill, **17.6 / 19.6 tok/s** 8k B1 (Prose / Coding), **15.1 / 16.1 tok/s** zero-queuing B4, and **8.2 / 9.3 tok/s** at 57k BF16 context; 16 GB `UD-Q4_K_M` runs exact on 6.1 GB VRAM at **198 tok/s** prefill and **7.75 tok/s** B1 (**8.1×** faster than zero-copy PCIe). Unified-memory systems (GB10) read `/proc/meminfo` `MemAvailable` and skip automatic offloading.
- **3-level `--trust-me-bro 1|2|3` with hard 5-gram anti-looping lossy speculation.** Extended `--trust-me-bro` to levels `1` (balanced, exact spec verify default), `2` (Quest112, pass-aware MoE top-k `5/6`, W4A8 `lm_head`, calibrated lossy spec), and `3` (Quest64, MoE top-k `4/5`, W4A8 drafter, wild lossy spec `K=6`). Added a `LOSSY_MODE`-only 128-token rolling history ring buffer in `rejection_sampler_utils.py` with exact first step, bigram/trigram exact fallback, and hard 5-gram loop-breaking (`0/8` loops, `4/4` valid Python AST, `3/3` 57k code needle on RTX 5090 L3 `K=6`; `rep8_late=0.0` across full 65,536-token prose runs at `230.2 tok/s` on 5090 and `61.4 tok/s` on Spark; `378.2 tok/s` over 65,536 coding tokens on 5090).
- **Verified exactness (`< 0.1%` 16k PPL across all 4 GPUs).** Multi-prompt 16,376-token exact PPL proofs pass `< 0.1%` on both Prose and Coding across ITQ and GGUF MoE backends on RTX 5090 (`+0.015% / +0.051%` `Chimachima Q2_K_XXS`, `+0.056% / -0.078%` `UD-Q4_K_M`), DGX Spark (`+0.094% / -0.005%`, `-0.062% / +0.005%`), RTX 3080 (`+0.030% / +0.094%`, `-0.020% / -0.030%`), and RTX 3050 with CPU-RAM offload (`+0.065% / +0.088%` `Chimachima Q2_K_XXS`, `-0.035% / -0.057%` `Dondon Q2_K_XXS`, `+0.025% / +0.073%` 16 GB `UD-Q4_K_M`).

# December 2, 2026

Broad Inkling 2 Mini kernel, memory, and batching optimizations for Blackwell GPUs (RTX 5090 and RTX 5080), keeping an exact BF16 KV cache across all modes.

- **Universal 21-format CUDA MoE kernels.** Native decode GEMV, expert-grouped `BM=4` GEMV, and L2-chunked FP16 prefill kernels for all Inkling GGUF quantizations: `NVFP4`, `MXFP4`, `Q1_0`, `Q2_0`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `Q4_0`, `Q5_0`, `Q8_0`, and `Q2_K`–`Q6_K`. On RTX 5090 (8,192-token prose prompts, exact mode), `Dondon Q2_K_XS` rises from 1,094 to 9,945 prefill tok/s and 57.0 to 203.6 batch-1 decode tok/s; `UD-Q2_K_XL` rises from 1,583 to 9,911 prefill tok/s and 72.3 to 206.2 decode tok/s.
- **Super-fused hybrid ITQ + NVFP4 MoE pipeline.** Fused post-routing and combine CUDA kernels with in-place NVFP4 combine remove the second FP32 intermediate buffer for hybrid checkpoints such as `Chimachima Q2_K_XXS`. On RTX 5080 16 GB, exact-mode prefill improves +50% (3,831 to 5,756 tok/s), batch-1 decode +17% (119.6 to 139.6 tok/s), and peak VRAM drops by 680 MiB.
- **Fused same-input dense projections.** Concatenates compatible attention projections sharing the same normalized input at load time for both quantized Humming weights and unquantized BF16 layers (`FusedBF16Linear`, used on `UD-Q8_K_XL`).
- **High-batch and speculative-verification kernels.** Extended fused Inkling controller kernels to `T <= 32` (warp-parallel blend, bank-conflict-free shared memory), exact fused routing to `T <= 24`, high-batch attention KV splits for `B > 16`, and quant-width-aware `BM=4` MoE dispatch. On RTX 5090, `Chimachima Q2_K_XXS` reaches 791.7 tok/s at batch 16 (+20%) and 917.1 tok/s at batch 32 in exact mode; lossless `--dspark --spec-tokens 3` on `Chimachima Q2_K_XS` reaches 341.5 tok/s at batch 4 (+19.5%). On RTX 5080 16 GB, `Chimachima Q2_K_XXS` reaches 455.2 tok/s at batch 12 (+6.7%).
- **Opt-in `--trust-me-bro` mode.** Strict no-op when omitted and always keeps an exact BF16 KV cache. Enables Quest sparse global attention on exact BF16 KV (up to +43% at 57,344-token context), auto-scaled FP8 prefill MoE, W4A8/W5A8 INT8 quantization for dense projections and untied `lm_head`, and Quest-in-Verify with exact speculative verification under `--dspark`. On RTX 5090, `Chimachima Q2_K_XXS` reaches 992.7 tok/s at batch 32, `UD-Q8_K_XL` improves +45% prefill / +43% 57k decode with lower peak VRAM, and `Chimachima Q2_K_XS` full 65,536-token outputs reach 202.9 / 473.3 tok/s (plain, batch 1 / 4) and 214.3 / 410.8 tok/s (`--dspark --spec-tokens 3`, batch 1 / 4).
- **Opt-in lossy speculative decoding (`KAILLM_T2_LOSSY_SPEC=1`).** Off by default under `--trust-me-bro --dspark`; when enabled, relaxes speculative rejection sampling via ratio boost (`KAILLM_T2_SPEC_BETA`), target probability floor (`KAILLM_T2_SPEC_MIN_P`), log-prob gap (`KAILLM_T2_SPEC_MAX_GAP`), and greedy tolerance (`KAILLM_T2_SPEC_GREEDY_GAP`). Reaches up to 232.1 / 596.2 tok/s (`Chimachima Q2_K_XS`, `K=4`, `beta=5.0`) and 252.5 / 533.8 tok/s (`Dondon Q2_K_XS`, `K=3`, `beta=5.0`) at batch 1 / 4 on RTX 5090, and 200.9–208.3 tok/s at batch 1 on RTX 5080, at the trade-off of shifting outputs toward the drafter and increasing late-stage repetition risk over 64k unconditional prose runs at high `beta`.
- **Non-Blackwell fallback fix.** Fixed missing fallback imports and output dtype propagation in `InklingExperts.forward` when `KAILLM_INKLING_BLACKWELL_FAST=0`.

# November 27, 2026

- Linux x86-64 installs from a source checkout use its serving code with a
  checksum-verified binary and dependency base.
- The default LFM3 chat configuration supports OpenAI-compatible function
  calling. Streamed and complete responses expose thinking separately from
  the final answer.
- With the bundled CUDA 13.0 and a GCC 16 or newer default, the launcher can
  select an installed compatible compiler pair. The installer and
  `kaillm doctor` report the configuration.
- Local GGUFs with unsupported architecture or Inkling layout fail during
  header inspection, before the engine starts.
- Added an [Inkling source installer for DGX Spark](../README.md#dgx-spark), an
  optional DSpark-5 draft cache window, and opt-in parallel projections
  for single-request Dondon XS plain decoding.
- Added opt-in Inkling Chimachima XS verification on RTX 5090
  (`KAILLM_INKLING_CHIMA_XS_ROW_STABLE_DS5=1`) and Dondon M prefill and
  verification kernels on RTX PRO 6000
  (`KAILLM_INKLING_DONDON_IQ_PREFILL=1` and `KAILLM_INKLING_DONDON_IQ_VERIFY=1`).
  These options target a single request with BF16 KV, DSpark-5, a 73,728-token
  context, and 512-token prefill chunks.

# kaiLLM 0.1.0rc6

ITQ tensors at 3.5 and 4 bits per weight, for the v2.0 LFM3 chimachima checkpoints.

- kaiPTQ checkpoints can now contain ITQ tensors at 3.5 and 4 bits per weight:
  2 weights per step, at 7 or 8 bits per step. The v2.0 750 MB and 1000 MB
  checkpoints in
  [kaitchup/LFM3-1.7B-chimachima-kaiPTQ](https://huggingface.co/kaitchup/LFM3-1.7B-chimachima-kaiPTQ)
  use them and need this release. The kernels are prebuilt for compute
  capability 8.6 and 12.0.
- Everything else is unchanged from 0.1.0rc5.

# kaiLLM 0.1.0rc5

Qwen3.8 27B kaiPTQ checkpoints, which also run on the RTX 3060, and DSpine speculative decoding.

- kaiPTQ checkpoints can now contain ITQ tensors: trellis codes, as in QTIP,
  decoded with an integer table, from 1.25 to 3 bits per weight. Each step
  decodes 4 weights from a 12-bit table, or 2 weights from a 10-bit table of
  int8 pairs. The decode, GEMV and prefill kernels are prebuilt for compute
  capability 8.6 and 12.0, so the first server start doesn't compile them.
- Qwen3.8 kaiPTQ checkpoints run on the RTX 3060 (compute capability 8.6).
  Plain Qwen3.5 and Qwen3.8 GGUFs are still qualified on Blackwell only.
- The first one, Q2_K_XXS in
  [kaitchup/Qwen3.8-27B-chimachima-kaiPTQ](https://huggingface.co/kaitchup/Qwen3.8-27B-chimachima-kaiPTQ),
  is 6.73 GB, the same file size as unsloth's UD-IQ1_M. Its KL divergence to
  the BF16 model on held-out reasoning traces and code is 57% lower. On the
  RTX 3060, kaiLLM runs it 14% faster at batch 1 and 34% faster at batch 8
  than llama.cpp runs UD-IQ1_M, and prefills 83% faster. On the RTX Pro 6000,
  it is 3% slower at batch 1, but 84% faster at batch 8, 132% faster at
  batch 16, and it prefills 54% faster.
- DSpine speculative decoding with `--dspine`, one sequence at a time:
  kaiLLM serves a DSpine drafter next to a Qwen3.8 27B GGUF. The chimachima
  repository has a 4-bit copy of Tencent's drafter, and a drafter in Tencent's
  own format is converted once to the same 4-bit weights. In a chat with
  thinking, it makes the Q2_K_XXS checkpoint 1.85× faster on the RTX Pro 6000
  and 1.92× faster on the RTX 3060. On GPUs with 16 GB or less, `--dspine`
  defaults to a 1 GiB KV cache and 512-token prefill chunks: with the larger
  defaults, the server went past 12 GB and decoding got about 4x slower.
- The installer now works from a clone of the repository: it imported the
  clone's kaillm folder instead of the installed package and failed at its
  last step.
- MTP speculative decoding now uses the same verification paths as DSpine:
  split-KV attention sized for each verification length, and vLLM's fused GDN
  path up to 16 tokens. I didn't measure the 0.1.0rc4 MTP figures again with
  this release.
- unsloth's UD-IQ1_M runs, but kaiLLM's kernels for the IQ1_M and IQ2 formats
  aren't optimized yet: llama.cpp is much faster with it.

# kaiLLM 0.1.0rc4

The weights now stay quantized in VRAM, as with llama.cpp.

- The serving defaults no longer keep any persistent dequantized or repacked
  copy of the weights: no BF16 prefill cache, no Marlin repack, no F16 copy of
  Q6_K weights and no CPU RAM cache. Weights are dequantized on the fly, inside
  the kernels or one matrix at a time for prefill. The weights loaded in VRAM
  are within 1% of the GGUF file size on the A40 and RTX 5090. With 0.1.0rc3,
  the 500 MB chimachima checkpoint took 4.88 GiB of VRAM.
- YAQA prefill without the BF16 cache: kaiLLM decodes the YAQA weights of one
  matrix at a time, then multiplies them with cuBLAS (FP16 inputs, FP32
  output). The kaiPTQ checkpoints themselves are unchanged, but their prefill is
  slower than with 0.1.0rc3.
- RTX 3060 and A40 (compute capability 8.6): the resident small-batch decode
  path for YAQA is off, since it needed the full dequantized weight cache.
- The short-context speed figures were measured again with this release, against llama.cpp 93cf736, on the RTX 3060,
  A40, RTX 5090 and RTX Pro 6000. On the RTX 3060, this llama.cpp is much
  faster at batch 8 and 16 than the build I used for the earlier figures, so
  the gains listed below for 0.1.0rc3 are smaller against it.

# kaiLLM 0.1.0rc3

Highly experimental GGUF and mixed YAQA/GGUF serving built on vLLM, using parts
of llama.cpp/ggml. Optimized for LFM3 on RTX 3060, A40 and RTX 5090, and for
Qwen3.8 27B on RTX Pro 6000.

- Qwen3.5/Qwen3.8 GGUF support (Gated DeltaNet + attention), qualified on
  Blackwell (compute capability 12.0). The tokenizer, config and chat template
  come from the GGUF itself. GGUFs with MTP layers use MTP speculative decoding
  by default, with 4 draft tokens up to 8 concurrent sequences; `--spec-tokens`
  turns speculation on or off at any capacity.
- Qwen3.8 27B (unsloth UD-Q4_K_XL and UD-Q2_K_XL) on an RTX Pro 6000: faster
  than llama.cpp at batches 1, 2, 8 and 16, with and without speculative
  decoding.
- suisui on the RTX 3060: +9.6% to +15.4% at batch 1 and +116% to +125% at batch 16
  compared with llama.cpp.
- Shared GGUF paths: every GGML format with a Q8_1 dot product, including the
  legacy Q4_0/Q4_1/Q5_0/Q5_1 formats, runs through fused native decode kernels
  (one activation preparation per projection group) and fused MMQ for larger
  batches and prefill. Activation block sums now use the quantized values, as
  in current llama.cpp, which lowers the quantization error of Q4_0, Q4_1, Q5_x,
  Q4_K and Q5_K matrices.
- Lower CPU overhead when pinned host memory is unavailable.

The llama.cpp benchmark baseline was not optimized. See the README for
the measured gains and slowdowns.

Qwen3.5/Qwen3.8 on Ampere GPUs, and RTX 5080 and RTX 3090 qualification are planned.
