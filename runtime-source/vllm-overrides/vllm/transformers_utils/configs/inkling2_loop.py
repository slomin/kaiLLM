# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 Mini (`inkling2_loop`, text model) config for kaiLLM, built from llama.cpp master GGUF metadata
(vllm_gguf_plugin/inkling_metadata.py). Field names follow the GGUF keys; the official checkpoint's config.json
(`Inkling2LoopForConditionalGeneration`) is not read by this runtime.

KV cache of the loop layers (`recurrent_kv_cache_mode`, docs/inkling-kv-modes.md):
- "per_loop" (default): every pass over the loop layers keeps its own KV cache (48 KV caches for 24 layers), as the
  model was trained.
- "last_loop" (transformers PR #51161): one KV cache per loop layer, shared by its passes. Each pass attends over the
  cached past (written by the last pass of earlier steps) plus its own keys / values of the scheduled tokens; only
  the last pass's write persists. Conv states stay per pass. A single-chunk prefill is exact; decode and chunked
  prefill approximate the trained model.
- "global_only": last_loop's sharing on the global-attention loop layers only (11 and 17 in Inkling 2 Mini); the
  sliding-window loop layers keep a KV cache per pass.
Set with --hf-overrides '{"recurrent_kv_cache_mode": "last_loop"}', KAILLM_INKLING_KV_MODE=last_loop, or
`kaillm serve --inkling-kv-mode last_loop`."""

import os

from transformers.configuration_utils import PretrainedConfig

KV_MODES = ("per_loop", "last_loop", "global_only")


class Inkling2LoopConfig(PretrainedConfig):
    model_type = "inkling2_loop"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(self, vocab_size=201024, vocab_size_unpadded=200058, hidden_size=2304, num_hidden_layers=24,
                 num_attention_heads=24, num_key_value_heads=8, head_dim=128, num_experts=128,
                 num_experts_per_tok=8, moe_intermediate_size=1152, intermediate_size=1152, sliding_window=1024,
                 sliding_window_pattern=None, rms_norm_eps=1e-6, max_position_embeddings=1048576,
                 relative_length=16, relative_extent=1024, relative_clip=8.0, qk_clip=22.627416610717773,
                 log_scale_floor=8192, log_scale_alpha=0.1, conv_L_cache=4, attn_res_block_size=6,
                 situ_beta=4.0, situ_linear_beta=25.0, expert_weights_scale=8.0, final_logit_softcapping=30.0,
                 loop_start=6, loop_end=18, loop_count=3, loop_gate_rank=64, tie_word_embeddings=False,
                 **kwargs):
        self.vocab_size = vocab_size
        self.vocab_size_unpadded = vocab_size_unpadded
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_intermediate_size = moe_intermediate_size
        self.intermediate_size = intermediate_size
        self.sliding_window = sliding_window
        self.sliding_window_pattern = list(sliding_window_pattern or [i % 6 != 5 for i in range(num_hidden_layers)])
        self.rms_norm_eps = rms_norm_eps
        self.max_position_embeddings = max_position_embeddings
        self.relative_length = relative_length
        self.relative_extent = relative_extent
        self.relative_clip = relative_clip
        self.qk_clip = qk_clip
        self.log_scale_floor = log_scale_floor
        self.log_scale_alpha = log_scale_alpha
        self.conv_L_cache = conv_L_cache
        self.conv_bias = False
        self.attn_res_block_size = attn_res_block_size
        self.situ_beta = situ_beta
        self.situ_linear_beta = situ_linear_beta
        self.expert_weights_scale = expert_weights_scale
        self.final_logit_softcapping = final_logit_softcapping
        self.loop_start = loop_start
        self.loop_end = loop_end
        self.loop_count = loop_count
        self.loop_gate_rank = loop_gate_rank
        # every layer has attention AND short convs; a non-attention spelling makes vLLM plan it as a hybrid
        # (ModelConfig.is_hybrid: attention KV caches + conv states)
        self.layer_types = ["hybrid"] * num_hidden_layers
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)

    @property
    def num_slots(self) -> int:
        return self.num_hidden_layers + (self.loop_count - 1) * (self.loop_end - self.loop_start)

    def slot(self, layer: int, pass_index: int) -> int:
        """Cache slot of a layer visit (llama.cpp numbering): its conv state, and its KV cache in per_loop."""
        if pass_index == 0 or not (self.loop_start <= layer < self.loop_end):
            return layer
        return self.num_hidden_layers + (pass_index - 1) * (self.loop_end - self.loop_start) + (layer - self.loop_start)

    @property
    def kv_mode(self) -> str:
        """recurrent_kv_cache_mode: the config field (--hf-overrides), else KAILLM_INKLING_KV_MODE, else per_loop."""
        mode = getattr(self, "recurrent_kv_cache_mode", None) or os.environ.get("KAILLM_INKLING_KV_MODE") or "per_loop"
        if mode not in KV_MODES:
            raise ValueError(f"recurrent_kv_cache_mode / KAILLM_INKLING_KV_MODE {mode!r}: use one of {KV_MODES}")
        return mode

    @property
    def kv_shared_layers(self) -> tuple:
        """Loop layers whose passes share one KV cache: none (per_loop), every loop layer (last_loop), the
        global-attention loop layers (global_only)."""
        mode = self.kv_mode
        if mode == "per_loop":
            return ()
        loops = range(self.loop_start, self.loop_end)
        return tuple(l for l in loops if mode == "last_loop" or not self.sliding_window_pattern[l])

    def kv_slot(self, layer: int, pass_index: int) -> int:
        """KV cache slot of a layer visit: its own slot, or the physical layer's when the layer's passes share one."""
        return layer if layer in self.kv_shared_layers else self.slot(layer, pass_index)

    @property
    def conv_channels(self) -> int:
        return 2 * self.head_dim * self.num_key_value_heads + 2 * self.hidden_size
