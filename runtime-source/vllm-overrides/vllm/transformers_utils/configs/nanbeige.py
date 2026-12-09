# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nanbeige (Looped Transformer) model configuration for vLLM / kaiLLM."""

from typing import Any

from transformers.configuration_utils import PreTrainedConfig


class NanbeigeConfig(PreTrainedConfig):
    model_type = "nanbeige"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 166_144,
        hidden_size: int = 3072,
        intermediate_size: int = 10_752,
        num_hidden_layers: int = 22,
        num_physical_layers: int | None = None,
        num_loops: int = 2,
        skip_loop_final_norm: bool = False,
        num_attention_heads: int = 48,
        num_key_value_heads: int = 8,
        head_dim: int | None = 128,
        hidden_act: str = "silu",
        max_position_embeddings: int = 524_288,
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-5,
        use_cache: bool = True,
        pad_token_id: int | None = 0,
        bos_token_id: int | None = 166_100,
        eos_token_id: int | list[int] | None = 166_101,
        tie_word_embeddings: bool = False,
        rope_theta: float = 120_000_000.0,
        rope_scaling: dict[str, Any] | None = None,
        rope_parameters: dict[str, Any] | None = None,
        rope_is_neox_style: bool = False,
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        **kwargs: Any,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.num_loops = max(1, int(num_loops))
        if num_physical_layers is None:
            # Handle both unexpanded HF configs (num_hidden_layers=22, num_loops=2)
            # and pre-expanded configs (num_physical_layers=22, num_hidden_layers=44).
            self.num_physical_layers = int(num_hidden_layers)
            self.num_hidden_layers = self.num_physical_layers * self.num_loops
        else:
            self.num_physical_layers = int(num_physical_layers)
            self.num_hidden_layers = self.num_physical_layers * self.num_loops
        self.skip_loop_final_norm = bool(skip_loop_final_norm)
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = (
            int(num_key_value_heads)
            if num_key_value_heads is not None
            else self.num_attention_heads
        )
        self.head_dim = (
            int(head_dim)
            if head_dim is not None
            else self.hidden_size // self.num_attention_heads
        )
        self.hidden_act = hidden_act
        self.max_position_embeddings = int(max_position_embeddings)
        self.initializer_range = float(initializer_range)
        self.rms_norm_eps = float(rms_norm_eps)
        self.use_cache = bool(use_cache)
        self.rope_theta = float(rope_theta)
        self.rope_scaling = rope_scaling
        if rope_parameters is None:
            rope_parameters = {
                "rope_type": "default",
                "rope_theta": self.rope_theta,
            }
            if isinstance(rope_scaling, dict):
                rope_type = rope_scaling.get("type", rope_scaling.get("rope_type"))
                if rope_type:
                    rope_parameters["rope_type"] = rope_type
                for k, v in rope_scaling.items():
                    if k not in ("type",):
                        rope_parameters[k] = v
        self.rope_parameters = rope_parameters
        self.rope_is_neox_style = bool(rope_is_neox_style)
        self.attention_bias = bool(attention_bias)
        self.attention_dropout = float(attention_dropout)
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
