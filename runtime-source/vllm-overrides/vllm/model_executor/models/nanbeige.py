# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Nanbeige Looped Transformer model for vLLM / kaiLLM.

Semantics match HuggingFace `Nanbeige/Nanbeige4.3-3B` (`modeling_nanbeige.py`) and
upstream `llama.cpp` (`src/models/nanbeige.cpp`):
  - `num_physical_layers` decoder layers (e.g. 22) share physical weights across
    `num_loops` sequential passes (e.g. 2 -> 44 logical layers).
  - Each logical `(loop_idx, layer_idx)` step owns its own paged KV cache via a
    distinct `Attention` module registered at prefix
    `model.layers.{loop_idx * num_physical_layers + layer_idx}.self_attn.attn`.
  - When `skip_loop_final_norm` is False (Nanbeige4.3-3B), `model.norm` is applied
    at the end of every loop pass (including between loops). When True, `model.norm`
    is applied only once after the final loop.
  - GGUF files use `LLAMA_ROPE_TYPE_NORM` (`rope_is_neox_style=False`), matching
    `llama.cpp` without requiring load-time Q/K weight unpermutation.
"""

from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, ModelConfig, VllmConfig
from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
    tensor_model_parallel_gather,
)
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.configs.nanbeige import NanbeigeConfig

from .interfaces import SupportsQuant
from .utils import (
    AutoWeightsLoader,
    WeightsMapper,
    make_empty_intermediate_tensors_factory,
    maybe_prefix,
)


def _is_ready_bf16(t: object) -> bool:
    return (
        isinstance(t, torch.Tensor)
        and t.dtype == torch.bfloat16
        and t.is_cuda
        and t.ndim == 2
        and (t.shape[1] & 7) == 0
        and t.is_contiguous()
    )


def _bf16_parts(mod: nn.Module) -> tuple[torch.Tensor, ...] | None:
    """Return contiguous CUDA BF16 weight tensor(s) from yaqa_parts, compact GGUF, raw GGUF, or dense layers."""
    if getattr(mod, "bias", None) is not None or getattr(mod, "_kai_input_gather", None) is not None:
        return None
    for attr in ("yaqa_parts", "gguf_compact"):
        packed = getattr(mod, attr, None)
        if packed is not None:
            parts = []
            for part in packed:
                if getattr(part, "is_quantized", True):
                    return None
                w = getattr(part, "weight", None)
                if not _is_ready_bf16(w):
                    return None
                parts.append(w)
            return tuple(parts) if parts else None
    qw = getattr(mod, "qweight", None)
    qwt = getattr(mod, "qweight_type", None)
    if isinstance(qw, torch.Tensor) and qwt is not None:
        fallback = int(getattr(qwt, "weight_type", -1))
        shard_types = getattr(qwt, "shard_weight_type", None) or {}
        if fallback == 30 and all(int(v) == 30 for v in shard_types.values()):
            w = qw.contiguous().view(torch.bfloat16) if qw.dtype == torch.uint8 else qw
            if _is_ready_bf16(w):
                return (w,)
        return None
    w = getattr(mod, "weight", None)
    if _is_ready_bf16(w):
        return (w,)
    return None


def _get_bf16_cuda():
    try:
        from vllm_gguf_plugin import nanbeige_bf16_cuda
    except ImportError:
        return None
    return nanbeige_bf16_cuda


class NanbeigeMLP(nn.Module):
    def __init__(
        self,
        config: NanbeigeConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            input_size=config.hidden_size,
            output_sizes=[config.intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            input_size=config.intermediate_size,
            output_size=config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )
        self.act_fn = SiluAndMul()
        self._itq_mlp = None
        if (
            getattr(self.gate_up_proj, "_itq_shared_input", False)
            and hasattr(self.gate_up_proj, "yaqa_parts")
            and hasattr(self.down_proj, "yaqa_parts")
        ):
            from vllm_gguf_plugin.quantization import itq

            self._itq_mlp = itq.mlp_parts(
                self.gate_up_proj.yaqa_parts, self.down_proj.yaqa_parts
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rows = x.shape[0] if x.ndim == 2 else x.numel() // x.shape[-1]
        if self._itq_mlp is not None:
            from vllm_gguf_plugin.quantization import itq

            dev_idx = (
                x.device.index
                if x.device.index is not None
                else torch.cuda.current_device()
            )
            if 0 < rows <= itq.max_gemv_rows(dev_idx):
                return itq.forward_mlp(self._itq_mlp[0], self._itq_mlp[1], x)
        if rows > 0 and x.dtype == torch.bfloat16 and x.is_cuda:
            gu_parts = _bf16_parts(self.gate_up_proj)
            dn_parts = _bf16_parts(self.down_proj)
            if gu_parts is not None and dn_parts is not None and len(dn_parts) == 1:
                w_gate = w_up = None
                if len(gu_parts) == 2 and gu_parts[0].shape == gu_parts[1].shape:
                    w_gate, w_up = gu_parts
                elif len(gu_parts) == 1 and (gu_parts[0].shape[0] & 1) == 0:
                    half = gu_parts[0].shape[0] // 2
                    w_gate, w_up = gu_parts[0][:half], gu_parts[0][half:]
                if w_gate is not None:
                    w_dn = dn_parts[0]
                    if rows <= 8:
                        nb_cuda = _get_bf16_cuda()
                        if nb_cuda is not None and nb_cuda.available(x.device):
                            h = nb_cuda.bf16_gate_up_silu_split(x, w_gate, w_up)
                            out = nb_cuda.bf16_gemv(h, w_dn)
                            if self.down_proj.reduce_results and self.down_proj.tp_size > 1:
                                out = tensor_model_parallel_all_reduce(out)
                            return out
                    elif len(gu_parts) == 2:
                        # Avoid materializing a concatenated [M, 2*I] buffer in compact prefill/batching.
                        g = torch.matmul(x, w_gate.T)
                        u = torch.matmul(x, w_up.T)
                        F.silu(g, inplace=True)
                        g.mul_(u)
                        out = torch.matmul(g, w_dn.T)
                        if self.down_proj.reduce_results and self.down_proj.tp_size > 1:
                            out = tensor_model_parallel_all_reduce(out)
                        return out
        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


class NanbeigeAttention(nn.Module):
    def __init__(
        self,
        config: NanbeigeConfig,
        layer_idx: int,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        model_prefix: str = "model",
        rope_cache_max_position: int | None = None,
    ) -> None:
        super().__init__()
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = config.num_key_value_heads
        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0
        else:
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5

        self.qkv_proj = QKVParallelLinear(
            hidden_size=config.hidden_size,
            head_size=self.head_dim,
            total_num_heads=self.total_num_heads,
            total_num_kv_heads=self.total_num_kv_heads,
            bias=config.attention_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            input_size=self.total_num_heads * self.head_dim,
            output_size=config.hidden_size,
            bias=config.attention_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        rope_params = dict(
            config.rope_parameters
            or {"rope_type": "default", "rope_theta": config.rope_theta}
        )
        max_position = config.max_position_embeddings
        if (
            rope_cache_max_position is not None
            and 0 < rope_cache_max_position < max_position
            and rope_params.get("rope_type", "default") == "default"
        ):
            max_position = rope_cache_max_position
        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=max_position,
            is_neox_style=bool(getattr(config, "rope_is_neox_style", False)),
            rope_parameters=rope_params,
        )

        n_phys = config.num_physical_layers
        self.loop_attns = nn.ModuleList(
            [
                Attention(
                    self.num_heads,
                    self.head_dim,
                    self.scaling,
                    num_kv_heads=self.num_kv_heads,
                    cache_config=cache_config,
                    quant_config=quant_config,
                    prefix=f"{model_prefix}.layers.{loop_idx * n_phys + layer_idx}.self_attn.attn",
                )
                for loop_idx in range(config.num_loops)
            ]
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        loop_idx: int = 0,
    ) -> torch.Tensor:
        rows = (
            hidden_states.shape[0]
            if hidden_states.ndim == 2
            else hidden_states.numel() // hidden_states.shape[-1]
        )
        if rows > 0 and hidden_states.dtype == torch.bfloat16 and hidden_states.is_cuda:
            qkv_parts = _bf16_parts(self.qkv_proj)
            o_parts = _bf16_parts(self.o_proj)
            if qkv_parts is not None and o_parts is not None and len(o_parts) == 1:
                w_q = w_k = w_v = None
                if (
                    len(qkv_parts) == 3
                    and qkv_parts[0].shape[0] == self.q_size
                    and qkv_parts[1].shape[0] == self.kv_size
                    and qkv_parts[2].shape[0] == self.kv_size
                ):
                    w_q, w_k, w_v = qkv_parts
                elif (
                    len(qkv_parts) == 1
                    and qkv_parts[0].shape[0] == self.q_size + 2 * self.kv_size
                ):
                    w0 = qkv_parts[0]
                    w_q = w0[: self.q_size]
                    w_k = w0[self.q_size : self.q_size + self.kv_size]
                    w_v = w0[self.q_size + self.kv_size :]
                if w_q is not None:
                    w_o = o_parts[0]
                    if rows <= 8:
                        nb_cuda = _get_bf16_cuda()
                        if nb_cuda is not None and nb_cuda.available(hidden_states.device):
                            q, k, v = nb_cuda.bf16_qkv_split(hidden_states, w_q, w_k, w_v)
                            q, k = self.rotary_emb(positions, q, k)
                            attn_output = self.loop_attns[loop_idx](q, k, v)
                            output = nb_cuda.bf16_gemv(attn_output, w_o)
                            if self.o_proj.reduce_results and self.o_proj.tp_size > 1:
                                output = tensor_model_parallel_all_reduce(output)
                            return output
                    elif len(qkv_parts) == 3:
                        # Avoid concatenating then immediately splitting QKV in compact prefill/batching.
                        q = torch.matmul(hidden_states, w_q.T)
                        k = torch.matmul(hidden_states, w_k.T)
                        v = torch.matmul(hidden_states, w_v.T)
                        q, k = self.rotary_emb(positions, q, k)
                        attn_output = self.loop_attns[loop_idx](q, k, v)
                        output = torch.matmul(attn_output, w_o.T)
                        if self.o_proj.reduce_results and self.o_proj.tp_size > 1:
                            output = tensor_model_parallel_all_reduce(output)
                        return output
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self.rotary_emb(positions, q, k)
        attn_output = self.loop_attns[loop_idx](q, k, v)
        output, _ = self.o_proj(attn_output)
        return output


class NanbeigeDecoderLayer(nn.Module):
    def __init__(
        self,
        config: NanbeigeConfig,
        layer_idx: int,
        model_config: ModelConfig | None = None,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        model_prefix: str = "model",
        rope_cache_max_position: int | None = None,
    ) -> None:
        super().__init__()
        del model_config
        self.layer_idx = layer_idx
        self.self_attn = NanbeigeAttention(
            config=config,
            layer_idx=layer_idx,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
            model_prefix=model_prefix,
            rope_cache_max_position=rope_cache_max_position,
        )
        self.mlp = NanbeigeMLP(
            config=config,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        loop_idx: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions, hidden_states, loop_idx=loop_idx)
        hidden_states, residual = self.post_attention_layernorm(
            hidden_states, residual
        )
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


@support_torch_compile
class NanbeigeModel(nn.Module):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_stacked={
            ".q_proj": (".qkv_proj", "q"),
            ".k_proj": (".qkv_proj", "k"),
            ".v_proj": (".qkv_proj", "v"),
            ".gate_proj": (".gate_up_proj", 0),
            ".up_proj": (".gate_up_proj", 1),
        },
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        if get_pp_group().world_size > 1:
            raise ValueError(
                "Nanbeige looped transformer does not support pipeline parallelism; "
                "use tensor parallelism (--tensor-parallel-size) instead."
            )
        config: NanbeigeConfig = vllm_config.model_config.hf_config
        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.vocab_size = config.vocab_size
        self.num_loops = config.num_loops
        self.skip_loop_final_norm = config.skip_loop_final_norm

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            org_num_embeddings=config.vocab_size,
            quant_config=quant_config,
            prefix=f"{prefix}.embed_tokens",
        )
        rope_max_pos = (
            model_config.max_model_len
            if vllm_config.speculative_config is None
            else None
        )
        self.layers = nn.ModuleList(
            [
                NanbeigeDecoderLayer(
                    config=config,
                    layer_idx=layer_idx,
                    model_config=model_config,
                    cache_config=cache_config,
                    quant_config=quant_config,
                    prefix=f"{prefix}.layers.{layer_idx}",
                    model_prefix=prefix or "model",
                    rope_cache_max_position=rope_max_pos,
                )
                for layer_idx in range(config.num_physical_layers)
            ]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        del intermediate_tensors
        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            hidden_states = self.embed_input_ids(input_ids)
        residual: torch.Tensor | None = None

        for loop_idx in range(self.num_loops):
            for layer in self.layers:
                hidden_states, residual = layer(
                    positions, hidden_states, residual, loop_idx=loop_idx
                )
            if not self.skip_loop_final_norm:
                hidden_states, _ = self.norm(hidden_states, residual)
                residual = None

        if self.skip_loop_final_norm:
            hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)


class NanbeigeForCausalLM(nn.Module, SupportsQuant):
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }
    hf_to_vllm_mapper = NanbeigeModel.hf_to_vllm_mapper
    embedding_modules = {
        "embed_tokens": "input_embeddings",
        "lm_head": "output_embeddings",
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: NanbeigeConfig = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.model = NanbeigeModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        if config.tie_word_embeddings:
            self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        rows = (
            hidden_states.shape[0]
            if hidden_states.ndim == 2
            else hidden_states.numel() // hidden_states.shape[-1]
        )
        if (
            0 < rows <= 8
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.is_cuda
            and self.logits_processor.scale == 1.0
            and self.logits_processor.soft_cap is None
        ):
            lm_parts = _bf16_parts(self.lm_head)
            if lm_parts is not None and len(lm_parts) == 1:
                nb_cuda = _get_bf16_cuda()
                if nb_cuda is not None and nb_cuda.available(hidden_states.device):
                    logits = nb_cuda.bf16_gemv(hidden_states, lm_parts[0])
                    if self.lm_head.tp_size > 1:
                        logits = (
                            tensor_model_parallel_all_gather(logits)
                            if self.logits_processor.use_all_gather
                            else tensor_model_parallel_gather(logits)
                        )
                    if logits is not None:
                        logits = logits[..., : self.config.vocab_size]
                    return logits
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_prefixes=(
                ["lm_head."] if self.config.tie_word_embeddings else None
            ),
        )
        return loader.load_weights(weights)
