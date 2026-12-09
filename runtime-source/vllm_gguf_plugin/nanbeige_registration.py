# SPDX-License-Identifier: Apache-2.0
"""Register NanbeigeConfig and NanbeigeForCausalLM with transformers and vLLM."""


def register_nanbeige() -> bool:
    from transformers import AutoConfig
    from vllm.model_executor.models import ModelRegistry

    try:
        from vllm.transformers_utils.configs.nanbeige import NanbeigeConfig
    except ModuleNotFoundError as error:
        if error.name != "vllm.transformers_utils.configs.nanbeige":
            raise
        return False

    AutoConfig.register("nanbeige", NanbeigeConfig, exist_ok=True)
    # Override any stock vLLM Transformers-backend fallback for NanbeigeForCausalLM
    # with kaiLLM's native Looped Transformer implementation.
    ModelRegistry.register_model(
        "NanbeigeForCausalLM",
        "vllm.model_executor.models.nanbeige:NanbeigeForCausalLM",
    )
    return True
