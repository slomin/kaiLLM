# Inkling KV cache modes

Inkling 2 Mini runs its loop layers (6 to 17) three times for every token. By
default, each pass keeps its own KV cache, as the model was trained. kaiLLM can
also share a loop layer's KV cache between its passes. This halves the memory
that grows with the context, but it changes the model's outputs.

> **Experimental.** `last_loop` and `global_only` are approximations of the
> trained model. The results below come from a preliminary evaluation on one
> benchmark. Keep the default `per_loop` unless you need the memory.

## Modes

| Mode | Loop layers whose passes share one KV cache | KV caches | Growth per context token, BF16 / FP8 KV |
|---|---|---|---|
| `per_loop` (default) | none | 48 | 32 KiB / 16 KiB |
| `last_loop` | all 12 loop layers | 24 | 16 KiB / 8 KiB |
| `global_only` | the two global-attention loop layers, 11 and 17 | 44 | 16 KiB / 8 KiB |

- `per_loop`: every pass over a loop layer writes and reads its own keys and
  values.
- `last_loop`: the semantics of
  [transformers PR #51161](https://github.com/huggingface/transformers/pull/51161).
  Only the last pass writes the shared KV cache. The earlier passes attend to
  the cached past, as the last pass of earlier steps left it, plus their own
  keys and values for the current tokens.
- `global_only`: the same sharing, but only in the two global-attention loop
  layers. The sliding-window loop layers keep a KV cache per pass.

Growth per context token counts the full-attention layers. Sliding-window
layers use a fixed amount of memory per sequence. Short-convolution states
stay per pass in every mode.

A prompt processed in a single prefill chunk gives the same logits in all
three modes. Decoding and chunked prefill differ: there, the earlier passes of
a shared layer read the keys and values that its last pass wrote, not their
own.

## Enable a mode

```bash
kaillm serve /path/to/Inkling.gguf --inkling-kv-mode global_only
```

The flag accepts `per_loop`, `last_loop`, and `global_only`, and applies only to
Inkling 2 GGUFs. You can also set `KAILLM_INKLING_KV_MODE=global_only` in the
environment. When you start vLLM directly, pass
`--hf-overrides '{"recurrent_kv_cache_mode": "global_only"}'` instead.

`last_loop` and `global_only` need prefix caching off. `kaillm serve` already
turns it off. With vLLM directly, add `--no-enable-prefix-caching`.

To compare KV capacity per mode for a given KV budget, run
`tests/inkling_kv_capacity.py` on CPU. It uses vLLM's KV planner without
loading weights.

## Preliminary results

Setup: BF16 weights, GPQA Diamond, high thinking, temperature 1.0, and a
262,144-token context. A broken answer is an output that degenerated into
repetition or incoherent text, or reached the length limit without a final
answer.

| Mode | KV cache | Answers | Accuracy | Broken answers | Mean answer length vs `per_loop` |
|---|---|---|---|---|---|
| `per_loop` | — | 396 (198 questions × 2) | 86.4 % | — | — |
| `global_only` | FP8 | 396 (198 questions × 2) | 87.6 % | 0 of 396 | +68 % |
| `global_only` | BF16 | 396 (198 questions × 2) | 88.1 % | 1 of 396 | +48 % |
| `last_loop` | FP8 | 60 | — | 27 of 60 | — |
| `last_loop` | BF16 | 60 | — | 24 of 60 | — |

Teacher-forced replay of answers, KL divergence of the next-token
distribution against `per_loop`: 0.249 for `last_loop`, 0.060 for
`global_only`.

What this means:

- `last_loop` is not usable for long reasoning. It broke 40 to 45 % of the
  answers.
- `global_only` kept GPQA Diamond accuracy in this run, but it changes the
  model's behavior: its answers are much longer, and its next-token
  distributions drift from the trained model. A single benchmark cannot show
  that it is safe for other tasks. Measure it on your own workload before
  relying on it.
