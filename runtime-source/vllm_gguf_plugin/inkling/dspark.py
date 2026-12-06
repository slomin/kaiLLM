# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 block-drafter feature fusion and recurrent token head."""

import torch
from torch import nn
from torch.nn import functional as F


class ContextMix(nn.Module):
    """A separate trained mixture of target features for each drafter layer and the Markov head."""

    def __init__(self, taps, hidden_size, eps):
        super().__init__()
        self.mix = nn.Parameter(torch.empty(taps))
        self.norm = nn.Parameter(torch.empty(hidden_size))
        self.eps = eps

    def forward(self, features):
        # The converted GGUF stores the softmax of the learned mixture weights.
        x = torch.einsum('...kh,k->...h', features, self.mix.to(features.dtype))
        return F.rms_norm(x.float(), (x.shape[-1],), self.norm.float(), self.eps).to(features.dtype)


class InklingMarkovHead(nn.Module):
    def __init__(self, hidden_size, rank, vocab_size, *, folded, softcap):
        super().__init__()
        self.hidden_size = hidden_size
        self.rank = rank
        self.token = nn.Embedding(vocab_size, rank)
        self.joint = nn.Linear(2 * (hidden_size + rank), 3 * rank)
        self.output = nn.Linear(rank, vocab_size if folded else hidden_size)
        self.folded = folded
        self.softcap = softcap
        self.joint_dyn: nn.Linear | None = None
        self.joint_h: nn.Linear | None = None
        self.joint_ctx: nn.Linear | None = None

    @torch.no_grad()
    def split_joint_exact(self) -> None:
        """Algebraically split joint([state, token, h, ctx]) into dyn([state, token]) + batched static(h, ctx)."""
        if self.joint_dyn is not None or not isinstance(self.joint, nn.Linear):
            return
        w = self.joint.weight.detach()  # [3r, 2r + 2H]
        b = self.joint.bias.detach() if self.joint.bias is not None else None
        r, h = self.rank, self.hidden_size
        if w.shape[1] != 2 * (r + h):
            return
        dev, dt = w.device, w.dtype
        self.joint_dyn = nn.Linear(2 * r, 3 * r, bias=False, device=dev, dtype=dt)
        self.joint_dyn.weight.copy_(w[:, : 2 * r])
        self.joint_h = nn.Linear(h, 3 * r, bias=False, device=dev, dtype=dt)
        self.joint_h.weight.copy_(w[:, 2 * r : 2 * r + h])
        self.joint_ctx = nn.Linear(h, 3 * r, bias=(b is not None), device=dev, dtype=dt)
        self.joint_ctx.weight.copy_(w[:, 2 * r + h :])
        if b is not None:
            self.joint_ctx.bias.copy_(b)
        self.joint = None

    def precompute_static(self, draft_hidden_3d: torch.Tensor, anchor_context: torch.Tensor) -> torch.Tensor:
        """Batch-compute static joint projection for all K draft steps once: [B, steps, 3*rank] f32."""
        B, steps, H = draft_hidden_3d.shape
        dt = self.joint_h.weight.dtype
        h_proj = self.joint_h(draft_hidden_3d.reshape(B * steps, H).to(dt)).reshape(B, steps, -1).float()
        ctx_proj = self.joint_ctx(anchor_context.to(dt)).float().unsqueeze(1)
        return h_proj + ctx_proj

    def step_with_static(self, previous_id, state, static_i):
        """Advance recurrent head using precomputed static_i [B, 3*rank] (7x smaller L2-resident GEMV)."""
        out_dt = self.output.dtype if hasattr(self.output, 'dtype') else self.output.weight.dtype
        if (state.is_cuda and self.rank == 256
                and self.joint_dyn.weight.dtype in (torch.bfloat16, torch.float16)
                and self.token.weight.dtype == self.joint_dyn.weight.dtype
                and out_dt == self.joint_dyn.weight.dtype):
            from . import blackwell, glue_cuda
            if blackwell.enabled(state):
                state, readout = glue_cuda.markov_gru_step_256(
                    previous_id, self.token.weight, state, self.joint_dyn.weight, static_i
                )
                return state, self.output(readout)
        token = self.token(previous_id)
        dt = self.joint_dyn.weight.dtype
        dyn = torch.cat((state.to(dt), token.to(dt)), dim=-1)
        gate, candidate, readout = (self.joint_dyn(dyn).float() + static_i).chunk(3, dim=-1)
        candidate = candidate.tanh()
        state = candidate + gate.sigmoid() * (state.float() - candidate)
        adjustment = self.output(readout.tanh().to(out_dt))
        return state, adjustment

    def step(self, previous_id, state, draft_hidden, anchor_context):
        """Advance the recurrent head using the token actually drawn at the preceding position."""
        if self.joint_dyn is not None:
            dt = self.joint_h.weight.dtype
            static_i = self.joint_h(draft_hidden.to(dt)).float() + self.joint_ctx(anchor_context.to(dt)).float()
            return self.step_with_static(previous_id, state, static_i)
        token = self.token(previous_id)
        joined = torch.cat((state, token, draft_hidden, anchor_context), dim=-1)
        j_dt = self.joint.dtype if hasattr(self.joint, 'dtype') else self.joint.weight.dtype
        gate, candidate, readout = self.joint(joined.to(j_dt)).float().chunk(3, dim=-1)
        candidate = candidate.tanh()
        state = candidate + gate.sigmoid() * (state.float() - candidate)
        out_dt = self.output.dtype if hasattr(self.output, 'dtype') else self.output.weight.dtype
        adjustment = self.output(readout.tanh().to(out_dt))
        return state, adjustment

    def logits(self, hidden, adjustment, project):
        """The folded GGUF adds a vocabulary bias. Native weights add a hidden-space correction."""
        if self.folded:
            logits = project(hidden)[..., :adjustment.shape[-1]].float() + adjustment.float()
        else:
            logits = project((hidden.float() + adjustment.float()).to(hidden.dtype)).float()
        if self.softcap:
            logits = self.softcap * (logits / self.softcap).tanh()
        return logits
