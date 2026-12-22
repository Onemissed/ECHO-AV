"""ECHO-AV temporal adapters on frozen ImageBind feature sequences."""
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .jso import JSO


class Evidence(NamedTuple):
    z: torch.Tensor      # [B,T,C] fused foreground scores
    g: torch.Tensor      # [B,T] same-second agreement
    valid: torch.Tensor  # [B,T]
    sa: torch.Tensor     # [B,T,C] signed audio-text similarities
    sv: torch.Tensor     # [B,T,C] signed visual-text similarities
    a: torch.Tensor      # [B,T,D] normalized audio embeddings
    v: torch.Tensor      # [B,T,D] normalized visual embeddings


class GatedTemporalBlock(nn.Module):
    """Pre-norm attention and MLP. Both residual gates start at zero."""

    def __init__(self, d_model=1024, n_heads=8, d_ff=2048, dropout=0.1):
        super().__init__()
        self.norm_attn = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout,
                                          batch_first=True)
        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_ff, d_model),
        )
        self.gate_attn = nn.Parameter(torch.zeros(1))
        self.gate_ffn = nn.Parameter(torch.zeros(1))

    @staticmethod
    def _match_scale(branch, x):
        # Match residual norms so the zero-initialized gates control the perturbation.
        return branch * (x.norm(dim=-1, keepdim=True) /
                         branch.norm(dim=-1, keepdim=True).clamp(min=1e-6))

    def forward(self, x, valid=None):
        h = self.norm_attn(x)
        padding = None if valid is None else ~valid
        h = self.attn(h, h, h, need_weights=False, key_padding_mask=padding)[0]
        x = x + self.gate_attn.tanh() * self._match_scale(h, x)
        return x + self.gate_ffn.tanh() * self._match_scale(self.ffn(self.norm_ffn(x)), x)


class EchoAV(nn.Module):
    def __init__(self, dataset, dim=1024):
        super().__init__()
        self.audio = GatedTemporalBlock(dim)
        self.vision = GatedTemporalBlock(dim)
        self.jso = JSO(dataset)

    def encode(self, audio, vision, valid=None):
        def adapt(x, block):
            if valid is not None:
                x = x.masked_fill(~valid.unsqueeze(-1), 0)
            original = F.normalize(x.float(), dim=-1)
            return F.normalize(block(original, valid), dim=-1), original

        a, a0 = adapt(audio, self.audio)
        v, v0 = adapt(vision, self.vision)
        return a, v, a0, v0

    def forward(self, audio, vision, text, valid=None, *, labels=None):
        """With labels return the JSO loss. Otherwise return evidence for decoding."""
        a, v, a0, v0 = self.encode(audio, vision, valid)
        a1, v1 = F.normalize(a, dim=-1), F.normalize(v, dim=-1)
        sa = a1 @ F.normalize(text[0], dim=-1).T
        sv = v1 @ F.normalize(text[1], dim=-1).T
        # Geometric fusion and same-second agreement (eq:fusion).
        z = sa.clamp_min(1e-8).pow(0.2) * sv.clamp_min(1e-8).pow(0.8)
        g = F.cosine_similarity(a, v, dim=-1)
        mask = torch.ones_like(g, dtype=torch.bool) if valid is None else valid
        if labels is None:
            return Evidence(z, g, mask, sa, sv, a1, v1)

        anchor = sum(((1 - F.cosine_similarity(x, x0, dim=-1)) * mask).sum() / mask.sum()
                     for x, x0 in ((a, a0), (v, v0)))
        category, active = labels
        return self.jso(z, g, mask, category.long(), active.float(), anchor)
