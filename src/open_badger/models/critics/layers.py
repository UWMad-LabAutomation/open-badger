"""Transformer layers of the latent critics."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class Attention(nn.Module):
    """Multi-head attention with an optional key mask, used for both self- and cross-attention."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        if width % heads:
            raise ValueError("predictive.width must be divisible by predictive.heads.")
        self.heads = heads
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width, bias=False)
        self.v = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def forward(
        self, x: torch.Tensor, context: torch.Tensor, keep: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Attend from ``x`` to ``context``; ``keep`` marks the keys that may be attended to."""
        batch, queries, width = x.shape

        def split(t: torch.Tensor) -> torch.Tensor:
            return t.view(t.shape[0], t.shape[1], self.heads, -1).transpose(1, 2)

        mask = None if keep is None else keep[:, None, None, :]
        out = F.scaled_dot_product_attention(
            split(self.q(x)), split(self.k(context)), split(self.v(context)), attn_mask=mask
        )
        return self.out(out.transpose(1, 2).reshape(batch, queries, width))


class SwiGLU(nn.Module):
    """Gated feed-forward layer ``down(silu(gate(x)) * up(x))``."""

    def __init__(self, width: int, hidden: int) -> None:
        super().__init__()
        self.gate = nn.Linear(width, hidden, bias=False)
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the gated feed-forward layer."""
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    """Self-attention over the latent tokens, cross-attention to the visual tokens, SwiGLU."""

    def __init__(self, width: int, heads: int, ffn_dim: int, dropout: float) -> None:
        super().__init__()
        self.self_norm = nn.RMSNorm(width)
        self.self_attn = Attention(width, heads)
        self.cross_norm = nn.RMSNorm(width)
        self.context_norm = nn.RMSNorm(width)
        self.cross_attn = Attention(width, heads)
        self.ffn_norm = nn.RMSNorm(width)
        self.ffn = SwiGLU(width, ffn_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, visual: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        """Self-attention, cross-attention to the visual tokens and feed-forward, each pre-normalized and residual."""
        h = self.self_norm(x)
        x = x + self.dropout(self.self_attn(h, h, keep))
        x = x + self.dropout(self.cross_attn(self.cross_norm(x), self.context_norm(visual)))
        return x + self.dropout(self.ffn(self.ffn_norm(x)))


def parameter_table(*shape: int) -> nn.Parameter:
    """Learned parameter of ``shape`` initialized from N(0, 0.02^2)."""
    return nn.Parameter(torch.randn(*shape) * 0.02)
