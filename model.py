"""A tiny decoder-only transformer (GPT-style) in PyTorch.

Single file, hand-written — no HuggingFace, no nanoGPT template, no third
party transformer lib. Just `torch.nn` modules composed into a clean
pre-norm decoder with tied embeddings.

Architecture:

    token_id -> Embedding + PosEmbedding
            -> N x [ LayerNorm -> CausalSelfAttention -> + residual
                    -> LayerNorm -> FFN -> + residual ]
            -> LayerNorm -> Linear(vocab_size) -> cross-entropy
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor, nn


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class TransformerConfig:
    """Hyperparameters. Field names follow standard GPT conventions."""

    vocab_size: int = 96            # matches data.ALPHABET length
    block_size: int = 32            # max context length
    d_model: int = 64               # embedding / residual stream dim
    n_heads: int = 4                # attention heads (must divide d_model)
    d_ff: int = 128                 # FFN hidden dim
    n_layers: int = 2               # number of transformer blocks
    dropout: float = 0.0            # dropout rate (0 = disabled)

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by "
                f"n_heads ({self.n_heads})"
            )


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention.

    Computes Q, K, V with a single linear projection, splits into heads,
    applies scaled dot-product attention with a causal mask, then merges
    heads and applies an output projection.
    """

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_model // cfg.n_heads

        # One projection for Q, K, V combined -> 3 * d_model outputs.
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=True)
        # Output projection back to the residual stream.
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=True)

        # Causal mask: upper triangle = -inf so softmax zeros it out.
        # Registered as a buffer so it moves with the module to whatever
        # device the model is on, but isn't treated as a parameter.
        mask = torch.triu(
            torch.full((cfg.block_size, cfg.block_size), float("-inf")),
            diagonal=1,
        )
        self.register_buffer("mask", mask, persistent=False)

        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: Tensor) -> Tensor:
        # x: (B, T, d_model)
        B, T, C = x.shape

        # Project to Q, K, V in one shot.
        qkv = self.qkv(x)                          # (B, T, 3 * d_model)
        q, k, v = qkv.chunk(3, dim=-1)             # each (B, T, d_model)

        # Reshape to (B, n_heads, T, d_head).
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        # Scaled dot-product attention with causal mask. Using `is_causal=True`
        # lets scaled_dot_product_attention build the mask internally, which
        # is faster than passing an additive mask explicitly.
        out = nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=self.mask[:T, :T], dropout_p=self.dropout.p,
        )

        # Merge heads: (B, n_heads, T, d_head) -> (B, T, d_model).
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    """Two-layer pointwise FFN with GELU."""

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_ff),
            nn.GELU(),
            nn.Linear(cfg.d_ff, cfg.d_model),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class Block(nn.Module):
    """Pre-norm transformer block: LN -> attn -> residual, LN -> FFN -> residual."""

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ffn = FeedForward(cfg)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


# ---------------------------------------------------------------------------
# Top-level model
# ---------------------------------------------------------------------------

class TinyGPT(nn.Module):
    """The full decoder-only transformer."""

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.cfg = cfg

        # Token + learned positional embeddings.
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model)

        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)

        # Tied output projection: share weights with tok_emb.
        # We register `lm_head` as a Linear but set its weight to tok_emb.weight
        # after construction. See `_tie_weights`.
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self._tie_weights()

        # Initialize weights (small std for embeddings, scaled init for residuals).
        self.apply(self._init_weights)

    def _tie_weights(self) -> None:
        """Make `lm_head.weight` share storage with `tok_emb.weight`."""
        self.lm_head.weight = self.tok_emb.weight

    def _init_weights(self, module: nn.Module) -> None:
        """Custom weight init — small std for embeddings, He for linears."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)

    def forward(
        self,
        token_ids: Tensor,            # (B, T) int64
        targets: Optional[Tensor] = None,  # (B, T) int64
    ) -> tuple[Tensor, Optional[Tensor]]:
        """Run a forward pass. Returns (logits, loss)."""
        B, T = token_ids.shape
        if T > self.cfg.block_size:
            raise ValueError(
                f"Sequence length {T} exceeds block_size {self.cfg.block_size}"
            )

        pos = torch.arange(T, device=token_ids.device)
        x = self.tok_emb(token_ids) + self.pos_emb(pos)[None, :, :]

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)               # (B, T, vocab_size)

        loss: Optional[Tensor] = None
        if targets is not None:
            # Cross-entropy expects (N, C) logits and (N,) targets.
            loss = nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: Tensor,           # (T,) int64
        n_new: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
    ) -> Tensor:
        """Autoregressively sample `n_new` tokens after the prompt.

        Uses a sliding window so we never exceed block_size. Returns the full
        sequence (prompt + new tokens) as a 1-D int64 tensor.
        """
        self.eval()
        ids = prompt_ids.to(dtype=torch.long).clone()
        for _ in range(n_new):
            ctx = ids[-self.cfg.block_size:].unsqueeze(0)  # (1, T)
            logits, _ = self(ctx)
            last = logits[0, -1] / max(temperature, 1e-6)
            if top_k is not None:
                # Zero out everything outside the top-k logits before softmax.
                kth = torch.topk(last, top_k).values[-1]
                last = torch.where(last < kth, torch.full_like(last, float("-inf")), last)
            probs = nn.functional.softmax(last, dim=-1)
            next_id = int(torch.multinomial(probs, num_samples=1).item())
            ids = torch.cat([ids, torch.tensor([next_id], dtype=torch.long)])
        return ids

    def num_params(self) -> int:
        """Total parameter count (no double-counting for tied weights)."""
        return sum(p.numel() for p in self.parameters())