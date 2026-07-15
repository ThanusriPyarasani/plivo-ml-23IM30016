"""Improved GPT in plain PyTorch.

Architecture improvements over baseline:
  - RoPE positional encoding    : zero extra params, better than learned PE
  - RMSNorm                     : faster and simpler than LayerNorm
  - SwiGLU feed-forward         : strictly better activation at same param budget
  - Weight tying tok_emb==head  : saves vocab*n_embd params
  - GPT-2 scaled init           : residual projections scaled by 1/sqrt(2*n_layer)
  - No positional embedding     : RoPE replaces it (saves block_size*n_embd params)

Default config: vocab=512, n_embd=160, n_layer=6, n_head=4, block=256  ~1.99M params.
Compatible with evaluate.py: model, config, steps all saved in checkpoint.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────

class Config:
    vocab_size  = 512   # set dynamically from tokenizer; BPE=512, byte=256
    block_size  = 256   # context window in tokens
    n_layer     = 6     # number of transformer blocks
    n_head      = 4     # attention heads  (head_dim = n_embd // n_head = 40)
    n_embd      = 160   # embedding / hidden dimension
    dropout     = 0.0   # no dropout (model is small; regularise via WD instead)
    tie_weights = True  # share tok_emb weights with output head


# ──────────────────────────────────────────────────────────────────────────────
# RMSNorm
# ──────────────────────────────────────────────────────────────────────────────

class RMSNorm(nn.Module):
    """Root Mean Square Normalisation — no mean subtraction, no bias.

    Faster and simpler than LayerNorm; empirically equivalent quality.
    """

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # x: (..., dim)
        norm = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


# ──────────────────────────────────────────────────────────────────────────────
# Rotary Positional Embedding (RoPE) — parameter-free position encoding
# ──────────────────────────────────────────────────────────────────────────────

def _rope_freqs(seq_len, head_dim, device, base=10000.0):
    """Compute cos/sin rotation frequencies for RoPE.

    Returns (cos, sin) each of shape (seq_len, head_dim // 2).
    """
    assert head_dim % 2 == 0
    half = head_dim // 2
    theta = 1.0 / (
        base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    )                                                     # (half,)
    pos = torch.arange(seq_len, device=device).float()   # (seq_len,)
    freqs = torch.outer(pos, theta)                       # (seq_len, half)
    return freqs.cos(), freqs.sin()


def _apply_rope(x, cos, sin):
    """Rotate query or key tensor with RoPE.

    x   : (B, n_head, T, head_dim)
    cos : (T, head_dim // 2)
    sin : (T, head_dim // 2)
    """
    B, H, T, D = x.shape
    x1 = x[..., : D // 2]
    x2 = x[..., D // 2 :]
    # Broadcast (T, D//2) -> (1, 1, T, D//2)
    c = cos[:T].unsqueeze(0).unsqueeze(0)
    s = sin[:T].unsqueeze(0).unsqueeze(0)
    # Standard complex rotation: (x1 + i*x2) * e^{i*theta}
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


# ──────────────────────────────────────────────────────────────────────────────
# SwiGLU Feed-Forward Network
# ──────────────────────────────────────────────────────────────────────────────

def _swiglu_hidden(n_embd, multiple_of=64):
    """Compute SwiGLU hidden dim as 8/3 * n_embd rounded up to multiple_of."""
    raw = int(8 * n_embd / 3)
    return ((raw + multiple_of - 1) // multiple_of) * multiple_of


class SwiGLU(nn.Module):
    """SwiGLU(x) = down(silu(gate(x)) * up(x)).

    Hidden dim = _swiglu_hidden(n_embd) ≈ 8/3 * n_embd  (rounded to 64).
    Params: 3 * n_embd * hidden_dim  (gate, up, down — no biases).
    """

    def __init__(self, n_embd, dropout=0.0):
        super().__init__()
        h = _swiglu_hidden(n_embd)
        self.gate = nn.Linear(n_embd, h, bias=False)
        self.up   = nn.Linear(n_embd, h, bias=False)
        self.down = nn.Linear(h, n_embd, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.down(F.silu(self.gate(x)) * self.up(x)))


# ──────────────────────────────────────────────────────────────────────────────
# Self-Attention with RoPE
# ──────────────────────────────────────────────────────────────────────────────

class SelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0, (
            f"n_embd ({cfg.n_embd}) must be divisible by n_head ({cfg.n_head})"
        )
        self.n_head   = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        # Fused QKV projection — no bias (modern LLM convention)
        self.qkv  = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.drop = nn.Dropout(cfg.dropout)
        # RoPE cache (rebuilt lazily when seq_len grows)
        self._rope_cos = None
        self._rope_sin = None
        self._rope_len = 0

    def _get_rope(self, T, device):
        if T > self._rope_len:
            self._rope_cos, self._rope_sin = _rope_freqs(T, self.head_dim, device)
            self._rope_len = T
        return self._rope_cos[:T], self._rope_sin[:T]

    def forward(self, x):
        B, T, C = x.shape
        H, D = self.n_head, self.head_dim

        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, H, D).transpose(1, 2)  # (B, H, T, D)
        k = k.view(B, T, H, D).transpose(1, 2)
        v = v.view(B, T, H, D).transpose(1, 2)

        # Apply rotary embeddings to queries and keys
        cos, sin = self._get_rope(T, x.device)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        # Scaled dot-product attention (causal mask built-in)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.drop(self.proj(y))


# ──────────────────────────────────────────────────────────────────────────────
# Transformer Block (Pre-Norm)
# ──────────────────────────────────────────────────────────────────────────────

class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = RMSNorm(cfg.n_embd)
        self.attn  = SelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.n_embd)
        self.mlp   = SwiGLU(cfg.n_embd, cfg.dropout)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))   # pre-norm residual attention
        x = x + self.mlp(self.norm2(x))    # pre-norm residual MLP
        return x


# ──────────────────────────────────────────────────────────────────────────────
# GPT Model
# ──────────────────────────────────────────────────────────────────────────────

class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg     = cfg
        # Token embedding — no positional embedding (RoPE handles position)
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.drop    = nn.Dropout(cfg.dropout)
        self.blocks  = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f    = RMSNorm(cfg.n_embd)
        self.head    = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        # Weight tying: output head shares the embedding matrix
        if cfg.tie_weights:
            self.head.weight = self.tok_emb.weight

        self._init_weights()

    def _init_weights(self):
        """GPT-2 style init: std=0.02 for most weights,
        residual projections scaled down by 1/sqrt(2 * n_layers)."""
        for name, p in self.named_parameters():
            if p.dim() < 2:
                # Scalars and 1-D params (norms, biases): zero-init or ones
                nn.init.zeros_(p)
            elif "proj" in name or "down" in name:
                # Residual stream projections: smaller std for stability
                std = 0.02 / math.sqrt(2 * self.cfg.n_layer)
                nn.init.normal_(p, mean=0.0, std=std)
            else:
                nn.init.normal_(p, mean=0.0, std=0.02)
        # Re-initialise norm scales to 1 (zeroed above)
        for m in self.modules():
            if isinstance(m, RMSNorm):
                nn.init.ones_(m.weight)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.drop(self.tok_emb(idx))    # (B, T, n_embd)
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.ln_f(x))    # (B, T, vocab_size)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.reshape(-1),
            )
        return logits, loss

    def n_params(self):
        """Total parameters (shared weights counted once)."""
        return sum(p.numel() for p in self.parameters())
