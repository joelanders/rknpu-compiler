"""Rotary Position Embedding (RoPE) utilities."""

import numpy as np


def build_rope_cache(max_seq_len, head_dim, rope_theta=10000.0):
    """Pre-compute cos/sin tables for RoPE.

    Returns (cos, sin) each of shape [max_seq_len, head_dim // 2].
    """
    dim = head_dim
    freqs = 1.0 / (rope_theta ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
    t = np.arange(max_seq_len, dtype=np.float32)
    angles = np.outer(t, freqs)  # [max_seq, dim//2]
    cos = np.cos(angles).astype(np.float32)
    sin = np.sin(angles).astype(np.float32)
    return cos, sin


def apply_rope(x, cos, sin, position):
    """Apply rotary embeddings to x at given position.

    x: [n_heads, 1, head_dim] or [n_heads, seq_len, head_dim]
    Returns same shape.
    """
    d2 = x.shape[-1] // 2
    x1 = x[..., :d2]
    x2 = x[..., d2:]
    # cos/sin are [seq_len, dim//2], index by position
    if np.isscalar(position):
        c = cos[position]  # [dim//2]
        s = sin[position]
    else:
        c = cos[position]  # [seq_len, dim//2]
        s = sin[position]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)
