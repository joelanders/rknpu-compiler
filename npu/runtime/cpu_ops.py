# SPDX-License-Identifier: GPL-3.0-or-later
"""CPU fallback implementations for ops not yet mapped to NPU hardware.

Each function takes (inputs, params) where:
  - inputs: list of numpy arrays (contiguous layout, not NPU-tiled)
  - params: dict of op-specific parameters

Returns a list of numpy arrays (one per output).
"""

import numpy as np


def _cpu_softmax(inputs, params):
    """Softmax: exp(x - max) / sum(exp(x - max))."""
    x = inputs[0]
    axis = params.get('axis', -1)
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return [e / np.sum(e, axis=axis, keepdims=True)]


def _cpu_silu(inputs, params):
    """SiLU/Swish: x * sigmoid(x)."""
    x = inputs[0]
    s = 1.0 / (1.0 + np.exp(-x))
    return [x * s]


def _cpu_gelu(inputs, params):
    """GELU: x * sigmoid(1.702 * x)."""
    x = inputs[0].astype(np.float32)
    return [(x * (1.0 / (1.0 + np.exp(-1.702 * x)))).astype(np.float16)]


def _cpu_concat(inputs, params):
    """Concat tensors along axis."""
    axis = params.get('axis', -1)
    return [np.concatenate(inputs, axis=axis)]


def _cpu_rope(inputs, params):
    """RoPE fallback using rotate-half formulation."""
    x, cos, sin = inputs[0], inputs[1], inputs[2]
    d = x.shape[-1]
    if d % 2 != 0:
        raise ValueError(f"RoPE requires even last dimension, got {d}")
    half = d // 2
    x1, x2 = x[..., :half], x[..., half:]
    rot = np.concatenate([-x2, x1], axis=-1)
    return [x * cos + rot * sin]


def _apply_rotary_embedding_cache(x, position_ids, cos_cache, sin_cache):
    """Apply ORT rotary cache to x with shape [..., H*D]."""
    x = x.astype(np.float32, copy=False)
    position_ids = position_ids.astype(np.int64, copy=False)
    cos_cache = cos_cache.astype(np.float32, copy=False)
    sin_cache = sin_cache.astype(np.float32, copy=False)

    d_half = int(cos_cache.shape[-1])
    rotary_dim = d_half * 2
    x_last = int(x.shape[-1])
    if rotary_dim <= 0 or x_last < rotary_dim:
        raise ValueError(f"Invalid rotary dims: x_last={x_last}, rotary_dim={rotary_dim}")
    if x_last % rotary_dim != 0:
        raise ValueError(f"x_last={x_last} must be multiple of rotary_dim={rotary_dim}")

    groups = x_last // rotary_dim
    xg = x.reshape(*x.shape[:-1], groups, rotary_dim)
    x1 = xg[..., :d_half]
    x2 = xg[..., d_half:rotary_dim]

    pos = position_ids
    while pos.ndim < x.ndim - 1:
        pos = np.expand_dims(pos, axis=0)
    cos = cos_cache[pos]
    sin = sin_cache[pos]
    cos = np.expand_dims(cos, axis=-2)
    sin = np.expand_dims(sin, axis=-2)

    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin
    return np.concatenate([out1, out2], axis=-1).reshape(x.shape)


def _cpu_rotary_embedding(inputs, params):
    """ONNX Runtime RotaryEmbedding reference for [x, position_ids, cos_cache, sin_cache]."""
    out = _apply_rotary_embedding_cache(inputs[0], inputs[1], inputs[2], inputs[3])
    return [out]


def _cpu_rmsnorm(inputs, params):
    """RMSNorm: x / sqrt(mean(x^2) + eps) * weight."""
    x = inputs[0].astype(np.float32, copy=False)
    weight = inputs[1].astype(np.float32, copy=False)
    eps = float(params.get('eps', 1e-5))
    axis = int(params.get('axis', -1))
    mean_sq = np.mean(x * x, axis=axis, keepdims=True, dtype=np.float32)
    inv_rms = np.reciprocal(np.sqrt(mean_sq + eps, dtype=np.float32), dtype=np.float32)
    return [x * inv_rms * weight]


def _cpu_skip_rmsnorm(inputs, params):
    """SkipRMSNorm: y = rmsnorm(x + residual), optional residual output."""
    x = inputs[0].astype(np.float32, copy=False)
    residual = inputs[1].astype(np.float32, copy=False)
    weight = inputs[2].astype(np.float32, copy=False)
    eps = float(params.get('eps', 1e-5))
    axis = int(params.get('axis', -1))
    return_residual = bool(params.get('return_residual', False))

    summed = np.add(x, residual, dtype=np.float32)
    mean_sq = np.mean(summed * summed, axis=axis, keepdims=True, dtype=np.float32)
    inv_rms = np.reciprocal(np.sqrt(mean_sq + eps, dtype=np.float32), dtype=np.float32)
    normed = summed * inv_rms
    normed *= weight
    if return_residual:
        return [normed, summed]
    return [normed]


def _cpu_group_query_attention(inputs, params):
    """GroupQueryAttention reference implementation (CPU)."""
    if len(inputs) < 3:
        raise ValueError(f"group_query_attention expects at least 3 inputs, got {len(inputs)}")

    q_flat = inputs[0].astype(np.float32, copy=False)
    k_flat = inputs[1].astype(np.float32, copy=False)
    v_flat = inputs[2].astype(np.float32, copy=False)
    idx = 3

    has_rotary = bool(params.get('has_rotary', False))
    has_past_key = bool(params.get('has_past_key', False))
    has_past_value = bool(params.get('has_past_value', False))
    has_attn_mask = bool(params.get('has_attn_mask', False))
    has_seqlens_k = bool(params.get('has_seqlens_k', False))

    if has_rotary:
        position_ids = inputs[idx]
        cos_cache = inputs[idx + 1]
        sin_cache = inputs[idx + 2]
        q_flat = _apply_rotary_embedding_cache(q_flat, position_ids, cos_cache, sin_cache)
        k_flat = _apply_rotary_embedding_cache(k_flat, position_ids, cos_cache, sin_cache)
        idx += 3

    if q_flat.ndim != 3 or k_flat.ndim != 3 or v_flat.ndim != 3:
        raise ValueError("group_query_attention expects q/k/v rank-3 [B,S,H*D] tensors")

    B, S_q, q_hd = q_flat.shape
    _, S_k_new, kv_hd = k_flat.shape

    num_heads = int(params.get('num_heads', 0)) or q_hd
    kv_num_heads = int(params.get('kv_num_heads', 0)) or num_heads
    if q_hd % num_heads != 0 or kv_hd % kv_num_heads != 0:
        raise ValueError("Invalid head dimensions for GroupQueryAttention")
    head_dim = q_hd // num_heads

    q = q_flat.reshape(B, S_q, num_heads, head_dim).transpose(0, 2, 1, 3)       # [B,Hq,Sq,D]
    k_new = k_flat.reshape(B, S_k_new, kv_num_heads, head_dim).transpose(0, 2, 1, 3)  # [B,Hkv,Sk,D]
    v_new = v_flat.reshape(B, S_k_new, kv_num_heads, head_dim).transpose(0, 2, 1, 3)  # [B,Hkv,Sk,D]

    past_k = None
    past_v = None
    if has_past_key and idx < len(inputs):
        past_k = inputs[idx].astype(np.float32, copy=False) if inputs[idx].size > 0 else None
        idx += 1
    if has_past_value and idx < len(inputs):
        past_v = inputs[idx].astype(np.float32, copy=False) if inputs[idx].size > 0 else None
        idx += 1

    if past_k is not None and past_v is not None and past_k.ndim == 4 and past_v.ndim == 4:
        k_total = np.concatenate([past_k, k_new], axis=2)
        v_total = np.concatenate([past_v, v_new], axis=2)
    else:
        k_total = k_new
        v_total = v_new

    if num_heads % kv_num_heads != 0:
        raise ValueError("num_heads must be divisible by kv_num_heads")
    rep = num_heads // kv_num_heads

    # Grouped-head formulation avoids explicit np.repeat(k/v, rep, axis=1).
    # qg: [B,Hkv,rep,Sq,D], k/v_total: [B,Hkv,St,D]
    qg = q.reshape(B, kv_num_heads, rep, S_q, head_dim)
    St = k_total.shape[2]
    scale = float(params.get('scale', 1.0))
    scores = np.einsum("bgrsd,bgtd->bgrst", qg, k_total) * scale  # [B,Hkv,rep,Sq,St]

    # Optional additive attention bias/mask input.
    if has_attn_mask and idx < len(inputs) and inputs[idx].size > 0:
        mask = inputs[idx].astype(np.float32, copy=False)
        # Typical mask forms: [B,1,Sq,St], [B,1,1,St], [B,Sq,St]
        if mask.ndim == 3:
            mask = mask[:, None, None, :, :]
        elif mask.ndim == 4:
            mask = mask[:, None, :, :, :]
        try:
            scores = scores + mask
        except ValueError:
            pass
        idx += 1
    if has_seqlens_k and idx < len(inputs):
        # Present for API compatibility; currently not needed by this reference path.
        _ = inputs[idx]

    scores -= np.max(scores, axis=-1, keepdims=True)
    np.exp(scores, out=scores)
    scores /= np.sum(scores, axis=-1, keepdims=True)

    ctx = np.einsum("bgrst,bgtd->bgrsd", scores, v_total)  # [B,Hkv,rep,Sq,D]
    out = ctx.reshape(B, num_heads, S_q, head_dim).transpose(0, 2, 1, 3)
    out = out.reshape(B, S_q, num_heads * head_dim)

    results = [out]
    output_count = int(params.get('output_count', 1))
    if output_count > 1:
        results.append(k_total)
    if output_count > 2:
        results.append(v_total)
    return results


def _cpu_reducesum(inputs, params):
    """ReduceSum with ONNX-style axes/keepdims semantics."""
    x = inputs[0]
    axes = params.get('axes', [])
    keepdims = bool(params.get('keepdims', True))
    axis = tuple(int(a) for a in axes) if axes else None
    return [np.sum(x, axis=axis, keepdims=keepdims)]


def _cpu_shape(inputs, params):
    """Return tensor shape as int64 vector."""
    x = inputs[0]
    return [np.asarray(x.shape, dtype=np.int64)]


def _cpu_sub(inputs, params):
    return [inputs[0] - inputs[1]]


def _cpu_div(inputs, params):
    return [inputs[0] / inputs[1]]


def _cpu_relu(inputs, params):
    return [np.maximum(inputs[0], 0.0)]


def _cpu_tanh(inputs, params):
    return [np.tanh(inputs[0])]


def _cpu_equal(inputs, params):
    """Element-wise equality comparison."""
    return [np.equal(inputs[0], inputs[1])]


def _cpu_scatternd(inputs, params):
    """ScatterND: copy data, then scatter updates at indices."""
    data, indices, updates = inputs[0], inputs[1], inputs[2]
    output = data.copy()
    # indices shape: [..., index_depth]
    idx_depth = indices.shape[-1]
    idx_flat = indices.reshape(-1, idx_depth)
    upd_flat = updates.reshape(idx_flat.shape[0], *updates.shape[indices.ndim - 1:])
    for i in range(idx_flat.shape[0]):
        idx = tuple(idx_flat[i])
        output[idx] = upd_flat[i]
    return [output]


def _cpu_where(inputs, params):
    """Where: condition ? x : y."""
    return [np.where(inputs[0], inputs[1], inputs[2])]


def _cpu_gather(inputs, params):
    """Gather along axis."""
    axis = params.get('axis', 0)
    return [np.take(inputs[0], inputs[1].astype(np.intp), axis=axis)]


def _cpu_transpose(inputs, params):
    """Transpose with given permutation."""
    perm = params.get('perm', None)
    if perm is not None:
        return [np.transpose(inputs[0], perm)]
    return [np.transpose(inputs[0])]


def _cpu_slice(inputs, params):
    """Slice along specified axes."""
    x = inputs[0]
    starts = params.get('starts', [])
    ends = params.get('ends', [])
    axes = params.get('axes', [])
    steps = params.get('steps', [])

    slices = [slice(None)] * x.ndim
    for s, e, a, st in zip(starts, ends, axes, steps):
        a = a if a >= 0 else x.ndim + a
        dim = x.shape[a]
        e_clamped = min(e, dim) if e >= 0 else max(dim + e, 0)
        s_clamped = min(s, dim) if s >= 0 else max(dim + s, 0)
        slices[a] = slice(s_clamped, e_clamped, st)
    return [x[tuple(slices)].copy()]


def _cpu_pow(inputs, params):
    """Element-wise power: base ** exponent."""
    return [np.power(inputs[0], inputs[1])]


def _cpu_sqrt(inputs, params):
    """Element-wise square root."""
    return [np.sqrt(inputs[0])]


def _cpu_split(inputs, params):
    """Split tensor along axis into parts."""
    axis = params.get('axis', 0)
    sizes = params.get('split_sizes', [])
    indices = list(np.cumsum(sizes[:-1]))
    return list(np.split(inputs[0], indices, axis=axis))


def _cpu_tile_channel_broadcast(inputs, params):
    """Tile [M, C_small] → [M, K] by repeating columns.

    Used by LayerNorm decomposition to broadcast mean/inv_std from
    [M, 16] to [M, K] before NPU elementwise ops.
    """
    x = inputs[0]  # [M, C_small] in float32
    K = params['K']
    C_small = x.shape[1]
    repeats = (K + C_small - 1) // C_small
    result = np.tile(x, (1, repeats))[:, :K]
    return [result.astype(np.float16)]


def _cpu_rsqrt_tile(inputs, params):
    """Compute 1/sqrt(x + eps) then tile [M, C_small] → [M, K].

    Used by LayerNorm decomposition: variance [M, 16] → inv_std [M, K].
    """
    x = inputs[0].astype(np.float32)  # [M, C_small] variance values
    eps = float(params.get('eps', 1e-5))
    K = params['K']
    inv_std = np.reciprocal(np.sqrt(x + eps))  # [M, C_small]
    C_small = inv_std.shape[1]
    repeats = (K + C_small - 1) // C_small
    result = np.tile(inv_std, (1, repeats))[:, :K]
    return [result.astype(np.float16)]


def _cpu_rsqrt(inputs, params):
    """Compute 1/sqrt(x + eps) without tiling.

    Used by LayerNorm broadcast decomposition: variance [M, N_reduce] → inv_std [M, N_reduce].
    The broadcast to full K channels is done by the NPU via EW_SURF_STRIDE=0.
    """
    x = inputs[0].astype(np.float32)
    eps = float(params.get('eps', 1e-5))
    inv_std = np.reciprocal(np.sqrt(x + eps))
    return [inv_std.astype(np.float16)]


def _cpu_layer_norm(inputs, params):
    """LayerNorm: (x - mean) / sqrt(var + eps) * weight + bias."""
    x = inputs[0].astype(np.float32)
    weight = inputs[1].astype(np.float32) if len(inputs) > 1 else None
    bias = inputs[2].astype(np.float32) if len(inputs) > 2 else None
    eps = params.get('eps', 1e-5)
    norm_shape = params['normalized_shape']
    axis = tuple(range(-len(norm_shape), 0))
    mean = x.mean(axis=axis, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=axis, keepdims=True)
    out = (x - mean) / np.sqrt(var + eps)
    if weight is not None:
        out = out * weight
    if bias is not None:
        out = out + bias
    return [out.astype(np.float16)]


def _cpu_sigmoid(inputs, params):
    """Sigmoid: 1 / (1 + exp(-x))."""
    x = inputs[0].astype(np.float32)
    x = np.clip(x, -88.0, 88.0)  # Avoid overflow in exp()
    return [(1.0 / (1.0 + np.exp(-x))).astype(np.float16)]


# ---------------------------------------------------------------------------
# SDPA decomposition ops (used by lower_sdpa.py)
# ---------------------------------------------------------------------------

def _cpu_sdpa_slice_q(inputs, params):
    """Slice Q for a KV head group and reshape to [S*rep, D].

    Q is [S, H*D] (or [B,S,H*D] squeezed to [S,H*D]).
    Extract channels [g*rep*D : (g+1)*rep*D], reshape to [S*rep, D].
    """
    q = inputs[0].astype(np.float32, copy=False)
    if q.ndim == 3:
        q = q.reshape(q.shape[-2], q.shape[-1])
    g = int(params['group'])
    rep = int(params['rep'])
    D = int(params['D'])
    S = q.shape[0]
    start = g * rep * D
    end = (g + 1) * rep * D
    q_g = q[:, start:end]  # [S, rep*D]
    return [q_g.reshape(S * rep, D).astype(np.float16)]


def _cpu_sdpa_pack_kv(inputs, params):
    """Slice K or V for a KV head group.

    Input is [S_k, kv_H*D] (or [B,S_k,kv_H*D] squeezed).
    Extract channels [g*D : (g+1)*D] → [S_k, D].
    If is_transpose=True, transpose to [D, S_k] (for K weight matrix).
    If scale is provided, multiply by scale (bakes attention scale into K).
    Returns contiguous array; scatter path handles weight packing.
    """
    x = inputs[0].astype(np.float32, copy=False)
    if x.ndim == 3:
        x = x.reshape(x.shape[-2], x.shape[-1])
    g = int(params['group'])
    D = int(params['D'])
    start = g * D
    end = (g + 1) * D
    x_g = x[:, start:end]  # [S_k, D]
    scale = params.get('scale')
    if scale is not None:
        x_g = x_g * float(scale)
    if params.get('is_transpose', False):
        x_g = x_g.T  # [D, S_k]
    return [np.ascontiguousarray(x_g).astype(np.float16)]


def _cpu_sdpa_scale_softmax(inputs, params):
    """Scale scores and apply numerically-stable softmax.

    scores: [S*rep, S_k], scale: float.
    FP32 internal for numerical stability.
    """
    scores = inputs[0].astype(np.float32, copy=False)
    scale = float(params.get('scale', 1.0))
    scores = scores * scale
    scores -= np.max(scores, axis=-1, keepdims=True)
    e = np.exp(scores)
    attn = e / np.sum(e, axis=-1, keepdims=True)
    return [attn.astype(np.float16)]


def _cpu_sdpa_gather_output(inputs, params):
    """Gather per-group outputs and concat to [S, H*D].

    Each input is [S*rep, D]. Reshape each to [S, rep*D],
    concat along axis=-1 → [S, H*D].
    """
    rep = int(params['rep'])
    D = int(params['D'])
    S = int(params['S'])
    chunks = []
    for inp in inputs:
        arr = inp.astype(np.float32, copy=False)
        # [S*rep, D] → [S, rep*D]
        chunks.append(arr.reshape(S, rep * D))
    return [np.concatenate(chunks, axis=-1).astype(np.float16)]


def _cpu_sdpa_max_subtract(inputs, params):
    """Subtract per-row max from scores for numerically stable softmax.

    inputs[0]: scores [S*rep, S_k]
    Returns scores - max(scores, axis=-1, keepdims=True).
    All output values are <= 0, staying in the exp LUT's accurate range.
    """
    scores = inputs[0].astype(np.float32, copy=False)
    row_max = np.max(scores, axis=-1, keepdims=True)
    return [(scores - row_max).astype(np.float16)]


def _cpu_sdpa_max_subtract_exp(inputs, params):
    """Max-subtract + exp in one CPU step (replaces NPU exp LUT).

    inputs[0]: scores [S*rep, S_k]
    Returns exp(scores - max(scores)), computed in FP32 for precision.
    This avoids the NPU exp LUT's limited [-8, 0] range which causes
    accumulation errors when softmax is peaked (Q/K values > 5).
    """
    scores = inputs[0].astype(np.float32, copy=False)
    row_max = np.max(scores, axis=-1, keepdims=True)
    return [np.exp(scores - row_max).astype(np.float16)]


def _cpu_sdpa_normalize(inputs, params):
    """Post-normalize unnormalized attention output using pre-computed row sums.

    inputs[0]: row_sums [S*rep, 1] — pre-computed on NPU via exp_scores @ ones
    inputs[1]: unnorm_out [S*rep, D] — unnormalized attn @ V from NPU matmul

    result = unnorm_out / row_sums
    """
    row_sums = inputs[0].astype(np.float32, copy=False)
    unnorm_out = inputs[1].astype(np.float32, copy=False)
    return [(unnorm_out / row_sums).astype(np.float16)]


def _cpu_sdpa_neg_log(inputs, params):
    """Compute -log(row_sums) for exp-based reciprocal on NPU.

    inputs[0]: row_sums [S*rep, D] (each channel has same value per row)
    Returns -log(row_sums) in FP16, suitable for exp() LUT to compute 1/row_sums.

    The exp LUT (already in SRAM from Phase 2a) computes exp(-log(x)) = 1/x.
    This avoids the reciprocal LUT which has catastrophic error (~200%) for
    small row_sums (peaky softmax) when max_domain is large (e.g. S_k=750).
    """
    row_sums = inputs[0].astype(np.float32, copy=False)
    return [(-np.log(np.maximum(row_sums, 1e-6))).astype(np.float16)]


CPU_OPS = {
    'softmax': _cpu_softmax,
    'silu': _cpu_silu,
    'gelu': _cpu_gelu,
    'concat': _cpu_concat,
    'rope': _cpu_rope,
    'rotary_embedding': _cpu_rotary_embedding,
    'rmsnorm': _cpu_rmsnorm,
    'skip_rmsnorm': _cpu_skip_rmsnorm,
    'group_query_attention': _cpu_group_query_attention,
    'reducesum': _cpu_reducesum,
    'shape': _cpu_shape,
    'sub': _cpu_sub,
    'div': _cpu_div,
    'relu': _cpu_relu,
    'tanh': _cpu_tanh,
    'equal': _cpu_equal,
    'scatternd': _cpu_scatternd,
    'where': _cpu_where,
    'gather': _cpu_gather,
    'transpose': _cpu_transpose,
    'slice': _cpu_slice,
    'pow': _cpu_pow,
    'sqrt': _cpu_sqrt,
    'split': _cpu_split,
    'layer_norm': _cpu_layer_norm,
    'sigmoid': _cpu_sigmoid,
    'tile_channel_broadcast': _cpu_tile_channel_broadcast,
    'rsqrt_tile': _cpu_rsqrt_tile,
    'rsqrt': _cpu_rsqrt,
    'sdpa_slice_q': _cpu_sdpa_slice_q,
    'sdpa_pack_kv': _cpu_sdpa_pack_kv,
    'sdpa_scale_softmax': _cpu_sdpa_scale_softmax,
    'sdpa_gather_output': _cpu_sdpa_gather_output,
    'sdpa_normalize': _cpu_sdpa_normalize,
    'sdpa_max_subtract': _cpu_sdpa_max_subtract,
    'sdpa_max_subtract_exp': _cpu_sdpa_max_subtract_exp,
    'sdpa_neg_log': _cpu_sdpa_neg_log,
}
