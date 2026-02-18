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


def _cpu_sigmoid(inputs, params):
    """Sigmoid: 1 / (1 + exp(-x))."""
    x = inputs[0]
    return [1.0 / (1.0 + np.exp(-x))]


def _cpu_silu(inputs, params):
    """SiLU/Swish: x * sigmoid(x)."""
    x = inputs[0]
    s = 1.0 / (1.0 + np.exp(-x))
    return [x * s]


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


CPU_OPS = {
    'softmax': _cpu_softmax,
    'sigmoid': _cpu_sigmoid,
    'silu': _cpu_silu,
    'concat': _cpu_concat,
    'rope': _cpu_rope,
    'equal': _cpu_equal,
    'scatternd': _cpu_scatternd,
    'where': _cpu_where,
    'gather': _cpu_gather,
    'transpose': _cpu_transpose,
    'slice': _cpu_slice,
}
