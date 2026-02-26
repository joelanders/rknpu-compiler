# SPDX-License-Identifier: GPL-3.0-or-later
"""Lowering functions for normalization ops (LayerNorm, RMSNorm, SkipRMSNorm)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .dispatch import register
from npu.ir.ops import LayerNormOp, RMSNormOp, SkipRMSNormOp
from npu.ir.tensors import Tensor

if TYPE_CHECKING:
    from npu.lowering.context import LoweringContext


# ---------------------------------------------------------------------------
# Shared helper
# ---------------------------------------------------------------------------

def _make_matmul_tiles(name, M_full, K_mm, N_mm, ir_inputs, ir_outputs):
    """Create M-tiled matmul tasks for normalization decompositions.

    Large M dimensions that exceed CBUF capacity are split into tiles.
    Each tile operates on a contiguous M-row slice and writes to the
    same output buffer at the appropriate offset.

    Args:
        name: Base name for the task(s)
        M_full: Total number of rows
        K_mm: Matmul K dimension
        N_mm: Matmul N dimension
        ir_inputs: [input_tensor, weight_tensor] for _ir_inputs wiring
        ir_outputs: [output_tensor] for _ir_outputs wiring

    Returns:
        List of AbstractMatmulTask (1 if no tiling needed, >1 otherwise)
    """
    from npu.backend.abstract import AbstractMatmulTask
    from npu.backend.alignment import pad_m as _pad_m, align_up as _align_up
    from npu.backend.tiling import compute_m_tile

    MAX_M_REG = 1020  # largest multiple of 4 where pad_m(M)+1 <= 1023
    K_eff = _align_up(K_mm, 32)
    Mp = _pad_m(M_full)
    m_tile_cbuf = compute_m_tile(K_eff, Mp, N=N_mm)
    MAX_M_EFF = min(MAX_M_REG, m_tile_cbuf) if m_tile_cbuf > 0 else MAX_M_REG
    needs_tiling = Mp + 1 > 1023 or M_full > m_tile_cbuf

    if not needs_tiling:
        t = AbstractMatmulTask(op_name=name, M=M_full, K=K_mm, N=N_mm)
        t._ir_inputs = list(ir_inputs)
        t._ir_outputs = list(ir_outputs)
        return [t]

    tiles = []
    m_off = 0
    idx = 0
    while m_off < M_full:
        tile_m = min(MAX_M_EFF, M_full - m_off)
        t = AbstractMatmulTask(
            op_name=f"{name}_mtile{idx}",
            M=M_full, K=K_mm, N=N_mm,
            M_tile=tile_m, is_mtile=True, m_offset=m_off,
            output_fp16=True,
        )
        t._ir_inputs = list(ir_inputs)
        t._ir_outputs = list(ir_outputs)
        tiles.append(t)
        m_off += tile_m
        idx += 1
    return tiles


# ---------------------------------------------------------------------------
# LayerNormOp
# ---------------------------------------------------------------------------

@register(LayerNormOp)
def lower_layernorm(op: LayerNormOp, ctx: LoweringContext):
    """Lower LayerNorm to NPU task decomposition.

    For 2D input [M, K] with weight and bias, decomposes into:
      1. MatMul: neg_mean = x @ W_neg_mean      (W_neg_mean = -1/K)
      2. MatMul: neg_mean_tiled = neg_mean @ W_tile  (broadcast [M,16]→[M,K])
      3. EW Add: centered = x + neg_mean_tiled
      4. EW Mul: sq = centered * centered
      5. MatMul: var = sq @ W_pos_mean            (W_pos_mean = 1/K)
      6. CPU:    inv_std = rsqrt(var)              ([M,16] → [M,16])
      7. MatMul: inv_std_tiled = inv_std @ W_tile  (broadcast [M,16]→[M,K])
      8. EW Mul: normed = centered * inv_std_tiled
      9. EW Mul: scaled = normed * weight_tiled    (pre-tiled constant)
     10. EW Add: output = scaled + bias_tiled      (pre-tiled constant)

    CPU rsqrt operates on tiny [M, 16] tensors (~0.1ms). The matmul
    broadcasts keep data in NPU tiled format without CPU scatter overhead.

    Falls back to CPU for non-2D inputs or missing weight/bias.
    """
    import numpy as np
    from npu.backend.abstract import AbstractElementwiseTask, AbstractCpuTask

    # Fall back to CPU for non-2D, missing weight/bias, or K not 32-aligned
    can_decompose = (
        len(op.input.shape) == 2
        and op.weight is not None
        and op.bias is not None
        and op.input.shape[1] % 32 == 0
    )
    if not can_decompose:
        inputs_shapes = [op.input.shape]
        if op.weight is not None:
            inputs_shapes.append(op.weight.shape)
        if op.bias is not None:
            inputs_shapes.append(op.bias.shape)
        return AbstractCpuTask(
            op_name=op.name,
            cpu_op='layer_norm',
            op_params={'eps': op.eps, 'normalized_shape': list(op.normalized_shape)},
            input_shapes=inputs_shapes,
            output_shapes=[op.output.shape],
        )

    M, K = op.input.shape
    N_reduce = 16  # Reduction output channels (matches matmul N alignment)
    pfx = op.name

    # --- Create intermediate IR tensors ---
    neg_mean_t = Tensor(f"{pfx}_neg_mean", (M, N_reduce), "float16")
    neg_mean_tiled_t = Tensor(f"{pfx}_neg_mean_tiled", (M, K), "float16")
    centered_t = Tensor(f"{pfx}_centered", (M, K), "float16")
    sq_t = Tensor(f"{pfx}_sq", (M, K), "float16")
    var_t = Tensor(f"{pfx}_var", (M, N_reduce), "float16")
    inv_std_t = Tensor(f"{pfx}_inv_std", (M, N_reduce), "float16")
    inv_std_tiled_t = Tensor(f"{pfx}_inv_std_tiled", (M, K), "float16")
    normed_t = Tensor(f"{pfx}_normed", (M, K), "float16")
    scaled_t = Tensor(f"{pfx}_scaled", (M, K), "float16")

    # --- Create constant weight tensors ---
    w_neg_mean_t = Tensor(f"{pfx}_w_neg_mean", (K, N_reduce), "float16")
    w_pos_mean_t = Tensor(f"{pfx}_w_pos_mean", (K, N_reduce), "float16")
    w_tile_t = Tensor(f"{pfx}_w_tile", (N_reduce, K), "float16")
    weight_tiled_t = Tensor(f"{pfx}_weight_tiled", (M, K), "float16")
    bias_tiled_t = Tensor(f"{pfx}_bias_tiled", (M, K), "float16")

    # --- Store derived weight data/specs on the lowering context ---
    npu_graph = ctx.npu_graph
    npu_graph.derived_weights[w_neg_mean_t.name] = np.full(
        (K, N_reduce), -1.0 / K, dtype=np.float16)
    npu_graph.derived_weights[w_pos_mean_t.name] = np.full(
        (K, N_reduce), 1.0 / K, dtype=np.float16)
    npu_graph.derived_weights[w_tile_t.name] = np.full(
        (N_reduce, K), 1.0 / N_reduce, dtype=np.float16)
    npu_graph.derived_weights[weight_tiled_t.name] = {
        'source': op.weight.name, 'op': 'row_broadcast', 'M': M, 'K': K,
    }
    npu_graph.derived_weights[bias_tiled_t.name] = {
        'source': op.bias.name, 'op': 'row_broadcast', 'M': M, 'K': K,
    }

    # --- Build task list ---
    tasks = []

    # Task 1: neg_mean = x @ W_neg_mean (M-tiled if needed)
    tasks.extend(_make_matmul_tiles(
        f"{pfx}_matmul_neg_mean", M, K, N_reduce,
        [op.input, w_neg_mean_t], [neg_mean_t]))

    # Task 2: neg_mean_tiled = neg_mean @ W_tile (broadcast [M,16]→[M,K])
    tasks.extend(_make_matmul_tiles(
        f"{pfx}_tile_neg_mean", M, N_reduce, K,
        [neg_mean_t, w_tile_t], [neg_mean_tiled_t]))

    # Task 3: centered = x + neg_mean_tiled
    t3 = AbstractElementwiseTask(
        op_name=f"{pfx}_center", op_type="Add", n_inputs=2, shape=(M, K))
    t3._ir_inputs = [op.input, neg_mean_tiled_t]
    t3._ir_outputs = [centered_t]
    tasks.append(t3)

    # Task 3b: centered_s = centered / LN_SCALE.  Squaring a value above 256
    # overflows FP16, and transformer residual streams have outliers well past
    # that (Whisper's encoder reaches ~640).  The scale cancels:
    # normed = (c/s) * rsqrt(var/s^2 + eps/s^2) = c * rsqrt(var + eps).
    LN_SCALE = 16.0
    inv_scale_t = Tensor(f"{pfx}_inv_scale", (M, K), "float16")
    npu_graph.derived_weights[inv_scale_t.name] = {
        'data': np.full((M, K), 1.0 / LN_SCALE, dtype=np.float16),
        'feature_layout': True,
    }
    centered_s_t = Tensor(f"{pfx}_centered_s", (M, K), "float16")
    t3b = AbstractElementwiseTask(
        op_name=f"{pfx}_center_scale", op_type="Mul", n_inputs=2, shape=(M, K))
    t3b._ir_inputs = [centered_t, inv_scale_t]
    t3b._ir_outputs = [centered_s_t]
    tasks.append(t3b)

    # Task 4: sq = centered_s * centered_s
    t4 = AbstractElementwiseTask(
        op_name=f"{pfx}_square", op_type="Mul", n_inputs=2, shape=(M, K))
    t4._ir_inputs = [centered_s_t, centered_s_t]
    t4._ir_outputs = [sq_t]
    tasks.append(t4)

    # Task 5: var = sq @ W_pos_mean (M-tiled if needed)
    tasks.extend(_make_matmul_tiles(
        f"{pfx}_matmul_var", M, K, N_reduce,
        [sq_t, w_pos_mean_t], [var_t]))

    # Task 6 (CPU): inv_std = rsqrt(var + eps)  [M, 16] → [M, 16]
    t6 = AbstractCpuTask(
        op_name=f"{pfx}_rsqrt",
        cpu_op='rsqrt',
        op_params={'eps': op.eps / (LN_SCALE * LN_SCALE)},
        input_shapes=[(M, N_reduce)],
        output_shapes=[(M, N_reduce)],
    )
    t6._ir_inputs = [var_t]
    t6._ir_outputs = [inv_std_t]
    tasks.append(t6)

    # Task 7: inv_std_tiled = inv_std @ W_tile (broadcast [M,16]→[M,K])
    tasks.extend(_make_matmul_tiles(
        f"{pfx}_tile_inv_std", M, N_reduce, K,
        [inv_std_t, w_tile_t], [inv_std_tiled_t]))

    # Task 8: normed = centered * inv_std_tiled
    t8 = AbstractElementwiseTask(
        op_name=f"{pfx}_norm_mul", op_type="Mul", n_inputs=2, shape=(M, K))
    t8._ir_inputs = [centered_s_t, inv_std_tiled_t]
    t8._ir_outputs = [normed_t]
    tasks.append(t8)

    # Task 9: scaled = normed * weight_tiled
    t9 = AbstractElementwiseTask(
        op_name=f"{pfx}_scale_mul", op_type="Mul", n_inputs=2, shape=(M, K))
    t9._ir_inputs = [normed_t, weight_tiled_t]
    t9._ir_outputs = [scaled_t]
    tasks.append(t9)

    # Task 10: output = scaled + bias_tiled
    t10 = AbstractElementwiseTask(
        op_name=f"{pfx}_bias_add", op_type="Add", n_inputs=2, shape=(M, K))
    t10._ir_inputs = [scaled_t, bias_tiled_t]
    t10._ir_outputs = [op.output]
    tasks.append(t10)

    return tasks


# ---------------------------------------------------------------------------
# RMSNormOp
# ---------------------------------------------------------------------------

@register(RMSNormOp)
def lower_rmsnorm(op: RMSNormOp, ctx: LoweringContext):
    """Lower RMSNorm to NPU task decomposition.

    For 2D input [M, K] with K % 32 == 0, decomposes into:
      0. EW Mul: x_ps = x * prescale            (prescale = 1/S, prevents FP16 overflow)
      1. EW Mul: sq = x_ps * x_ps                (x²/S², fits in FP16)
      2. MatMul: var = sq @ W_pos_mean           (W_pos_mean = S²/K, cancels prescale)
      3. CPU:    inv_rms = rsqrt(var + eps)       ([M,16] → [M,16])
      4. MatMul: inv_rms_tiled = inv_rms @ W_tile (broadcast [M,16]→[M,K])
      5. EW Mul: normed = x * inv_rms_tiled       (uses ORIGINAL x)
      6. EW Mul: output = normed * weight_tiled   (pre-tiled constant)

    Falls back to CPU for non-2D inputs or K not 32-aligned.
    """
    import numpy as np
    from npu.backend.abstract import AbstractElementwiseTask, AbstractCpuTask

    can_decompose = (
        len(op.input.shape) == 2
        and op.input.shape[1] % 32 == 0
    )
    if not can_decompose:
        return AbstractCpuTask(
            op_name=op.name,
            cpu_op='rmsnorm',
            op_params={'eps': op.eps, 'axis': op.axis},
            input_shapes=[op.input.shape, op.weight.shape],
            output_shapes=[op.output.shape],
        )

    M, K = op.input.shape
    N_reduce = 16
    pfx = op.name

    # Prescale factor
    PRESCALE_S = 32

    # --- Intermediate IR tensors ---
    x_prescaled_t = Tensor(f"{pfx}_x_ps", (M, K), "float16")
    sq_t = Tensor(f"{pfx}_sq", (M, K), "float16")
    var_t = Tensor(f"{pfx}_var", (M, N_reduce), "float16")
    inv_rms_t = Tensor(f"{pfx}_inv_rms", (M, N_reduce), "float16")
    inv_rms_tiled_t = Tensor(f"{pfx}_inv_rms_tiled", (M, K), "float16")
    normed_t = Tensor(f"{pfx}_normed", (M, K), "float16")

    # --- Constant weight tensors ---
    prescale_w_t = Tensor(f"{pfx}_prescale_w", (M, K), "float16")
    w_pos_mean_t = Tensor(f"{pfx}_w_pos_mean", (K, N_reduce), "float16")
    w_tile_t = Tensor(f"{pfx}_w_tile", (N_reduce, K), "float16")
    weight_tiled_t = Tensor(f"{pfx}_weight_tiled", (M, K), "float16")

    # --- Store derived weights ---
    npu_graph = ctx.npu_graph
    npu_graph.derived_weights[prescale_w_t.name] = {
        'data': np.full((M, K), 1.0 / PRESCALE_S, dtype=np.float16),
        'feature_layout': True,
    }
    npu_graph.derived_weights[w_pos_mean_t.name] = np.full(
        (K, N_reduce), float(PRESCALE_S * PRESCALE_S) / K, dtype=np.float16)
    npu_graph.derived_weights[w_tile_t.name] = np.full(
        (N_reduce, K), 2.0, dtype=np.float16)
    npu_graph.derived_weights[weight_tiled_t.name] = {
        'source': op.weight.name, 'op': 'row_broadcast', 'M': M, 'K': K,
    }

    # --- Build task list ---
    tasks = []

    # Task 0: x_prescaled = x * (1/S)
    t0 = AbstractElementwiseTask(
        op_name=f"{pfx}_prescale", op_type="Mul", n_inputs=2, shape=(M, K))
    t0._ir_inputs = [op.input, prescale_w_t]
    t0._ir_outputs = [x_prescaled_t]
    tasks.append(t0)

    # Task 1: sq = x_prescaled * x_prescaled
    t1 = AbstractElementwiseTask(
        op_name=f"{pfx}_square", op_type="Mul", n_inputs=2, shape=(M, K))
    t1._ir_inputs = [x_prescaled_t, x_prescaled_t]
    t1._ir_outputs = [sq_t]
    tasks.append(t1)

    # Task 2: var = sq @ W_pos_mean
    tasks.extend(_make_matmul_tiles(
        f"{pfx}_matmul_var", M, K, N_reduce,
        [sq_t, w_pos_mean_t], [var_t]))

    # Task 3a: Upload rsqrt LUT tables
    from npu.backend.abstract import AbstractLutUploadTask, AbstractLutExecuteTask
    t3a = AbstractLutUploadTask(
        op_name=f"{pfx}_rsqrt_lut_upload", activation='rsqrt')
    tasks.append(t3a)

    # Task 3b: Execute rsqrt LUT on var tensor [M, N_reduce=16]
    t3b = AbstractLutExecuteTask(
        op_name=f"{pfx}_rsqrt_lut_exec", C=N_reduce, H=M, W=1, activation='rsqrt')
    t3b._ir_inputs = [var_t]
    t3b._ir_outputs = [inv_rms_t]
    tasks.append(t3b)

    # Task 4: inv_rms_tiled = inv_rms @ W_tile (broadcast [M,16]→[M,K])
    tasks.extend(_make_matmul_tiles(
        f"{pfx}_tile_inv_rms", M, N_reduce, K,
        [inv_rms_t, w_tile_t], [inv_rms_tiled_t]))

    # Task 5: normed = x * inv_rms_tiled
    t5 = AbstractElementwiseTask(
        op_name=f"{pfx}_norm_mul", op_type="Mul", n_inputs=2, shape=(M, K))
    t5._ir_inputs = [op.input, inv_rms_tiled_t]
    t5._ir_outputs = [normed_t]
    tasks.append(t5)

    # Task 6: output = normed * weight_tiled
    t6 = AbstractElementwiseTask(
        op_name=f"{pfx}_scale_mul", op_type="Mul", n_inputs=2, shape=(M, K))
    t6._ir_inputs = [normed_t, weight_tiled_t]
    t6._ir_outputs = [op.output]
    tasks.append(t6)

    return tasks


# ---------------------------------------------------------------------------
# SkipRMSNormOp
# ---------------------------------------------------------------------------

@register(SkipRMSNormOp)
def lower_skip_rmsnorm(op: SkipRMSNormOp, ctx: LoweringContext):
    """Lower SkipRMSNorm to NPU task decomposition.

    For 2D input [M, K] with K % 32 == 0, decomposes into:
      0. EW Add:  summed = input + residual
      0b. EW Mul: summed_ps = summed * prescale   (prescale = 1/S)
      1. EW Mul:  sq = summed_ps * summed_ps       (x²/S², fits in FP16)
      2. MatMul:  var = sq @ W_pos_mean            (W_pos_mean = S²/K)
      3. CPU:     inv_rms = rsqrt(var + eps)
      4. MatMul:  inv_rms_tiled = inv_rms @ W_tile
      5. EW Mul:  normed = summed * inv_rms_tiled   (uses ORIGINAL summed)
      6. EW Mul:  output = normed * weight_tiled

    Falls back to CPU for non-2D inputs or K not 32-aligned.
    """
    import numpy as np
    from npu.backend.abstract import AbstractElementwiseTask, AbstractCpuTask

    can_decompose = (
        len(op.input.shape) == 2
        and op.input.shape[1] % 32 == 0
    )
    if not can_decompose:
        return AbstractCpuTask(
            op_name=op.name,
            cpu_op='skip_rmsnorm',
            op_params={
                'eps': op.eps,
                'axis': op.axis,
                'return_residual': op.residual_out is not None and op.residual_out.name != op.output.name,
            },
            input_shapes=[op.input.shape, op.residual.shape, op.weight.shape],
            output_shapes=[t.shape for t in op.outputs],
        )

    M, K = op.input.shape
    N_reduce = 16
    pfx = op.name

    PRESCALE_S = 32

    # --- Intermediate IR tensors ---
    has_residual_out = (op.residual_out is not None
                       and op.residual_out.name != op.output.name)
    summed_t = op.residual_out if has_residual_out else \
        Tensor(f"{pfx}_summed", (M, K), "float16")
    summed_ps_t = Tensor(f"{pfx}_summed_ps", (M, K), "float16")
    sq_t = Tensor(f"{pfx}_sq", (M, K), "float16")
    var_t = Tensor(f"{pfx}_var", (M, N_reduce), "float16")
    inv_rms_t = Tensor(f"{pfx}_inv_rms", (M, N_reduce), "float16")
    inv_rms_tiled_t = Tensor(f"{pfx}_inv_rms_tiled", (M, K), "float16")
    normed_t = Tensor(f"{pfx}_normed", (M, K), "float16")

    # --- Constant weight tensors ---
    prescale_w_t = Tensor(f"{pfx}_prescale_w", (M, K), "float16")
    w_pos_mean_t = Tensor(f"{pfx}_w_pos_mean", (K, N_reduce), "float16")
    w_tile_t = Tensor(f"{pfx}_w_tile", (N_reduce, K), "float16")
    weight_tiled_t = Tensor(f"{pfx}_weight_tiled", (M, K), "float16")

    # --- Store derived weights ---
    npu_graph = ctx.npu_graph
    npu_graph.derived_weights[prescale_w_t.name] = {
        'data': np.full((M, K), 1.0 / PRESCALE_S, dtype=np.float16),
        'feature_layout': True,
    }
    npu_graph.derived_weights[w_pos_mean_t.name] = np.full(
        (K, N_reduce), float(PRESCALE_S * PRESCALE_S) / K, dtype=np.float16)
    npu_graph.derived_weights[w_tile_t.name] = np.full(
        (N_reduce, K), 2.0, dtype=np.float16)
    npu_graph.derived_weights[weight_tiled_t.name] = {
        'source': op.weight.name, 'op': 'row_broadcast', 'M': M, 'K': K,
    }

    # --- Build task list ---
    tasks = []

    # Task 0: summed = input + residual
    t0 = AbstractElementwiseTask(
        op_name=f"{pfx}_add_residual", op_type="Add", n_inputs=2, shape=(M, K))
    t0._ir_inputs = [op.input, op.residual]
    t0._ir_outputs = [summed_t]
    tasks.append(t0)

    # Task 0b: summed_ps = summed * (1/S)
    t0b = AbstractElementwiseTask(
        op_name=f"{pfx}_prescale", op_type="Mul", n_inputs=2, shape=(M, K))
    t0b._ir_inputs = [summed_t, prescale_w_t]
    t0b._ir_outputs = [summed_ps_t]
    tasks.append(t0b)

    # Task 1: sq = summed_ps * summed_ps
    t1 = AbstractElementwiseTask(
        op_name=f"{pfx}_square", op_type="Mul", n_inputs=2, shape=(M, K))
    t1._ir_inputs = [summed_ps_t, summed_ps_t]
    t1._ir_outputs = [sq_t]
    tasks.append(t1)

    # Task 2: var = sq @ W_pos_mean
    tasks.extend(_make_matmul_tiles(
        f"{pfx}_matmul_var", M, K, N_reduce,
        [sq_t, w_pos_mean_t], [var_t]))

    # Task 3a: Upload rsqrt LUT tables
    from npu.backend.abstract import AbstractLutUploadTask, AbstractLutExecuteTask
    t3a = AbstractLutUploadTask(
        op_name=f"{pfx}_rsqrt_lut_upload", activation='rsqrt')
    tasks.append(t3a)

    # Task 3b: Execute rsqrt LUT on var tensor [M, N_reduce=16]
    t3b = AbstractLutExecuteTask(
        op_name=f"{pfx}_rsqrt_lut_exec", C=N_reduce, H=M, W=1, activation='rsqrt')
    t3b._ir_inputs = [var_t]
    t3b._ir_outputs = [inv_rms_t]
    tasks.append(t3b)

    # Task 4: inv_rms_tiled = inv_rms @ W_tile (broadcast [M,16]→[M,K])
    tasks.extend(_make_matmul_tiles(
        f"{pfx}_tile_inv_rms", M, N_reduce, K,
        [inv_rms_t, w_tile_t], [inv_rms_tiled_t]))

    # Task 5: normed = summed * inv_rms_tiled
    t5 = AbstractElementwiseTask(
        op_name=f"{pfx}_norm_mul", op_type="Mul", n_inputs=2, shape=(M, K))
    t5._ir_inputs = [summed_t, inv_rms_tiled_t]
    t5._ir_outputs = [normed_t]
    tasks.append(t5)

    # Task 6: output = normed * weight_tiled
    t6 = AbstractElementwiseTask(
        op_name=f"{pfx}_scale_mul", op_type="Mul", n_inputs=2, shape=(M, K))
    t6._ir_inputs = [normed_t, weight_tiled_t]
    t6._ir_outputs = [op.output]
    tasks.append(t6)

    return tasks
