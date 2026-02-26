# SPDX-License-Identifier: GPL-3.0-or-later
"""Lowering function for MatmulOp."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .dispatch import register
from npu.ir.ops import MatmulOp

if TYPE_CHECKING:
    from npu.lowering.context import LoweringContext


@register(MatmulOp)
def lower_matmul(op: MatmulOp, ctx: LoweringContext):
    """Lower to AbstractMatmulTask(s).

    Returns a single task for small M/N, or multiple tasks for:
    - N > 8192 (N-tiling)
    - M_padded + 1 > 1023 (M-tiling, 10-bit register limit)
    When bias is set, appends an EW Add task.
    """
    from npu.backend.abstract import AbstractMatmulTask, AbstractElementwiseTask
    from npu.backend.alignment import pad_m as _pad_m, align_up as _align_up

    # NPU_MAX_N_PER_SUBMIT = 8192 (from rknpu-py hardware limits)
    MAX_N_PER_TILE = 8192
    # feature_grains 10-bit limit: Mp + 1 <= 1023
    MAX_M = 1020  # largest multiple of 4 where pad_m(M) + 1 <= 1023

    # Check if M-tiling is needed
    Mp = _pad_m(op.M)
    needs_m_tiling = Mp + 1 > 1023

    # Also check CBUF capacity (same as Conv2D 1x1 path)
    from npu.backend.tiling import compute_m_tile
    K_eff = _align_up(op.K, 32)
    m_tile_cbuf = compute_m_tile(K_eff, Mp, N=op.N)
    if m_tile_cbuf < Mp:
        needs_m_tiling = True
    # Always use the minimum of register limit and CBUF limit
    MAX_M = min(MAX_M, m_tile_cbuf) if m_tile_cbuf > 0 else MAX_M

    # DPU converts accumulator to FP16 output for all precisions.
    # INT8 matmul accumulates in INT32; the DPU's fp32tofp16_en flag
    # handles the conversion correctly (verified on hardware 2026-02-22).
    use_output_fp16 = True

    if needs_m_tiling:
        # M-tiling: split along M dimension
        tasks = []
        m_offset = 0
        tile_idx = 0

        while m_offset < op.M:
            M_tile = min(MAX_M, op.M - m_offset)
            task = AbstractMatmulTask(
                op_name=f"{op.name}_mtile{tile_idx}",
                M=op.M,
                K=op.K,
                N=op.N,
                precision=op.precision,
                relu=op.relu,
                M_tile=M_tile,
                is_mtile=True,
                m_offset=m_offset,
                output_fp16=use_output_fp16,
            )
            tasks.append(task)
            m_offset += M_tile
            tile_idx += 1
    elif op.N <= MAX_N_PER_TILE:
        compute_task = AbstractMatmulTask(
            op_name=op.name,
            M=op.M,
            K=op.K,
            N=op.N,
            precision=op.precision,
            relu=op.relu,
            N_tile=None,
            is_ntile=False,
            n_offset=0,
            output_fp16=use_output_fp16,
        )
        tasks = [compute_task]
    else:
        # N-tiling case: N > 8192 - create multiple tasks
        tasks = []
        n_offset = 0
        tile_idx = 0

        while n_offset < op.N:
            # Calculate tile size (max 8192)
            N_tile = min(op.N - n_offset, MAX_N_PER_TILE)

            # Create task for this tile
            task = AbstractMatmulTask(
                op_name=f"{op.name}_tile{tile_idx}",
                M=op.M,
                K=op.K,
                N=op.N,  # Original full N
                precision=op.precision,
                relu=op.relu,
                N_tile=N_tile,
                is_ntile=True,
                n_offset=n_offset,
                output_fp16=use_output_fp16,
            )
            tasks.append(task)

            # Move to next tile
            n_offset += N_tile
            tile_idx += 1

    # Bias addition task (EW Add in-place)
    if op.bias is not None:
        # NPU EW broadcast (ew_surf_stride=0) is broken for multi-group
        # tensors.  Expand bias [N] to [M, N] via row_broadcast so the
        # EW Add operates on two identically-shaped tensors.
        from npu.ir.tensors import Tensor as _Tensor
        bias_tiled_t = _Tensor(
            f"{op.name}_bias_tiled", (op.M, op.N), "float16")
        ctx.npu_graph.derived_weights[bias_tiled_t.name] = {
            'source': op.bias.name,
            'op': 'row_broadcast',
            'M': op.M,
            'K': op.N,
        }

        bias_task = AbstractElementwiseTask(
            op_name=f"{op.name}_bias",
            op_type="Add",
            n_inputs=2,
            shape=op.C.shape,
        )
        # Annotate with per-task tensor connections for the lowering pass.
        # The bias EW task reads from the compute output and the tiled bias,
        # and writes back to the compute output (in-place).
        bias_task._ir_inputs = [op.C, bias_tiled_t]
        bias_task._ir_outputs = [op.C]
        tasks.append(bias_task)

    return tasks if len(tasks) > 1 else tasks[0]
