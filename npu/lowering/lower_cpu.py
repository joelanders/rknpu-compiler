# SPDX-License-Identifier: GPL-3.0-or-later
"""Lowering functions for CPU-fallback ops."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .dispatch import register
from npu.ir.ops import (
    ShapeOp, SigmoidCpuOp, ScatterNDOp, WhereOp, EqualOp, PowOp, SqrtOp,
    ReduceSumOp, GatherOp, SplitOp, RoPEOp, RotaryEmbeddingOp,
    GroupQueryAttentionOp,
)

if TYPE_CHECKING:
    from npu.lowering.context import LoweringContext


# ---------------------------------------------------------------------------
# Trivial CPU ops — no custom op_params
# ---------------------------------------------------------------------------

def _cpu_task(cpu_op: str):
    """Return a generic lowering function for a simple CPU fallback op."""
    def lower(op, ctx: LoweringContext):
        from npu.backend.abstract import AbstractCpuTask
        return AbstractCpuTask(
            op_name=op.name,
            cpu_op=cpu_op,
            op_params={},
            input_shapes=[t.shape for t in op.inputs],
            output_shapes=[t.shape for t in op.outputs],
        )
    return lower


register(ShapeOp)(_cpu_task('shape'))
register(SigmoidCpuOp)(_cpu_task('sigmoid'))
register(ScatterNDOp)(_cpu_task('scatternd'))
register(WhereOp)(_cpu_task('where'))
register(EqualOp)(_cpu_task('equal'))
register(PowOp)(_cpu_task('pow'))
register(SqrtOp)(_cpu_task('sqrt'))


# ---------------------------------------------------------------------------
# CPU ops with custom op_params
# ---------------------------------------------------------------------------

@register(ReduceSumOp)
def lower_reducesum(op: ReduceSumOp, ctx: LoweringContext):
    from npu.backend.abstract import AbstractCpuTask
    return AbstractCpuTask(
        op_name=op.name,
        cpu_op='reducesum',
        op_params={'axes': list(op.axes), 'keepdims': op.keepdims},
        input_shapes=[op.input.shape],
        output_shapes=[op.output.shape],
    )


@register(GatherOp)
def lower_gather(op: GatherOp, ctx: LoweringContext):
    from npu.backend.abstract import AbstractCpuTask
    return AbstractCpuTask(
        op_name=op.name,
        cpu_op='gather',
        op_params={'axis': op.axis},
        input_shapes=[op.input.shape, op.indices.shape],
        output_shapes=[op.output.shape],
    )


@register(SplitOp)
def lower_split(op: SplitOp, ctx: LoweringContext):
    from npu.backend.abstract import AbstractCpuTask
    return AbstractCpuTask(
        op_name=op.name,
        cpu_op='split',
        op_params={
            'axis': op.axis,
            'split_sizes': list(op.split_sizes),
        },
        input_shapes=[op.input.shape],
        output_shapes=[o.shape for o in op.outputs],
    )


@register(RoPEOp)
def lower_rope(op: RoPEOp, ctx: LoweringContext):
    from npu.backend.abstract import AbstractCpuTask
    return [AbstractCpuTask(
        op_name=op.name,
        cpu_op='rope',
        op_params={},
        input_shapes=[op.input.shape, op.cos.shape, op.sin.shape],
        output_shapes=[op.output.shape],
    )]


@register(RotaryEmbeddingOp)
def lower_rotary_embedding(op: RotaryEmbeddingOp, ctx: LoweringContext):
    from npu.backend.abstract import AbstractCpuTask
    return AbstractCpuTask(
        op_name=op.name,
        cpu_op='rotary_embedding',
        op_params={},
        input_shapes=[op.input.shape, op.position_ids.shape,
                      op.cos_cache.shape, op.sin_cache.shape],
        output_shapes=[op.output.shape],
    )


@register(GroupQueryAttentionOp)
def lower_gqa(op: GroupQueryAttentionOp, ctx: LoweringContext):
    enable = isinstance(ctx.config, dict) and ctx.config.get('enable_sdpa_npu', False)
    if enable:
        from .lower_sdpa import _can_decompose_sdpa, _lower_gqa_sdpa_npu
        if _can_decompose_sdpa(op):
            return _lower_gqa_sdpa_npu(op, ctx)
    from npu.backend.abstract import AbstractCpuTask
    return AbstractCpuTask(
        op_name=op.name,
        cpu_op='group_query_attention',
        op_params={
            'num_heads': op.num_heads,
            'kv_num_heads': op.kv_num_heads,
            'scale': op.scale,
            'output_count': len(op.outputs),
            'has_rotary': all(
                t is not None
                for t in (op.rotary_position_ids, op.rotary_cos_cache,
                          op.rotary_sin_cache)
            ),
            'has_past_key': op.past_key is not None,
            'has_past_value': op.past_value is not None,
            'has_attn_mask': op.attn_mask is not None,
            'has_seqlens_k': op.seqlens_k is not None,
        },
        input_shapes=[t.shape for t in op.inputs],
        output_shapes=[t.shape for t in op.outputs],
    )
