# SPDX-License-Identifier: GPL-3.0-or-later
"""Lowering functions for simple / conditional ops."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .dispatch import register
from npu.ir.ops import (
    ReduceMeanOp, CastOp, MaxPoolOp,
    ElementwiseOp, SoftmaxOp, ConcatOp, TransposeOp, SliceOp,
    SigmoidOp, SiLUOp, GeluOp,
)

if TYPE_CHECKING:
    from npu.lowering.context import LoweringContext


# ---------------------------------------------------------------------------
# Simple 1:1 lowering
# ---------------------------------------------------------------------------

@register(ReduceMeanOp)
def lower_reducemean(op: ReduceMeanOp, ctx: LoweringContext):
    from npu.backend.abstract import AbstractReduceMeanTask
    return AbstractReduceMeanTask(
        op_name=op.name,
        shape=op.input.shape,
        axes=op.axes,
        keepdims=op.keepdims,
    )


@register(CastOp)
def lower_cast(op: CastOp, ctx: LoweringContext):
    from npu.backend.abstract import AbstractCastTask
    return AbstractCastTask(
        op_name=op.name,
        shape=op.input.shape,
        from_type=str(op.input.dtype),
        to_type=str(op.to_type),
    )


@register(MaxPoolOp)
def lower_maxpool(op: MaxPoolOp, ctx: LoweringContext):
    from npu.backend.abstract import AbstractMaxPoolTask

    H, W, C = op.input.shape
    kH, kW = op.kernel_size
    sH, sW = op.strides
    pt, pb, pl, pr = op.padding

    return AbstractMaxPoolTask(
        op_name=op.name,
        C=C, H=H, W=W,
        kH=kH, kW=kW,
        stride_h=sH, stride_w=sW,
        pad_top=pt, pad_bottom=pb,
        pad_left=pl, pad_right=pr,
    )


# ---------------------------------------------------------------------------
# Conditional lowering (NPU or CPU depending on shape / config)
# ---------------------------------------------------------------------------

@register(ElementwiseOp)
def lower_elementwise(op: ElementwiseOp, ctx: LoweringContext):
    from npu.backend.abstract import AbstractElementwiseTask, AbstractCpuTask

    op_type_l = op.op_type.lower()
    if op_type_l in ("add", "mul") and op.n_inputs == 2:
        return AbstractElementwiseTask(
            op_name=op.name,
            op_type=op.op_type,
            n_inputs=op.n_inputs,
            shape=op.shape,
        )

    cpu_map = {
        "sub": "sub",
        "div": "div",
        "relu": "relu",
        "tanh": "tanh",
        "sigmoid": "sigmoid",
    }
    cpu_op = cpu_map.get(op_type_l, op_type_l)
    return AbstractCpuTask(
        op_name=op.name,
        cpu_op=cpu_op,
        op_params={},
        input_shapes=[t.shape for t in op.inputs],
        output_shapes=[op.output.shape],
    )


@register(SoftmaxOp)
def lower_softmax(op: SoftmaxOp, ctx: LoweringContext):
    from npu.backend.abstract import AbstractCpuTask, AbstractLutUploadTask, AbstractLutExecuteTask

    enable_softmax_hw = False
    if isinstance(ctx.config, dict):
        enable_softmax_hw = bool(ctx.config.get('enable_softmax_hw', False))

    if enable_softmax_hw:
        # Use proven 2-task LUT pattern: upload tables then execute
        shape = op.input.shape
        if len(shape) == 2:
            H, C = shape
        else:
            import numpy as _np
            C = shape[-1]
            H = int(_np.prod(shape[:-1]))
        upload = AbstractLutUploadTask(
            op_name=f"{op.name}_lut_upload", activation='exp')
        execute = AbstractLutExecuteTask(
            op_name=f"{op.name}_lut_exec", C=C, H=H, W=1, activation='exp')
        return [upload, execute]
    return AbstractCpuTask(
        op_name=op.name,
        cpu_op='softmax',
        op_params={'axis': op.axis},
        input_shapes=[op.input.shape],
        output_shapes=[op.output.shape],
    )


@register(ConcatOp)
def lower_concat(op: ConcatOp, ctx: LoweringContext):
    # Zero-cost path: HWC channel concat, all inputs 8-aligned for tiled layout.
    if (
        len(op.output.shape) == 3
        and op.axis in (-1, 2)
        and all(len(t.shape) == 3 for t in op.concat_inputs)
        and all((t.shape[-1] % 8) == 0 for t in op.concat_inputs)
    ):
        return []

    from npu.backend.abstract import AbstractCpuTask
    return AbstractCpuTask(
        op_name=op.name,
        cpu_op='concat',
        op_params={'axis': op.axis},
        input_shapes=[t.shape for t in op.concat_inputs],
        output_shapes=[op.output.shape],
    )


@register(TransposeOp)
def lower_transpose(op: TransposeOp, ctx: LoweringContext):
    # NCHW->NHWC on 4D tensor is zero-cost (already converted by pattern matcher)
    if op.perm == (0, 2, 3, 1) and len(op.input.shape) == 3:
        return []
    from npu.backend.abstract import AbstractCpuTask
    return AbstractCpuTask(
        op_name=op.name,
        cpu_op='transpose',
        op_params={'perm': list(op.perm)},
        input_shapes=[op.input.shape],
        output_shapes=[op.output.shape],
    )


@register(SliceOp)
def lower_slice(op: SliceOp, ctx: LoweringContext):
    # Check for zero-cost channel-axis slice in HWC layout
    if (len(op.input.shape) == 3 and len(op.axes) == 1 and
            op.axes[0] in (-1, 2) and
            len(op.steps) == 1 and op.steps[0] == 1 and
            op.starts[0] % 8 == 0):
        return []
    from npu.backend.abstract import AbstractCpuTask
    return AbstractCpuTask(
        op_name=op.name,
        cpu_op='slice',
        op_params={
            'starts': list(op.starts),
            'ends': list(op.ends),
            'axes': list(op.axes),
            'steps': list(op.steps),
        },
        input_shapes=[op.input.shape],
        output_shapes=[op.output.shape],
    )


# ---------------------------------------------------------------------------
# Small fixed-list ops (Sigmoid, SiLU)
# ---------------------------------------------------------------------------

@register(SigmoidOp)
def lower_sigmoid(op: SigmoidOp, ctx: LoweringContext):
    from npu.backend.abstract import AbstractLutUploadTask, AbstractLutExecuteTask
    if len(op.input.shape) == 2:
        M, N = op.input.shape
        H, W, C = M, 1, N
    else:
        H, W, C = op.input.shape
    upload = AbstractLutUploadTask(
        op_name=f"{op.name}_lut_upload",
        activation='sigmoid',
    )
    execute = AbstractLutExecuteTask(
        op_name=f"{op.name}_lut_exec",
        C=C, H=H, W=W, activation='sigmoid',
    )
    return [upload, execute]


@register(SiLUOp)
def lower_silu(op: SiLUOp, ctx: LoweringContext):
    from npu.backend.abstract import (
        AbstractCpuTask,
        AbstractElementwiseTask,
        AbstractLutUploadTask,
        AbstractLutExecuteTask,
    )

    if len(op.input.shape) == 3:
        H, W, C = op.input.shape
    elif len(op.input.shape) == 2:
        M, N = op.input.shape
        H, W, C = M, 1, N
    else:
        return [AbstractCpuTask(
            op_name=op.name,
            cpu_op='silu',
            op_params={},
            input_shapes=[op.input.shape],
            output_shapes=[op.output.shape],
        )]

    upload = AbstractLutUploadTask(
        op_name=f"{op.name}_lut_upload",
        activation='sigmoid',
    )
    execute = AbstractLutExecuteTask(
        op_name=f"{op.name}_lut_exec",
        C=C, H=H, W=W, activation='sigmoid',
    )
    mul_task = AbstractElementwiseTask(
        op_name=f"{op.name}_mul",
        op_type="Mul",
        n_inputs=2,
        shape=op.output.shape,
    )
    mul_task._ir_inputs = [op.input, op.output]
    mul_task._ir_outputs = [op.output]
    return [upload, execute, mul_task]


@register(GeluOp)
def lower_gelu(op: GeluOp, ctx: LoweringContext):
    from npu.backend.abstract import (
        AbstractCpuTask,
        AbstractElementwiseTask,
        AbstractLutUploadTask,
        AbstractLutExecuteTask,
    )

    if len(op.input.shape) == 3:
        H, W, C = op.input.shape
    elif len(op.input.shape) == 2:
        M, N = op.input.shape
        H, W, C = M, 1, N
    else:
        return [AbstractCpuTask(
            op_name=op.name,
            cpu_op='gelu',
            op_params={},
            input_shapes=[op.input.shape],
            output_shapes=[op.output.shape],
        )]

    upload = AbstractLutUploadTask(
        op_name=f"{op.name}_lut_upload",
        activation='gelu',
    )
    execute = AbstractLutExecuteTask(
        op_name=f"{op.name}_lut_exec",
        C=C, H=H, W=W, activation='gelu',
    )
    mul_task = AbstractElementwiseTask(
        op_name=f"{op.name}_mul",
        op_type="Mul",
        n_inputs=2,
        shape=op.output.shape,
    )
    mul_task._ir_inputs = [op.input, op.output]
    mul_task._ir_outputs = [op.output]
    return [upload, execute, mul_task]
