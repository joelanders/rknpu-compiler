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
    # This used to return AbstractReduceMeanTask, which nothing can build:
    # ExecPlanBuilder._build_hw_task has no branch for it and CPU_OPS has no
    # 'reduce_mean' kernel, so every ReduceMean died with an opaque
    # "Unsupported task type" from deep inside the plan builder — after
    # lowering and allocation had already reported success.
    raise NotImplementedError(
        f"lower_reducemean({op.name}): ReduceMean is not implemented. "
        f"AbstractReduceMeanTask has no entry in "
        f"ExecPlanBuilder._build_hw_task and there is no 'reduce_mean' kernel "
        f"in npu.runtime.cpu_ops.CPU_OPS, so it cannot run on the NPU or fall "
        f"back to the CPU. Note this is also where AdaptiveAvgPool2d / global "
        f"average pooling lands. Implementing it needs either (a) a "
        f"'reduce_mean' CPU kernel registered in CPU_OPS, or (b) the "
        f"mean-as-matmul-by-1/K trick from tests/hardware/test_matmul_reduce.py "
        f"wired up as a MatmulOp rewrite in this pass."
    )


#: dtypes that are all stored as fp16 in NPU feature buffers, so a Cast
#: between any two of them does not change a single byte on the wire.
_WIRE_FP16_DTYPES = frozenset({
    "float16", "float32", "float64", "double",
    "np.float16", "np.float32", "np.float64",
    "<class 'numpy.float16'>", "<class 'numpy.float32'>",
    "<class 'numpy.float64'>",
})


def _is_wire_fp16(type_str: str) -> bool:
    """Whether *type_str* names a float type that lives as fp16 on the wire."""
    s = str(type_str).lower()
    if s in _WIRE_FP16_DTYPES:
        return True
    return "float" in s and "bfloat" not in s


@register(CastOp)
def lower_cast(op: CastOp, ctx: LoweringContext):
    # Casting between float types is a no-op here: every feature buffer is
    # fp16 on the wire regardless of the (decorative) IR dtype string, so the
    # cast changes no bytes and the output can simply alias the input.
    #
    # Anything else (int <-> float, bool, int64 token ids) genuinely changes
    # the bits and has nowhere to run: AbstractCastTask has no branch in
    # ExecPlanBuilder._build_hw_task and CPU_OPS has no 'cast' kernel, so
    # emitting one only produced an opaque "Unsupported task type" from the
    # plan builder.
    from_type = str(op.input.dtype)
    to_type = str(op.to_type)

    if _is_wire_fp16(from_type) and _is_wire_fp16(to_type):
        return []  # zero-cost: handled by LoweringPass._handle_zero_cost_op

    raise NotImplementedError(
        f"lower_cast({op.name}): Cast {from_type} -> {to_type} is not "
        f"implemented. Only float->float casts are supported, and those are "
        f"folded away because NPU feature buffers are fp16 regardless of the "
        f"IR dtype label. A cast that really changes the bits has nowhere to "
        f"run: AbstractCastTask has no entry in "
        f"ExecPlanBuilder._build_hw_task and there is no 'cast' kernel in "
        f"npu.runtime.cpu_ops.CPU_OPS. Implementing it needs a 'cast' CPU "
        f"kernel registered in CPU_OPS."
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

    # Only these have a kernel in npu.runtime.cpu_ops.CPU_OPS.  Falling back to
    # `op_type_l` for anything else produced an AbstractCpuTask naming a kernel
    # that does not exist, which surfaced as a bare KeyError at execute time —
    # after compilation had reported success.
    cpu_map = {
        "sub": "sub",
        "div": "div",
        "relu": "relu",
        "tanh": "tanh",
        "sigmoid": "sigmoid",
    }
    cpu_op = cpu_map.get(op_type_l)
    if cpu_op is None:
        extra = ""
        if op_type_l == "clip":
            extra = (
                " A Clip only reaches lowering when it failed to fuse into a "
                "preceding Conv2D (multi-consumer output, non-zero lower "
                "bound, or an unknown upper bound). Give the ElementwiseOp "
                "explicit clip_min=0/clip_max bounds and a single-consumer "
                "Conv2D producer, or add a 'clip' kernel to CPU_OPS."
            )
        raise NotImplementedError(
            f"lower_elementwise({op.name}): elementwise op_type "
            f"{op.op_type!r} with {op.n_inputs} input(s) has no NPU lowering "
            f"and no CPU kernel (npu.runtime.cpu_ops.CPU_OPS has no "
            f"{op_type_l!r}).{extra}"
        )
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
