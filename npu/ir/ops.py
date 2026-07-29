# SPDX-License-Identifier: GPL-3.0-or-later
"""Operation definitions for the intermediate representation.

Ops represent high-level operations matched from ONNX nodes. They capture
the semantic intent (matmul, elementwise, etc.) without NPU-specific details.
Lowering to hardware tasks is handled by :mod:`npu.lowering`.
"""

from abc import ABC
from dataclasses import dataclass

from .tensors import Tensor


class Precision:
    """Data type precision for operations."""
    FP32 = "float32"
    FP16 = "float16"
    INT8 = "int8"
    INT16 = "int16"
    BF16 = "bfloat16"


#: Precisions for which the backend register encoders have a real
#: configuration.  Keep this in sync with ``precision_map`` in
#: ``npu/backend/regcmd_gen.py``.
#:
#: Anything *outside* this set used to be swallowed by that map's
#: ``.get(task.precision, PREC_FP16_CFG)`` default and silently reinterpreted
#: as fp16: a ``"float32"`` matmul emitted regcmds byte-identical to fp16
#: (0 of 112 words differed) and so did the literal string ``"nonsense"``.
#: Validation happens here, at the IR boundary, so an unsupported precision is
#: rejected before it can reach the hardware as a wrong number.
SUPPORTED_PRECISIONS = frozenset({
    Precision.FP16,
    Precision.INT8,
    Precision.INT16,
    Precision.BF16,
})


def validate_precision(precision: str, where: str) -> str:
    """Reject a precision the backend cannot actually encode.

    Args:
        precision: precision string as it will be handed to the backend
        where: human-readable context for the error message

    Returns:
        *precision* unchanged, if it is supported.

    Raises:
        ValueError: if *precision* is not in :data:`SUPPORTED_PRECISIONS`.
    """
    if precision in SUPPORTED_PRECISIONS:
        return precision

    supported = ", ".join(repr(p) for p in sorted(SUPPORTED_PRECISIONS))
    hint = ""
    if precision == Precision.FP32:
        hint = (" The NPU has no fp32 datapath — every feature buffer is fp16 "
                "on the wire. Convert to fp16 in the frontend and label the op "
                "Precision.FP16 explicitly, rather than letting 'float32' fall "
                "through to an fp16 encoding that looks like it worked.")
    raise ValueError(
        f"{where}: unsupported precision {precision!r}. Supported: {supported}."
        f"{hint}"
    )


# =============================================================================
# Op Base Class
# =============================================================================

class Op(ABC):
    """Abstract base class for operations in the graph.

    Ops are high-level, model-specific representations derived from ONNX nodes
    via pattern matching. They capture semantic intent without NPU-specific
    details like register commands or DMA addresses.

    Subclasses implement specific operation types (MatmulOp, ElementwiseOp, etc.).
    Lowering to AbstractTasks is performed by :func:`npu.lowering.lower_op`.
    """

    def __init__(self, name: str, inputs: list[Tensor], outputs: list[Tensor]):
        """
        Args:
            name: Unique operation name
            inputs: List of input tensors
            outputs: List of output tensors
        """
        self.name = name
        self.inputs = inputs
        self.outputs = outputs

        # Update tensor connections
        for tensor in inputs:
            tensor.add_consumer(self)
        for tensor in outputs:
            tensor.set_producer(self)

    def __repr__(self) -> str:
        """String representation."""
        return f"{self.__class__.__name__}({self.name})"


# =============================================================================
# Matrix Multiplication Operations
# =============================================================================

@dataclass
class MatmulOp(Op):
    """Matrix multiplication operation: C = A @ B + C (optional bias).

    Supports both standard matrix multiplication and convolution (which is
    implemented as 1x1 convolution in NPU).

    Attributes:
        name: Operation name
        A: Left operand tensor (shape: [M, K])
        B: Right operand tensor (shape: [K, N])
        C: Output tensor (shape: [M, N])
        relu: Whether to apply ReLU activation
        precision: Data type precision
    """
    name: str
    A: Tensor
    B: Tensor
    C: Tensor
    relu: bool = False
    precision: str = Precision.FP16
    bias: Tensor | None = None

    def __post_init__(self):
        validate_precision(self.precision, f"MatmulOp({self.name})")
        inputs = [self.A, self.B]
        if self.bias is not None:
            inputs.append(self.bias)
        Op.__init__(self, self.name, inputs, [self.C])

    @property
    def M(self) -> int:
        """Batch size × sequence length (output rows)."""
        return self.A.shape[0]

    @property
    def K(self) -> int:
        """Inner dimension (must match)."""
        return self.A.shape[1]

    @property
    def N(self) -> int:
        """Output columns / features."""
        return self.B.shape[1]

    def __repr__(self) -> str:
        """String representation with dimensions."""
        act = "ReLU" if self.relu else "linear"
        return f"MatmulOp({self.name}, M={self.M}, K={self.K}, N={self.N}, {act})"


# =============================================================================
# Elementwise Operations
# =============================================================================

@dataclass
class ElementwiseOp(Op):
    """Elementwise operation (applied pointwise to tensor(s)).

    Supports unary (Sigmoid, Tanh, ReLU) and binary (Add, Mul, Sub, Div) ops.

    Attributes:
        name: Operation name
        op_type: Type of elementwise operation
        inputs: Input tensors (1 for unary, 2 for binary)
        output: Output tensor (same shape as inputs)
        clip_min: Lower bound, only meaningful for op_type == "Clip"
        clip_max: Upper bound, only meaningful for op_type == "Clip"

    ``Clip`` carries its actual bounds so that fusion into a preceding Conv2D
    can reproduce *those* bounds.  Before these fields existed, a fused
    activation was recorded as a bare ``relu=True`` flag and the conv lowering
    hardcoded ``clip_max = 6.0``, so a plain ReLU silently became ReLU6.
    """
    name: str
    op_type: str  # e.g., "Add", "Mul", "Sigmoid", "Tanh", "ReLU", "Clip"
    inputs: list[Tensor]
    output: Tensor
    clip_min: float | None = None
    clip_max: float | None = None

    def __post_init__(self):
        # Call parent init with our attributes
        Op.__init__(self, self.name, self.inputs, [self.output])

    @property
    def shape(self) -> tuple[int, ...]:
        """Output shape (same as input shapes)."""
        return self.output.shape

    @property
    def n_inputs(self) -> int:
        """Number of inputs (1 for unary, 2 for binary)."""
        return len(self.inputs)

    @property
    def is_unary(self) -> bool:
        """Whether this is a unary operation."""
        return self.n_inputs == 1

    @property
    def is_binary(self) -> bool:
        """Whether this is a binary operation."""
        return self.n_inputs == 2

    def __repr__(self) -> str:
        """String representation with op type and shape."""
        shape_str = "×".join(str(d) for d in self.shape)
        return f"ElementwiseOp({self.name}, {self.op_type}, shape=[{shape_str}])"


# =============================================================================
# Reduction Operations
# ==============================================================================

@dataclass
class ReduceMeanOp(Op):
    """ReduceMean operation (computes mean over specified axis).

    Rockchip accelerates this: 16,645 RegCmds, 2 tasks for large operations.
    Uses special DPU reduction modes.

    Attributes:
        name: Operation name
        input: Input tensor
        output: Output tensor (reduced shape)
        axes: Axes to reduce over
        keepdims: Whether to keep reduced dimensions
    """
    name: str
    input: Tensor
    output: Tensor
    axes: tuple[int, ...]
    keepdims: bool = True

    def __post_init__(self):
        Op.__init__(self, self.name, [self.input], [self.output])


@dataclass
class ReduceSumOp(Op):
    """ReduceSum operation (CPU fallback)."""
    name: str
    input: Tensor
    output: Tensor
    axes: tuple[int, ...]
    keepdims: bool = True

    def __post_init__(self):
        Op.__init__(self, self.name, [self.input], [self.output])


@dataclass
class ShapeOp(Op):
    """Shape operation (CPU fallback)."""
    name: str
    input: Tensor
    output: Tensor

    def __post_init__(self):
        Op.__init__(self, self.name, [self.input], [self.output])


# =============================================================================
# Normalization Operations
# ==============================================================================

@dataclass
class LayerNormOp(Op):
    """Layer normalization operation.

    Rockchip accelerates this: 5,285 RegCmds, 18 tasks.
    Composed of: ReduceMean → Sub → Mul → Add → Sqrt → Div → Mul → Add

    Formula: output = (x - mean) / sqrt(var + eps) * weight + bias
    where var = E[(x - mean)^2]

    Attributes:
        name: Operation name
        input: Input tensor
        output: Output tensor
        normalized_shape: Shape of dimensions to normalize over (usually last N dims)
        weight: Scale/weight parameter (gamma)
        bias: Shift/bias parameter (beta)
        eps: Small constant for numerical stability
    """
    name: str
    input: Tensor
    output: Tensor
    normalized_shape: tuple[int, ...]
    weight: Tensor | None
    bias: Tensor | None
    eps: float = 1e-5

    def __post_init__(self):
        inputs = [self.input]
        if self.weight is not None:
            inputs.append(self.weight)
        if self.bias is not None:
            inputs.append(self.bias)
        Op.__init__(self, self.name, inputs, [self.output])


@dataclass
class RMSNormOp(Op):
    """RMSNorm operation.

    Formula: output = input / sqrt(mean(input^2) + eps) * weight
    """
    name: str
    input: Tensor
    weight: Tensor
    output: Tensor
    eps: float = 1e-5
    axis: int = -1

    def __post_init__(self):
        Op.__init__(self, self.name, [self.input, self.weight], [self.output])


@dataclass
class SkipRMSNormOp(Op):
    """Fused residual add + RMSNorm."""
    name: str
    input: Tensor
    residual: Tensor
    weight: Tensor
    output: Tensor
    residual_out: Tensor | None = None
    eps: float = 1e-5
    axis: int = -1

    def __post_init__(self):
        outputs = [self.output]
        if self.residual_out is not None and self.residual_out.name != self.output.name:
            outputs.append(self.residual_out)
        Op.__init__(self, self.name, [self.input, self.residual, self.weight], outputs)


# =============================================================================
# Type Conversion Operations
# ==============================================================================

@dataclass
class CastOp(Op):
    """Cast (type conversion) operation.

    Rockchip accelerates this: 4,339 RegCmds, 45 variants.
    Used for FP16↔FP32 conversions.

    Attributes:
        name: Operation name
        input: Input tensor
        output: Output tensor (with different dtype)
        to_type: Target data type
    """
    name: str
    input: Tensor
    output: Tensor
    to_type: type  # Target dtype (e.g., float16, float32)

    def __post_init__(self):
        Op.__init__(self, self.name, [self.input], [self.output])


# =============================================================================
# Convolution Operations (Future)
# =============================================================================

@dataclass
class Conv2DOp(Op):
    """2D Convolution operation.

    Supports Mode 0 (im2col, general) and Mode 6 (direct spatial, C<=32 legacy).
    The CNA reads input in [C/8, H, W, 8] layout and performs convolution
    internally. Output is FP16 in [N/8, M_padded, 1, 8] layout.

    Attributes:
        name: Operation name
        input: Input tensor (shape: [H, W, C])
        weight: Weight tensor (shape: [N, C, kH, kW])
        output: Output tensor (shape: [H_out, W_out, N])
        kernel_size: (kH, kW)
        strides: (sH, sW) — must be equal
        padding: "valid" (no padding) or "same" (pad to preserve spatial dims)
        relu: Whether to apply an activation clamp at 0 (ReLU)
        bias: Optional per-channel bias tensor
        mode: 0=im2col (general), 6=direct spatial (C<=32 legacy)
        groups: 1=standard conv, C=depthwise conv. Nothing else is supported.
        dilations: (dH, dW). Only (1, 1) is supported.
        clip_max: Upper clamp applied after ReLU. 0.0 = plain ReLU (no upper
            bound), 6.0 = ReLU6. Only meaningful when ``relu`` is True.
    """
    name: str
    input: Tensor
    weight: Tensor
    output: Tensor
    kernel_size: tuple[int, int]
    strides: tuple[int, int]
    padding: str | tuple[int, int, int, int]
    relu: bool = False
    bias: Tensor | None = None
    residual: Tensor | None = None
    mode: int = 0   # 6 = RKNN's direct-conv layout; never produced correct output
    groups: int = 1  # 1=standard conv, C=depthwise conv
    dilations: tuple[int, int] = (1, 1)
    clip_max: float = 0.0

    def __post_init__(self):
        self._validate()
        inputs = [self.input, self.weight]
        if self.bias is not None:
            inputs.append(self.bias)
        if self.residual is not None:
            inputs.append(self.residual)
        Op.__init__(self, self.name, inputs, [self.output])

    def _validate(self) -> None:
        """Reject convolutions the backend would silently miscompile.

        Every check here guards a parameter that the descriptor builders
        *accept and never read*, so an unchecked value does not fail — it
        produces a different convolution than the one that was asked for.
        """
        shape = tuple(self.input.shape)
        if len(shape) != 3:
            raise ValueError(
                f"Conv2DOp({self.name}): input must be rank-3 [H, W, C], got "
                f"shape {shape}. The CNA feature layout is [C/8, H, W, 8] and "
                f"carries no batch dimension; the frontend must strip N "
                f"(batch > 1 is not supported)."
            )
        C = shape[2]

        dilations = tuple(self.dilations)
        if dilations != (1, 1):
            raise NotImplementedError(
                f"Conv2DOp({self.name}): dilations={dilations} is not "
                f"supported. There is no dilation support anywhere in the "
                f"backend — the CNA im2col descriptors have no dilation field, "
                f"so a dilated convolution would be compiled as a dense one "
                f"and silently return wrong numbers. Rejecting instead. "
                f"Implementing it needs CNA dilation programming plus a "
                f"matching CBUF feature-window calculation in "
                f"npu/backend/_cna_regcfg.py."
            )

        g = self.groups
        if not isinstance(g, int) or g < 1:
            raise ValueError(
                f"Conv2DOp({self.name}): groups must be a positive integer, "
                f"got {g!r}."
            )
        if C % g != 0:
            raise ValueError(
                f"Conv2DOp({self.name}): groups={g} does not divide the input "
                f"channel count C={C}."
            )
        if g != 1 and g != C:
            raise NotImplementedError(
                f"Conv2DOp({self.name}): groups={g} with C={C} is a grouped "
                f"convolution, which is not supported. Only groups=1 (dense) "
                f"and groups=C={C} (depthwise) are implemented. "
                f"fill_conv_mode0_descriptors() takes a `groups` argument and "
                f"never reads it, so this would compile to a *dense* "
                f"convolution over all {C} channels and silently return wrong "
                f"numbers. Rejecting instead. Implementing it needs either G "
                f"separate Conv2DOps over channel slices joined by a ConcatOp, "
                f"or real CNA group programming."
            )

        w_shape = tuple(self.weight.shape)
        if len(w_shape) == 4:
            expected_c = C // g
            if w_shape[1] != expected_c:
                raise ValueError(
                    f"Conv2DOp({self.name}): weight is [N, C_per_group, kH, kW]"
                    f" = {w_shape}, but groups={g} and C={C} require "
                    f"C_per_group={expected_c}, not {w_shape[1]}."
                )
            if g > 1 and g == C and w_shape[0] != C:
                raise ValueError(
                    f"Conv2DOp({self.name}): depthwise conv (groups=C={C}) "
                    f"needs N == C, but weight is {w_shape}."
                )

        if self.clip_max < 0.0:
            raise ValueError(
                f"Conv2DOp({self.name}): clip_max must be >= 0 "
                f"(0 = plain ReLU), got {self.clip_max}."
            )
        if self.clip_max > 0.0 and not self.relu:
            raise ValueError(
                f"Conv2DOp({self.name}): clip_max={self.clip_max} requires "
                f"relu=True — the DPU BN stage clamps at 0 before it clamps at "
                f"clip_max, so an upper bound without a lower bound is not "
                f"representable."
            )

    def _compute_padding(self) -> tuple[int, int, int, int]:
        """Compute per-side padding (top, bottom, left, right).

        Accepts explicit tuple (top, bottom, left, right) or string
        "valid" / "same".
        """
        if isinstance(self.padding, tuple):
            return self.padding
        if self.padding == "valid":
            return (0, 0, 0, 0)
        elif self.padding == "same":
            kH, kW = self.kernel_size
            sH, sW = self.strides
            H, W, C = self.input.shape
            H_out = (H + sH - 1) // sH
            W_out = (W + sW - 1) // sW
            pad_h = max((H_out - 1) * sH + kH - H, 0)
            pad_w = max((W_out - 1) * sW + kW - W, 0)
            pad_top = pad_h // 2
            pad_bottom = pad_h - pad_top
            pad_left = pad_w // 2
            pad_right = pad_w - pad_left
            return (pad_top, pad_bottom, pad_left, pad_right)
        else:
            return (0, 0, 0, 0)


# =============================================================================
# Pooling Operations
# =============================================================================

@dataclass
class MaxPoolOp(Op):
    """2D Max Pooling operation via PPU hardware.

    Uses the PPU (Post-Processing Unit) for hardware-accelerated max pooling.
    Input/output use spatial [C/8, H, W, 8] FP16 layout (same as conv2d features).

    Attributes:
        name: Operation name
        input: Input tensor (shape: [H, W, C])
        output: Output tensor (shape: [H_out, W_out, C])
        kernel_size: (kH, kW)
        strides: (sH, sW)
        padding: (top, bottom, left, right)
    """
    name: str
    input: Tensor
    output: Tensor
    kernel_size: tuple[int, int]
    strides: tuple[int, int]
    padding: tuple[int, int, int, int]

    def __post_init__(self):
        Op.__init__(self, self.name, [self.input], [self.output])

    def __repr__(self) -> str:
        H, W, C = self.input.shape
        return (f"MaxPoolOp({self.name}, {H}x{W}x{C}, "
                f"k={self.kernel_size}, s={self.strides}, pad={self.padding})")


# =============================================================================
# Concat Operations
# =============================================================================

@dataclass
class ConcatOp(Op):
    """Channel-axis concatenation — zero-cost via DMA aliasing.

    In the NPU's tiled [C/8, H, W, 8] layout, C-groups are the outermost
    dimension, so concatenation on the channel axis is just adjacent memory
    regions. No tasks are generated; the allocator sets addresses so that
    each input writes into the correct offset of the output buffer.

    Requires all input channel counts to be divisible by 8.

    Attributes:
        name: Operation name
        concat_inputs: List of input tensors [H, W, C_i]
        output: Output tensor [H, W, sum(C_i)]
        axis: Concatenation axis (always -1 / channel axis in HWC)
    """
    name: str
    concat_inputs: list[Tensor]
    output: Tensor
    axis: int = -1

    def __post_init__(self):
        Op.__init__(self, self.name, list(self.concat_inputs), [self.output])

    def __repr__(self) -> str:
        c_dims = [t.shape[-1] for t in self.concat_inputs]
        return f"ConcatOp({self.name}, channels={c_dims} -> {sum(c_dims)})"


# =============================================================================
# Sigmoid Operation (DPU LUT)
# =============================================================================

@dataclass
class SigmoidOp(Op):
    """Sigmoid activation via DPU LUT hardware.

    Uses the DPU's lookup table to compute sigmoid in hardware.
    Requires two separate NPU task submits (LUT upload + LUT execute).

    Supports both 3D spatial [H, W, C] and 2D linear [M, N] inputs.
    For 2D inputs, treats shape as H=M, W=1, C=N to reuse the same
    [C_al/8, M_pad, 1, 8] feature layout used by matmul and EW ops.

    Attributes:
        name: Operation name
        input: Input tensor (shape: [H, W, C] or [M, N])
        output: Output tensor (same shape as input)
    """
    name: str
    input: Tensor
    output: Tensor

    def __post_init__(self):
        Op.__init__(self, self.name, [self.input], [self.output])

    def __repr__(self) -> str:
        if len(self.input.shape) == 2:
            M, N = self.input.shape
            return f"SigmoidOp({self.name}, {M}x1x{N})"
        H, W, C = self.input.shape
        return f"SigmoidOp({self.name}, {H}x{W}x{C})"


# =============================================================================
# SiLU Operation (NPU + CPU fallback)
# =============================================================================

@dataclass
class SiLUOp(Op):
    """SiLU/Swish activation: y = x * sigmoid(x).

    For HWC tensors this lowers to NPU tasks:
      LUT upload -> LUT execute(sigmoid) -> EW mul(input, sigmoid_out)
    For non-HWC tensors it lowers to a CPU fallback op.
    """
    name: str
    input: Tensor
    output: Tensor

    def __post_init__(self):
        Op.__init__(self, self.name, [self.input], [self.output])

    def __repr__(self) -> str:
        return f"SiLUOp({self.name}, shape={self.input.shape})"


# =============================================================================
# GELU Operation (NPU + CPU fallback)
# =============================================================================

@dataclass
class GeluOp(Op):
    """GELU activation: y = x * sigmoid(1.702 * x).

    Sigmoid LUT with modified prescale. 3 NPU tasks:
      LUT upload -> LUT execute(gelu sigmoid) -> EW mul(input, result)
    For non-HWC tensors it lowers to a CPU fallback op.
    """
    name: str
    input: Tensor
    output: Tensor

    def __post_init__(self):
        Op.__init__(self, self.name, [self.input], [self.output])

    def __repr__(self) -> str:
        return f"GeluOp({self.name}, shape={self.input.shape})"


# =============================================================================
# RoPE Operation (decomposed before lowering)
# =============================================================================

@dataclass
class RoPEOp(Op):
    """Rotary position embedding op.

    Semantics: output = rope(input, cos, sin)
    Expected for decomposition:
      - input shape [..., D], D even
      - cos/sin shape broadcast-compatible with input
    """
    name: str
    input: Tensor
    cos: Tensor
    sin: Tensor
    output: Tensor

    def __post_init__(self):
        Op.__init__(self, self.name, [self.input, self.cos, self.sin], [self.output])

    def __repr__(self) -> str:
        return f"RoPEOp({self.name}, input={self.input.shape})"


@dataclass
class RotaryEmbeddingOp(Op):
    """ONNX Runtime RotaryEmbedding op with position_ids + cos/sin caches."""
    name: str
    input: Tensor
    position_ids: Tensor
    cos_cache: Tensor
    sin_cache: Tensor
    output: Tensor

    def __post_init__(self):
        Op.__init__(self, self.name, [self.input, self.position_ids, self.cos_cache, self.sin_cache], [self.output])

    def __repr__(self) -> str:
        return f"RotaryEmbeddingOp({self.name}, input={self.input.shape})"


# =============================================================================
# Sigmoid CPU Fallback Operation (for 2D linear data)
# =============================================================================

@dataclass
class SigmoidCpuOp(Op):
    """Sigmoid activation — CPU fallback for 2D (non-HWC) tensors.

    The NPU sigmoid LUT expects spatial [C/8, H, W, 8] layout. For 2D
    linear data (e.g., after MatMul in MLP blocks), we use CPU fallback.

    Attributes:
        name: Operation name
        input: Input tensor (shape: [M, N], 2D)
        output: Output tensor (shape: [M, N], same as input)
    """
    name: str
    input: Tensor
    output: Tensor

    def __post_init__(self):
        Op.__init__(self, self.name, [self.input], [self.output])

    def __repr__(self) -> str:
        return f"SigmoidCpuOp({self.name}, shape={self.input.shape})"


# =============================================================================
# Softmax Operation (CPU fallback)
# =============================================================================

@dataclass
class SoftmaxOp(Op):
    """Softmax operation — CPU fallback.

    Rockchip runs this as exSoftmax13 on NPU, but we use CPU fallback
    initially.

    Attributes:
        name: Operation name
        input: Input tensor
        output: Output tensor
        axis: Axis along which to compute softmax (default -1)
    """
    name: str
    input: Tensor
    output: Tensor
    axis: int = -1

    def __post_init__(self):
        Op.__init__(self, self.name, [self.input], [self.output])

    def __repr__(self) -> str:
        return f"SoftmaxOp({self.name}, axis={self.axis})"


# =============================================================================
# Group Query Attention Operation (CPU fallback)
# =============================================================================

@dataclass
class GroupQueryAttentionOp(Op):
    """GroupQueryAttention op (first pass CPU fallback).

    Supports ONNX Runtime GroupQueryAttention signature used by Llama/Qwen
    exports with optional past/present KV tensors.
    """
    name: str
    query: Tensor
    key: Tensor
    value: Tensor
    output: Tensor
    rotary_position_ids: Tensor | None = None
    rotary_cos_cache: Tensor | None = None
    rotary_sin_cache: Tensor | None = None
    past_key: Tensor | None = None
    past_value: Tensor | None = None
    attn_mask: Tensor | None = None
    seqlens_k: Tensor | None = None
    present_key: Tensor | None = None
    present_value: Tensor | None = None
    num_heads: int = 0
    kv_num_heads: int = 0
    scale: float = 1.0

    def __post_init__(self):
        inputs = [self.query, self.key, self.value]
        for t in (self.rotary_position_ids, self.rotary_cos_cache, self.rotary_sin_cache):
            if t is not None:
                inputs.append(t)
        for t in (self.past_key, self.past_value, self.attn_mask, self.seqlens_k):
            if t is not None:
                inputs.append(t)
        outputs = [self.output]
        if self.present_key is not None:
            outputs.append(self.present_key)
        if self.present_value is not None:
            outputs.append(self.present_value)
        Op.__init__(self, self.name, inputs, outputs)

    def __repr__(self) -> str:
        return f"GroupQueryAttentionOp({self.name}, heads={self.num_heads}, kv_heads={self.kv_num_heads})"


# =============================================================================
# Transpose Operation (zero-cost for NCHW→NHWC, CPU fallback for others)
# =============================================================================

@dataclass
class TransposeOp(Op):
    """Transpose operation.

    For perm=(0,2,3,1) (NCHW→NHWC), this is zero-cost — the shape
    change was already done by the pattern matcher's _ensure_hwc_tensor.
    Other permutations use CPU fallback.

    Attributes:
        name: Operation name
        input: Input tensor
        output: Output tensor
        perm: Permutation of axes
    """
    name: str
    input: Tensor
    output: Tensor
    perm: tuple[int, ...]

    def __post_init__(self):
        Op.__init__(self, self.name, [self.input], [self.output])

    def __repr__(self) -> str:
        return f"TransposeOp({self.name}, perm={self.perm})"


# =============================================================================
# Slice Operation (zero-cost for channel-axis, CPU fallback for others)
# =============================================================================

@dataclass
class SliceOp(Op):
    """Slice operation.

    For channel-axis slices with 8-aligned start in HWC layout, this is
    zero-cost — implemented via DMA buffer aliasing (offset into the
    tiled [C/8, H, W, 8] layout). Other slices use CPU fallback.

    Attributes:
        name: Operation name
        input: Input tensor
        output: Output tensor
        starts: Start indices per axis
        ends: End indices per axis
        axes: Which axes to slice
        steps: Step sizes per axis
    """
    name: str
    input: Tensor
    output: Tensor
    starts: tuple[int, ...]
    ends: tuple[int, ...]
    axes: tuple[int, ...]
    steps: tuple[int, ...]

    def __post_init__(self):
        Op.__init__(self, self.name, [self.input], [self.output])

    def __repr__(self) -> str:
        return f"SliceOp({self.name}, axes={self.axes}, starts={self.starts}, ends={self.ends})"


# =============================================================================
# Gather Operation (CPU fallback)
# =============================================================================

@dataclass
class GatherOp(Op):
    """Gather operation — CPU fallback.

    Rockchip converts this to Conv 1x1 on NPU, but we use CPU fallback
    initially.

    Attributes:
        name: Operation name
        input: Input tensor (data)
        indices: Indices tensor
        output: Output tensor
        axis: Axis along which to gather (default 0)
    """
    name: str
    input: Tensor
    indices: Tensor
    output: Tensor
    axis: int = 0

    def __post_init__(self):
        Op.__init__(self, self.name, [self.input, self.indices], [self.output])

    def __repr__(self) -> str:
        return f"GatherOp({self.name}, axis={self.axis})"


# =============================================================================
# ScatterND Operation (CPU fallback)
# =============================================================================

@dataclass
class ScatterNDOp(Op):
    """ScatterND operation — CPU fallback.

    Rockchip runs this on CPU. We do the same.

    Attributes:
        name: Operation name
        data: Input data tensor
        indices: Indices tensor
        updates: Updates tensor
        output: Output tensor
    """
    name: str
    data: Tensor
    indices: Tensor
    updates: Tensor
    output: Tensor

    def __post_init__(self):
        Op.__init__(self, self.name, [self.data, self.indices, self.updates], [self.output])

    def __repr__(self) -> str:
        return f"ScatterNDOp({self.name})"


# =============================================================================
# Where Operation (CPU fallback)
# =============================================================================

@dataclass
class WhereOp(Op):
    """Where operation — CPU fallback.

    Rockchip runs this on NPU, but we use CPU fallback initially.

    Attributes:
        name: Operation name
        condition: Boolean condition tensor
        x: Values where condition is true
        y: Values where condition is false
        output: Output tensor
    """
    name: str
    condition: Tensor
    x: Tensor
    y: Tensor
    output: Tensor

    def __post_init__(self):
        Op.__init__(self, self.name, [self.condition, self.x, self.y], [self.output])

    def __repr__(self) -> str:
        return f"WhereOp({self.name})"


# =============================================================================
# Equal Operation (CPU fallback)
# =============================================================================

@dataclass
class EqualOp(Op):
    """Equal operation — CPU fallback.

    Rockchip runs this on CPU. We do the same.

    Attributes:
        name: Operation name
        a: First input tensor
        b: Second input tensor
        output: Output tensor (boolean)
    """
    name: str
    a: Tensor
    b: Tensor
    output: Tensor

    def __post_init__(self):
        Op.__init__(self, self.name, [self.a, self.b], [self.output])

    def __repr__(self) -> str:
        return f"EqualOp({self.name})"


# =============================================================================
# Pow Operation (CPU fallback)
# =============================================================================

@dataclass
class PowOp(Op):
    """Pow operation — CPU fallback.

    Rockchip also uses CPU fallback for Pow. Typically appears in
    decomposed LayerNorm (Pow(x, 2) for variance computation).

    Attributes:
        name: Operation name
        base: Base tensor
        exponent: Exponent tensor
        output: Output tensor
    """
    name: str
    base: Tensor
    exponent: Tensor
    output: Tensor

    def __post_init__(self):
        Op.__init__(self, self.name, [self.base, self.exponent], [self.output])

    def __repr__(self) -> str:
        return f"PowOp({self.name})"


# =============================================================================
# Sqrt Operation (CPU fallback)
# =============================================================================

@dataclass
class SqrtOp(Op):
    """Sqrt operation — CPU fallback.

    Rockchip also uses CPU fallback for Sqrt. Typically appears in
    decomposed LayerNorm (sqrt of variance + epsilon).

    Attributes:
        name: Operation name
        input: Input tensor
        output: Output tensor
    """
    name: str
    input: Tensor
    output: Tensor

    def __post_init__(self):
        Op.__init__(self, self.name, [self.input], [self.output])

    def __repr__(self) -> str:
        return f"SqrtOp({self.name})"


# =============================================================================
# Split Operation (CPU fallback)
# =============================================================================

@dataclass
class SplitOp(Op):
    """Split operation — CPU fallback.

    Splits a tensor into multiple parts along an axis.
    Rockchip also uses CPU fallback for Split (especially int64).
    Typically used by torch.chunk in attention blocks.

    Attributes:
        name: Operation name
        input: Input tensor
        outputs: List of output tensors
        axis: Axis along which to split
        split_sizes: Size of each split
    """
    name: str
    input: Tensor
    outputs: list[Tensor]
    axis: int
    split_sizes: tuple[int, ...]

    def __post_init__(self):
        Op.__init__(self, self.name, [self.input], self.outputs)

    def __repr__(self) -> str:
        return f"SplitOp({self.name}, axis={self.axis}, sizes={self.split_sizes})"


# =============================================================================
# Module Exports
# =============================================================================

__all__ = [
    # Base class
    'Op',

    # Ops
    'MatmulOp',
    'ElementwiseOp',
    'ReduceMeanOp',
    'ReduceSumOp',
    'ShapeOp',
    'LayerNormOp',
    'RMSNormOp',
    'SkipRMSNormOp',
    'CastOp',
    'Conv2DOp',
    'MaxPoolOp',
    'ConcatOp',
    'SigmoidOp',
    'SigmoidCpuOp',
    'SiLUOp',
    'RoPEOp',
    'RotaryEmbeddingOp',
    'SoftmaxOp',
    'GroupQueryAttentionOp',
    'TransposeOp',
    'SliceOp',
    'GatherOp',
    'ScatterNDOp',
    'WhereOp',
    'EqualOp',
    'PowOp',
    'SqrtOp',
    'SplitOp',

    # Precision
    'Precision',
    'SUPPORTED_PRECISIONS',
    'validate_precision',
]
