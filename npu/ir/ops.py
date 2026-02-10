# SPDX-License-Identifier: GPL-3.0-or-later
"""Operation definitions for the intermediate representation.

Ops represent high-level operations matched from ONNX nodes. They capture
the semantic intent (matmul, elementwise, etc.) without NPU-specific details.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from .tensors import Tensor


class Precision:
    """Data type precision for operations."""
    FP32 = "float32"
    FP16 = "float16"
    INT8 = "int8"
    INT16 = "int16"


# =============================================================================
# Op Base Class
# =============================================================================

class Op(ABC):
    """Abstract base class for operations in the graph.

    Ops are high-level, model-specific representations derived from ONNX nodes
    via pattern matching. They capture semantic intent without NPU-specific
    details like register commands or DMA addresses.

    Subclasses implement specific operation types (MatmulOp, ElementwiseOp, etc.)
    and provide the to_task() method to lower to NPU-specific AbstractTasks.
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

    @abstractmethod
    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask | list[AbstractTask]':
        """Lower this Op to an AbstractTask (or list of tasks).

        Args:
            ctx: Compiler context (configuration, metadata, etc.)

        Returns:
            AbstractTask for NPU execution, or list of AbstractTasks for
            ops that require multiple tasks (e.g., N-tiling for matmul).

        Raises:
            NotImplementedError: If lowering not implemented for this op
        """
        pass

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

    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask | list[AbstractTask]':
        """Lower to AbstractMatmulTask(s).

        Returns a single task for N <= 8192, or multiple tasks for N > 8192
        (N-tiling required). When bias is set, appends an EW Add task.
        """
        from npu.npu.abstract import AbstractMatmulTask, AbstractElementwiseTask

        # NPU_MAX_N_PER_SUBMIT = 8192 (from rknpu-py hardware limits)
        MAX_N_PER_TILE = 8192

        # Single task case: N <= 8192
        if self.N <= MAX_N_PER_TILE:
            compute_task = AbstractMatmulTask(
                op_name=self.name,
                M=self.M,
                K=self.K,
                N=self.N,
                precision=self.precision,
                relu=self.relu,
                N_tile=None,
                is_ntile=False,
                n_offset=0,
            )
            tasks = [compute_task]
        else:
            # N-tiling case: N > 8192 - create multiple tasks
            tasks = []
            n_offset = 0
            tile_idx = 0

            while n_offset < self.N:
                # Calculate tile size (max 8192)
                N_tile = min(self.N - n_offset, MAX_N_PER_TILE)

                # Create task for this tile
                task = AbstractMatmulTask(
                    op_name=f"{self.name}_tile{tile_idx}",
                    M=self.M,
                    K=self.K,
                    N=self.N,  # Original full N
                    precision=self.precision,
                    relu=self.relu,
                    N_tile=N_tile,
                    is_ntile=True,
                    n_offset=n_offset,
                )
                tasks.append(task)

                # Move to next tile
                n_offset += N_tile
                tile_idx += 1

        # Bias addition task (EW Add in-place)
        if self.bias is not None:
            bias_task = AbstractElementwiseTask(
                op_name=f"{self.name}_bias",
                op_type="Add",
                n_inputs=2,
                shape=self.C.shape,
            )
            # Annotate with per-task tensor connections for the lowering pass.
            # The bias EW task reads from the compute output and the bias vector,
            # and writes back to the compute output (in-place).
            bias_task._ir_inputs = [self.C, self.bias]
            bias_task._ir_outputs = [self.C]
            tasks.append(bias_task)

        return tasks if len(tasks) > 1 else tasks[0]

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
    """
    name: str
    op_type: str  # e.g., "Add", "Mul", "Sigmoid", "Tanh", "ReLU"
    inputs: list[Tensor]
    output: Tensor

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

    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask':
        """Lower to AbstractElementwiseTask."""
        from npu.npu.abstract import AbstractElementwiseTask
        return AbstractElementwiseTask(
            op_name=self.name,
            op_type=self.op_type,
            n_inputs=self.n_inputs,
            shape=self.shape,
        )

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

    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask':
        """Lower to AbstractReduceMeanTask."""
        from npu.npu.abstract import AbstractReduceMeanTask
        return AbstractReduceMeanTask(
            op_name=self.name,
            shape=self.input.shape,
            axes=self.axes,
            keepdims=self.keepdims,
        )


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

    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask':
        """Lower to AbstractLayerNormTask."""
        from npu.npu.abstract import AbstractLayerNormTask
        return AbstractLayerNormTask(
            op_name=self.name,
            shape=self.input.shape,
            normalized_shape=self.normalized_shape,
            eps=self.eps,
        )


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

    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask':
        """Lower to AbstractCastTask."""
        from npu.npu.abstract import AbstractCastTask
        return AbstractCastTask(
            op_name=self.name,
            shape=self.input.shape,
            from_type=str(self.input.dtype),
            to_type=str(self.to_type),
        )


# =============================================================================
# Convolution Operations (Future)
# =============================================================================

@dataclass
class Conv2DOp(Op):
    """2D Convolution operation (Mode 6 — direct spatial convolution).

    The CNA reads input in [C/8, H, W, 8] layout and performs convolution
    internally. Output is FP16 in [N/8, M_padded, 1, 8] layout.

    Attributes:
        name: Operation name
        input: Input tensor (shape: [H, W, C])
        weight: Weight tensor (shape: [N, C, kH, kW])
        output: Output tensor (shape: [H_out, W_out, N])
        kernel_size: (kH, kW)
        strides: (sH, sW) — must be equal
        padding: "valid" (no padding) or "same" (not supported yet)
        relu: Whether to apply ReLU activation
    """
    name: str
    input: Tensor
    weight: Tensor
    output: Tensor
    kernel_size: tuple[int, int]
    strides: tuple[int, int]
    padding: str
    relu: bool = False
    bias: Tensor | None = None

    def __post_init__(self):
        inputs = [self.input, self.weight]
        if self.bias is not None:
            inputs.append(self.bias)
        Op.__init__(self, self.name, inputs, [self.output])

    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask | list[AbstractTask]':
        """Lower to AbstractConv2DTask, optionally followed by bias EW task."""
        from npu.npu.abstract import AbstractConv2DTask, AbstractElementwiseTask

        # Extract dimensions from tensor shapes
        # Input: [H, W, C]
        inp_shape = self.input.shape
        H, W, C = inp_shape

        # Weight: [N, C, kH, kW]
        w_shape = self.weight.shape
        N = w_shape[0]

        kH, kW = self.kernel_size
        stride = self.strides[0]  # must be equal

        compute_task = AbstractConv2DTask(
            op_name=self.name,
            C=C,
            H=H,
            W=W,
            N=N,
            kH=kH,
            kW=kW,
            stride=stride,
            padding=0,
            relu=self.relu,
        )

        if self.bias is None:
            return compute_task

        # Bias addition task (EW Add in-place)
        bias_task = AbstractElementwiseTask(
            op_name=f"{self.name}_bias",
            op_type="Add",
            n_inputs=2,
            shape=self.output.shape,
        )
        # Per-task tensor connections for the lowering pass
        bias_task._ir_inputs = [self.output, self.bias]
        bias_task._ir_outputs = [self.output]
        return [compute_task, bias_task]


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
    'LayerNormOp',
    'CastOp',
    'Conv2DOp',

    # Precision
    'Precision',
]
