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
    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask':
        """Lower this Op to an AbstractTask.

        Args:
            ctx: Compiler context (configuration, metadata, etc.)

        Returns:
            AbstractTask for NPU execution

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

    def __post_init__(self):
        # Call parent init with our attributes
        Op.__init__(self, self.name, [self.A, self.B], [self.C])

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

    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask':
        """Lower to AbstractMatmulTask."""
        from npu.npu.abstract import AbstractMatmulTask

        # Apply N-tiling if N > 16384 (RKLLM behavior)
        N_tile = None
        is_ntile = False
        n_offset = 0

        if self.N > 16384:
            # Split N dimension into tiles of max 16384
            N_tile = 16384
            is_ntile = True
            # Note: For multi-tile, we'd create multiple tasks here
            # For now, just mark as tiled
            n_offset = 0  # First tile

        return AbstractMatmulTask(
            op_name=self.name,
            M=self.M,
            K=self.K,
            N=self.N,
            precision=self.precision,
            relu=self.relu,
            N_tile=N_tile,
            is_ntile=is_ntile,
            n_offset=n_offset,
        )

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
# Convolution Operations (Future)
# =============================================================================

@dataclass
class Conv2DOp(Op):
    """2D Convolution operation.

    Implemented as 1x1 convolutions in NPU (depthwise separable).

    Note: Not implemented yet - placeholder for future work.
    """
    name: str
    input: Tensor
    weight: Tensor
    output: Tensor
    kernel_size: tuple[int, int]
    strides: tuple[int, int]
    padding: str

    def __post_init__(self):
        Op.__init__(self, self.name, [self.input, self.weight], [self.output])

    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask':
        raise NotImplementedError("Conv2D lowering not implemented yet")


# =============================================================================
# Module Exports
# =============================================================================

__all__ = [
    # Base class
    'Op',

    # Ops
    'MatmulOp',
    'ElementwiseOp',
    'Conv2DOp',

    # Precision
    'Precision',
]
