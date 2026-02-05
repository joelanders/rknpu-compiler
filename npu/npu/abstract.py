# SPDX-License-Identifier: GPL-3.0-or-later
"""Abstract tasks: NPU-specific but address-agnostic.

AbstractTasks represent NPU operations without concrete memory addresses.
They can be optimized, fused, and transformed before lowering to concrete Tasks.
"""

from dataclasses import dataclass
from abc import ABC
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .handles import TensorHandle


# =============================================================================
# Precision Enum
# =============================================================================

class Precision:
    """Data type precision for NPU operations."""
    FP32 = "float32"
    FP16 = "float16"
    INT8 = "int8"


# =============================================================================
# Abstract Task Base Class
# =============================================================================

class AbstractTask(ABC):
    """Abstract NPU task without concrete addresses.

    AbstractTasks represent NPU operations (matmul, elementwise, etc.) with
    all parameters known (M, K, N, shapes, etc.) but without DMA addresses
    patched in yet. This allows optimization passes to manipulate tasks
    before address allocation.

    Attributes:
        op_name: Name of the operation this task executes
        inputs: List of input tensor handles
        outputs: List of output tensor handles
        allow_fuse: Whether this task can fuse with successor (for optimization)
    """

    def __init__(
        self,
        op_name: str,
        inputs: list['TensorHandle'],
        outputs: list['TensorHandle'],
        allow_fuse: bool = True,
    ):
        self.op_name = op_name
        self.inputs = inputs
        self.outputs = outputs
        self.allow_fuse = allow_fuse

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.op_name})"


# =============================================================================
# Abstract MatMul Task
# =============================================================================

@dataclass
class AbstractMatmulTask(AbstractTask):
    """Abstract matrix multiplication task.

    Represents C = A @ B + C with optional ReLU activation. All dimensions
    are known but DMA addresses are not yet assigned.

    Attributes:
        op_name: Operation name
        M: Batch/sequence dimension (output rows)
        K: Inner dimension (must match A.columns == B.rows)
        N: Output/features dimension (output columns)
        precision: Data type precision (FP16, INT8, etc.)
        relu: Whether to apply ReLU activation
        M_tile: M dimension after tiling (None if no tiling)
        N_tile: N dimension after tiling (None if no tiling)
        is_ntile: True if this task is a result of N-tiling
        n_offset: Offset in N dimension (for N-tiled tasks)
    """
    op_name: str
    M: int
    K: int
    N: int
    precision: str = Precision.FP16
    relu: bool = False
    M_tile: int | None = None
    N_tile: int | None = None
    is_ntile: bool = False
    n_offset: int = 0

    # Allow fusion by default (can be disabled)
    allow_fuse: bool = True

    # Don't include in dataclass fields
    inputs: list['TensorHandle'] = None
    outputs: list['TensorHandle'] = None

    def __post_init__(self):
        # Initialize AbstractTask base
        AbstractTask.__init__(
            self,
            op_name=self.op_name,
            inputs=[],
            outputs=[],
            allow_fuse=self.allow_fuse,
        )

    @property
    def is_tiled(self) -> bool:
        """Whether this task has been tiled (M or N split)."""
        return self.M_tile is not None or self.N_tile is not None

    def __repr__(self) -> str:
        """String representation with dimensions."""
        act = "ReLU" if self.relu else "linear"
        tiled = " (tiled)" if self.is_tiled else ""
        return f"AbstractMatmulTask({self.op_name}, M={self.M}, K={self.K}, N={self.N}, {act}{tiled})"


# =============================================================================
# Abstract Elementwise Task
# =============================================================================

@dataclass
class AbstractElementwiseTask(AbstractTask):
    """Abstract elementwise operation task.

    Represents elementwise operations (Add, Mul, Sigmoid, etc.) applied
    pointwise to tensor(s).

    Attributes:
        op_name: Operation name
        op_type: Type of elementwise operation
        n_inputs: Number of inputs (1 for unary, 2 for binary)
        shape: Shape of input/output tensors
    """
    op_name: str
    op_type: str  # e.g., "Add", "Mul", "Sigmoid", "Tanh", "ReLU"
    n_inputs: int
    shape: tuple[int, ...]

    # Elementwise ops can usually be fused
    allow_fuse: bool = True

    # Don't include in dataclass fields
    inputs: list['TensorHandle'] = None
    outputs: list['TensorHandle'] = None

    def __post_init__(self):
        AbstractTask.__init__(
            self,
            op_name=self.op_name,
            inputs=[],
            outputs=[],
            allow_fuse=self.allow_fuse,
        )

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
        return f"AbstractElementwiseTask({self.op_name}, {self.op_type}, shape=[{shape_str}])"


# =============================================================================
# Module Exports
# =============================================================================

__all__ = [
    'Precision',
    'AbstractTask',
    'AbstractMatmulTask',
    'AbstractElementwiseTask',
]
