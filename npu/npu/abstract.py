# SPDX-License-Identifier: GPL-3.0-or-later
"""Abstract tasks: NPU-specific but address-agnostic.

AbstractTasks represent NPU operations without concrete memory addresses.
They can be optimized, fused, and transformed before lowering to concrete Tasks.
"""

from dataclasses import dataclass
from abc import ABC
from typing import TYPE_CHECKING
import numpy as np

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

    def fix_tensor_sizes(self):
        """Fix tensor sizes for NPU layout alignment.

        This must be called after TensorHandles are connected to the task.
        Matmul uses special layouts:
        - Input A (M×K): feature layout [K_aligned/8, Mp, 1, 8]
        - Input B (K×N): weight layout [K_aligned/16, N_aligned/16, 16, 16]
        - Output C (M×N): feature layout [N_aligned/4, Mp, 1, 4] (FP32 output)

        Where:
            Mp = pad_m(M) (M if M<=1, else next multiple of 4)
            K_aligned = align_up(K, 32)
            N_aligned = align_up(N, 16)
        """
        # Helper functions
        def align_up(val, align):
            return ((val + align - 1) // align) * align

        def pad_m(M):
            if M <= 1:
                return M
            return ((M + 3) // 4) * 4

        # Aligned dimensions
        Mp = pad_m(self.M)
        K_aligned = align_up(self.K, 32)
        N_aligned = align_up(self.N, 16)

        # Dtype sizes
        dtype_sizes = {"float32": 4, "float16": 2, "int32": 4, "int16": 2, "int8": 1, "uint8": 1}
        dtype = "float16"  # Default
        if self.inputs:
            dtype = self.inputs[0].dtype
        elif self.outputs:
            dtype = self.outputs[0].dtype

        # Fix input A size (M×K -> Mp×K_aligned)
        if len(self.inputs) >= 1 and self.inputs[0].shape == (self.M, self.K):
            dtype_size = dtype_sizes.get(self.inputs[0].dtype, 2)
            self.inputs[0].size_bytes = Mp * K_aligned * dtype_size

        # Fix input B size (K×N -> K_aligned×N_aligned)
        if len(self.inputs) >= 2 and self.inputs[1].shape == (self.K, self.N):
            dtype_size = dtype_sizes.get(self.inputs[1].dtype, 2)
            self.inputs[1].size_bytes = K_aligned * N_aligned * dtype_size

        # Fix output C size (M×N -> Mp×N_aligned)
        if self.outputs and self.outputs[0].shape == (self.M, self.N):
            # Matmul output is FP32
            dtype_size = 4  # FP32
            self.outputs[0].size_bytes = Mp * N_aligned * dtype_size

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

    def fix_tensor_sizes(self):
        """Fix tensor sizes for H alignment.

        This must be called after TensorHandles are connected to the task.
        Elementwise uses transposed feature layout where H becomes channels
        and must be aligned to 8 (C2 = 8 for FP16).
        """
        if len(self.shape) == 2:  # [H, C] format
            H, C = self.shape
            H_aligned = ((H + 7) // 8) * 8

            # Get dtype size from first tensor
            dtype_sizes = {"float32": 4, "float16": 2, "int32": 4, "int16": 2, "int8": 1, "uint8": 1}
            # Try to get dtype from first tensor
            dtype = "float16"  # Default
            if self.inputs:
                dtype = self.inputs[0].dtype
            elif self.outputs:
                dtype = self.outputs[0].dtype
            dtype_size = dtype_sizes.get(dtype, 2)

            # Update input and output tensor sizes to account for alignment padding
            for tensor in self.inputs + self.outputs:
                if tensor.shape == self.shape:
                    tensor.size_bytes = H_aligned * C * dtype_size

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
# Abstract ReduceMean Task
# ==============================================================================

@dataclass
class AbstractReduceMeanTask(AbstractTask):
    """Abstract reduce mean operation task.

    Computes mean over specified axes, reducing dimensionality.

    Attributes:
        op_name: Operation name
        shape: Input tensor shape
        axes: Axes to reduce over
        keepdims: Whether to keep reduced dimensions (with size 1)
    """
    op_name: str
    shape: tuple[int, ...]
    axes: tuple[int, ...]
    keepdims: bool = True

    allow_fuse: bool = False  # Reduction ops generally don't fuse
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
    def output_size(self) -> int:
        """Compute output size after reduction."""
        if self.keepdims:
            result = list(self.shape)
            for axis in self.axes:
                result[axis] = 1
            return int(np.prod(result))
        else:
            result = [s for i, s in enumerate(self.shape) if i not in self.axes]
            return int(np.prod(result)) if result else 1

    def __repr__(self) -> str:
        axes_str = ",".join(str(a) for a in self.axes)
        return f"AbstractReduceMeanTask({self.op_name}, axes=[{axes_str}], keepdims={self.keepdims})"


# =============================================================================
# Abstract LayerNorm Task
# ==============================================================================

@dataclass
class AbstractLayerNormTask(AbstractTask):
    """Abstract layer normalization task.

    Normalizes over specified dimensions (usually the last N dims).
    Composed of multiple primitive operations.

    Attributes:
        op_name: Operation name
        shape: Input tensor shape
        normalized_shape: Shape of dimensions to normalize over
        eps: Small constant for numerical stability
    """
    op_name: str
    shape: tuple[int, ...]
    normalized_shape: tuple[int, ...]
    eps: float = 1e-5

    allow_fuse: bool = False  # Complex operation, doesn't fuse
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

    def __repr__(self) -> str:
        norm_str = "×".join(str(d) for d in self.normalized_shape)
        return f"AbstractLayerNormTask({self.op_name}, norm_shape=[{norm_str}], eps={self.eps})"


# =============================================================================
# Abstract Cast Task
# ==============================================================================

@dataclass
class AbstractCastTask(AbstractTask):
    """Abstract type conversion task.

    Converts tensor from one data type to another (e.g., FP16 ↔ FP32).

    Attributes:
        op_name: Operation name
        shape: Tensor shape (unchanged by cast)
        from_type: Source data type (string like "float16")
        to_type: Target data type (string like "float32")
    """
    op_name: str
    shape: tuple[int, ...]
    from_type: str
    to_type: str

    allow_fuse: bool = True  # Casts can fuse with adjacent ops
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

    def __repr__(self) -> str:
        return f"AbstractCastTask({self.op_name}, {self.from_type}→{self.to_type})"


# =============================================================================
# Module Exports
# =============================================================================

__all__ = [
    'Precision',
    'AbstractTask',
    'AbstractMatmulTask',
    'AbstractElementwiseTask',
    'AbstractReduceMeanTask',
    'AbstractLayerNormTask',
    'AbstractCastTask',
]
