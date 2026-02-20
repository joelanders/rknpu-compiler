# SPDX-License-Identifier: GPL-3.0-or-later
"""Lowering context: tracks state during Op→AbstractTask lowering."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from npu.ir.graph import OpGraph
    from npu.ir.tensors import Tensor
    from npu.backend.abstract import AbstractTask
    from npu.backend.graph import NpuGraph
    from npu.backend.handles import TensorHandle


@dataclass
class LoweringContext:
    """Context for lowering OpGraph to NpuGraph.

    Tracks the mapping from IR Tensors to NPU TensorHandles, the NpuGraph
    being built, and any compiler configuration.

    Attributes:
        npu_graph: The NpuGraph being constructed
        tensor_map: Map from tensor name to TensorHandle
        config: Compiler configuration (precision, optimization level, etc.)
    """
    npu_graph: 'NpuGraph'
    tensor_map: dict[str, 'TensorHandle'] = field(default_factory=dict)
    config: dict = field(default_factory=dict)

    def get_or_create_handle(self, tensor: 'Tensor') -> 'TensorHandle':
        """Get existing TensorHandle or create new one.

        Args:
            tensor: IR Tensor to get/create handle for

        Returns:
            TensorHandle for this tensor
        """
        from npu.backend.handles import TensorHandle

        # Use tensor name as key (Tensor objects are unhashable)
        name = tensor.name
        if name in self.tensor_map:
            return self.tensor_map[name]

        # Compute size from shape and dtype
        size_bytes = _compute_size_bytes(tensor.shape, tensor.dtype)

        handle = TensorHandle(
            name=tensor.name,
            shape=tensor.shape,
            dtype=tensor.dtype,
            size_bytes=size_bytes,
            alignment=16,  # NPU requires 16-byte alignment
        )

        self.tensor_map[name] = handle
        self.npu_graph.add_tensor(handle)
        return handle

    def add_task(self, task: 'AbstractTask') -> None:
        """Add a task to the NPU graph.

        Args:
            task: AbstractTask to add
        """
        self.npu_graph.add_task(task)


def _compute_size_bytes(shape: tuple[int, ...], dtype: str) -> int:
    """Compute tensor size in bytes.

    Args:
        shape: Tensor shape
        dtype: Data type (e.g., "float32", "float16", "int8")

    Returns:
        Size in bytes
    """
    dtype_sizes = {
        "float32": 4,
        "float16": 2,
        "int32": 4,
        "int16": 2,
        "int8": 1,
        "uint8": 1,
    }

    size_per_element = dtype_sizes.get(dtype, 4)  # Default to 4 bytes
    num_elements = 1
    for dim in shape:
        num_elements *= dim

    return num_elements * size_per_element
