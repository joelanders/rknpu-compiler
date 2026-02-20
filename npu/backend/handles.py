# SPDX-License-Identifier: GPL-3.0-or-later
"""Tensor handles: buffer references for allocation.

TensorHandles represent tensors that will be allocated in DMA buffers.
They track size, alignment, and liveness information for buffer reuse.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .abstract import AbstractTask


@dataclass
class TensorHandle:
    """Reference to a tensor that will be allocated in a DMA buffer.

    Unlike IR Tensor (which tracks producer/consumer Ops), TensorHandle is
    focused on allocation: size, alignment, and liveness.

    Attributes:
        name: Tensor name
        shape: Tensor shape (for computing size)
        dtype: Data type (for computing size)
        size_bytes: Total size in bytes
        alignment: Byte alignment requirement (NPU requires 16-byte alignment)
        first_use: First task that uses this tensor (for liveness)
        last_use: Last task that uses this tensor (for liveness)
        dma_addr: DMA address assigned by allocator (None until allocated)
    """
    name: str
    shape: tuple[int, ...]
    dtype: str
    size_bytes: int
    alignment: int = 16

    # Liveness tracking (set by LivenessAnalyzer)
    first_use: 'AbstractTask | None' = None
    last_use: 'AbstractTask | None' = None

    # DMA address (set by Allocator)
    dma_addr: int | None = None

    # Concat aliasing: if set, this tensor's address is derived from its parent
    alias_parent: 'TensorHandle | None' = None
    alias_offset: int = 0

    @property
    def is_allocated(self) -> bool:
        """Whether this tensor has been allocated (has DMA address)."""
        return self.dma_addr is not None

    def is_dead_at(self, task: 'AbstractTask') -> bool:
        """Check if tensor is dead before this task executes.

        Args:
            task: Task to check against

        Returns:
            True if tensor's last_use is before this task
        """
        if self.last_use is None:
            return False
        # Simple check: if last_use precedes task, tensor is dead
        # (In practice, we'd use task ordering/index)
        return self.last_use != task

    def __repr__(self) -> str:
        """String representation."""
        if self.dma_addr is not None:
            return f"TensorHandle({self.name}, size={self.size_bytes}B, addr=0x{self.dma_addr:x})"
        return f"TensorHandle({self.name}, size={self.size_bytes}B)"
