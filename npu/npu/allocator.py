# SPDX-License-Identifier: GPL-3.0-or-later
"""Buffer allocation for NPU tensor handles."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .graph import NpuGraph
    from .abstract import AbstractTask
    from .handles import TensorHandle


@dataclass
class LivenessAnalyzer:
    """Analyzes tensor liveness in NpuGraph.

    Determines first_use and last_use for each TensorHandle by traversing
    the task graph in topological order.
    """

    def analyze(self, npu_graph: 'NpuGraph') -> None:
        """Perform liveness analysis on NPU graph.

        Updates TensorHandle.first_use and TensorHandle.last_use in place.

        Args:
            npu_graph: NpuGraph to analyze
        """
        # Clear existing liveness info
        for handle in npu_graph.tensors.values():
            handle.first_use = None
            handle.last_use = None

        # Traverse tasks in order (already topologically sorted)
        for task in npu_graph.tasks:
            # Record first/last use for inputs
            for handle in task.inputs:
                if handle.first_use is None:
                    handle.first_use = task
                handle.last_use = task

            # Record first/last use for outputs
            for handle in task.outputs:
                if handle.first_use is None:
                    handle.first_use = task
                handle.last_use = task


@dataclass
class Allocator:
    """Allocates DMA buffers for tensor handles.

    Performs liveness analysis and assigns concrete DMA addresses to
    TensorHandles, reusing buffers that are no longer needed.

    Attributes:
        base_addr: Base DMA address for allocations
        alignment: Byte alignment requirement (default: 16 for NPU)
    """
    base_addr: int = 0x10000000  # Default base address (256MB)
    alignment: int = 16

    # Internal state
    current_addr: int = field(init=False)
    allocated: dict[int, tuple['TensorHandle', int, int]] = field(default_factory=dict)  # id -> (handle, addr, size)
    free_list: list[tuple[int, int]] = field(default_factory=list)  # (addr, size)

    def __post_init__(self):
        """Initialize allocator state."""
        self.current_addr = self.base_addr
        self.allocated = {}
        self.free_list = []

    def allocate(self, npu_graph: 'NpuGraph') -> int:
        """Allocate buffers for all tensors in NPU graph.

        Performs liveness analysis and assigns DMA addresses to TensorHandles.

        Args:
            npu_graph: NpuGraph to allocate

        Returns:
            Total allocated size in bytes
        """
        # Step 1: Liveness analysis
        analyzer = LivenessAnalyzer()
        analyzer.analyze(npu_graph)

        # Step 2: Allocate buffers in task order, reusing freed buffers
        for task_index, task in enumerate(npu_graph.tasks):
            # Free buffers whose last_use was a previous task
            self._free_dead_buffers_before_task(task_index, npu_graph.tasks)

            # Allocate inputs that haven't been allocated yet
            for handle in task.inputs:
                handle_id = id(handle)
                if handle_id not in self.allocated:
                    addr = self._allocate_buffer(handle.size_bytes)
                    handle.dma_addr = addr
                    self.allocated[handle_id] = (handle, addr, handle.size_bytes)

            # Allocate outputs
            for handle in task.outputs:
                handle_id = id(handle)
                if handle_id not in self.allocated:
                    addr = self._allocate_buffer(handle.size_bytes)
                    # Assign address to handle
                    handle.dma_addr = addr
                    self.allocated[handle_id] = (handle, addr, handle.size_bytes)

        # Step 3: Allocate graph inputs (tensors with no producer)
        for name in npu_graph.inputs:
            handle = npu_graph.get_tensor(name)
            if handle is not None:
                handle_id = id(handle)
                if handle_id not in self.allocated:
                    addr = self._allocate_buffer(handle.size_bytes)
                    handle.dma_addr = addr
                    self.allocated[handle_id] = (handle, addr, handle.size_bytes)

        # Calculate total size used
        total_size = self.current_addr - self.base_addr
        return total_size

    def _allocate_buffer(self, size: int) -> int:
        """Allocate a buffer of given size.

        First tries to reuse from free_list, then allocates new.

        Args:
            size: Buffer size in bytes

        Returns:
            DMA address of allocated buffer
        """
        # Align size
        aligned_size = (size + self.alignment - 1) // self.alignment * self.alignment

        # Try to reuse from free_list
        for i, (addr, free_size) in enumerate(self.free_list):
            if free_size >= aligned_size:
                # Found a suitable free block
                self.free_list.pop(i)
                return addr

        # Allocate new block
        addr = self.current_addr
        self.current_addr += aligned_size
        return addr

    def _free_dead_buffers(self, task: 'AbstractTask') -> None:
        """Free buffers that are dead before this task.

        Args:
            task: Current task
        """
        # Find handles whose last_use is before this task
        to_free = []
        for handle_id, (handle, addr, size) in self.allocated.items():
            if handle.last_use is not None and self._is_before(handle.last_use, task):
                to_free.append(handle_id)

        # Move to free_list
        for handle_id in to_free:
            handle, addr, size = self.allocated.pop(handle_id)
            self.free_list.append((addr, size))

    def _free_dead_buffers_before_task(self, task_index: int, tasks: list['AbstractTask']) -> None:
        """Free buffers whose last_use is before the given task index.

        Args:
            task_index: Index of current task
            tasks: List of all tasks
        """
        current_task = tasks[task_index]

        # Find handles whose last_use is a previous task
        to_free = []
        for handle_id, (handle, addr, size) in self.allocated.items():
            if handle.last_use is not None:
                # Find index of last_use task
                try:
                    last_use_index = tasks.index(handle.last_use)
                    if last_use_index < task_index:
                        to_free.append(handle_id)
                except ValueError:
                    pass  # Task not in list (shouldn't happen)

        # Move to free_list
        for handle_id in to_free:
            handle, addr, size = self.allocated.pop(handle_id)
            self.free_list.append((addr, size))

    def _is_before(self, task1: 'AbstractTask', task2: 'AbstractTask') -> bool:
        """Check if task1 comes before task2 in execution order.

        Args:
            task1: First task
            task2: Second task

        Returns:
            True if task1 executes before task2
        """
        # Simple check: compare object IDs (assumes tasks are in list order)
        # In practice, we'd pass the task list and use indices
        return id(task1) < id(task2)


@dataclass
class SimpleAllocator:
    """Simplified allocator that just assigns addresses sequentially.

    Does not perform buffer reuse - useful for testing and simple cases.

    Attributes:
        base_addr: Base DMA address for allocations
    """
    base_addr: int = 0x10000000

    def allocate(self, npu_graph: 'NpuGraph') -> int:
        """Allocate buffers sequentially (no reuse).

        Args:
            npu_graph: NpuGraph to allocate

        Returns:
            Total allocated size in bytes
        """
        current_addr = self.base_addr

        # Allocate all tensors
        for handle in npu_graph.tensors.values():
            addr = current_addr
            aligned_size = (handle.size_bytes + 15) // 16 * 16  # 16-byte alignment
            current_addr += aligned_size

            # Set dma_addr
            handle.__dict__['dma_addr'] = addr

        total_size = current_addr - self.base_addr
        return total_size
