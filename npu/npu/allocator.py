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
    base_addr: int = 0xDEAD0000  # Must match compiled.py BASE (avoids config value collision)
    alignment: int = 16
    kv_arena_size: int = 0  # Extra persistent bytes reserved after tensor allocations.

    # Internal state
    current_addr: int = field(init=False)
    kv_arena_addr: int | None = field(default=None, init=False)
    allocated: dict[int, tuple['TensorHandle', int, int]] = field(default_factory=dict)  # id -> (handle, addr, size)
    free_list: list[tuple[int, int]] = field(default_factory=list)  # (addr, size)

    def __post_init__(self):
        """Initialize allocator state."""
        self.current_addr = self.base_addr
        self.kv_arena_addr = None
        self.allocated = {}
        self.free_list = []

    def allocate(self, npu_graph: 'NpuGraph') -> int:
        """Allocate buffers for all tensors in NPU graph.

        Performs liveness analysis and assigns DMA addresses to TensorHandles.
        Graph inputs (host-written tensors like weights, biases, user inputs)
        are allocated first in a separate region so their data is never
        overwritten by intermediate tensor reuse.

        Args:
            npu_graph: NpuGraph to allocate

        Returns:
            Total allocated size in bytes
        """
        # Step 1: Liveness analysis
        analyzer = LivenessAnalyzer()
        analyzer.analyze(npu_graph)

        # Step 1b: Resolve concat aliases — set DMA addresses from parent
        for handle in npu_graph.tensors.values():
            if handle.alias_parent is not None:
                # Will be resolved after parent is allocated
                pass

        # Step 2: Identify residual source tensor handles — these must not
        # be reused.  The NPU DPU_RDMA pipeline has a coherency hazard when
        # a residual source buffer is later reused as a WDMA destination at
        # an adjacent address.
        residual_source_ids: set[int] = set()
        for task in npu_graph.tasks:
            if getattr(task, 'has_residual', False):
                res_idx = 3 if getattr(task, 'has_bias', False) else 2
                if len(task.inputs) > res_idx:
                    residual_source_ids.add(id(task.inputs[res_idx]))

        # Step 2b: Identify external constants — tensors used as task inputs
        # but never produced as any task's output.  These are weight matrices,
        # pre-broadcast constants, etc. that are packed once at compile time
        # and must persist throughout execution.
        produced_ids: set[int] = set()
        consumed_ids: set[int] = set()
        for task in npu_graph.tasks:
            for h in task.outputs:
                produced_ids.add(id(h))
            for h in task.inputs:
                consumed_ids.add(id(h))
        external_constant_ids = consumed_ids - produced_ids

        # Step 3: Allocate graph inputs AND external constants first
        # (host-written, must persist — cannot be reused by intermediates)
        graph_input_ids: set[int] = set()
        for name in npu_graph.inputs:
            handle = npu_graph.get_tensor(name)
            if handle is not None:
                handle_id = id(handle)
                graph_input_ids.add(handle_id)
                if handle_id not in self.allocated:
                    addr = self._allocate_buffer(handle.size_bytes)
                    handle.dma_addr = addr
                    self.allocated[handle_id] = (handle, addr, handle.size_bytes)

        # Also allocate external constants (weights not in graph.inputs)
        for task in npu_graph.tasks:
            for h in task.inputs:
                handle_id = id(h)
                if handle_id in external_constant_ids and handle_id not in self.allocated:
                    addr = self._allocate_buffer(h.size_bytes)
                    h.dma_addr = addr
                    self.allocated[handle_id] = (h, addr, h.size_bytes)
                    graph_input_ids.add(handle_id)

        # Step 3a: Identify graph output handles — must persist for readback
        graph_output_ids: set[int] = set()
        for name in npu_graph.outputs:
            handle = npu_graph.get_tensor(name)
            if handle is not None:
                graph_output_ids.add(id(handle))

        # Protected: graph inputs + graph outputs + residual sources
        protected_ids = graph_input_ids | graph_output_ids | residual_source_ids

        # Step 3b: Identify concat alias parents — must not be reused
        alias_parent_ids: set[int] = set()
        for handle in npu_graph.tensors.values():
            if handle.alias_parent is not None:
                alias_parent_ids.add(id(handle.alias_parent))
        protected_ids = protected_ids | alias_parent_ids

        # Step 4: Allocate intermediate/output buffers in task order,
        # reusing freed buffers.  Protected tensors are never freed.
        for task_index, task in enumerate(npu_graph.tasks):
            self._free_dead_buffers_before_task(
                task_index, npu_graph.tasks, protected_ids)

            # Allocate inputs that haven't been allocated yet
            for handle in task.inputs:
                handle_id = id(handle)
                if handle_id not in self.allocated and handle.alias_parent is None:
                    addr = self._allocate_buffer(handle.size_bytes)
                    handle.dma_addr = addr
                    self.allocated[handle_id] = (handle, addr, handle.size_bytes)

            # Allocate outputs
            for handle in task.outputs:
                handle_id = id(handle)
                if handle_id not in self.allocated and handle.alias_parent is None:
                    addr = self._allocate_buffer(handle.size_bytes)
                    handle.dma_addr = addr
                    self.allocated[handle_id] = (handle, addr, handle.size_bytes)

        # Step 5: Resolve concat aliases — set DMA addresses from parent
        for handle in npu_graph.tensors.values():
            if handle.alias_parent is not None:
                parent = handle.alias_parent
                if parent.dma_addr is not None:
                    handle.dma_addr = parent.dma_addr + handle.alias_offset
                    self.allocated[id(handle)] = (handle, handle.dma_addr, handle.size_bytes)

        # Step 6: Reserve persistent KV arena region (optional).
        if self.kv_arena_size > 0:
            aligned_kv = ((self.kv_arena_size + self.alignment - 1) // self.alignment) * self.alignment
            self.kv_arena_addr = self.current_addr
            self.current_addr += aligned_kv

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

    def _free_dead_buffers_before_task(self, task_index: int,
                                       tasks: list['AbstractTask'],
                                       protected_ids: set[int] | None = None) -> None:
        """Free buffers whose last_use is before the given task index.

        Args:
            task_index: Index of current task
            tasks: List of all tasks
            protected_ids: Handle IDs that must never be freed (graph inputs)
        """
        # Find handles whose last_use is a previous task
        to_free = []
        for handle_id, (handle, addr, size) in self.allocated.items():
            if protected_ids and handle_id in protected_ids:
                continue  # Never free graph inputs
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



@dataclass
class SimpleAllocator:
    """Simplified allocator that just assigns addresses sequentially.

    Does not perform buffer reuse - useful for testing and simple cases.

    Attributes:
        base_addr: Base DMA address for allocations
    """
    base_addr: int = 0xDEAD0000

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
