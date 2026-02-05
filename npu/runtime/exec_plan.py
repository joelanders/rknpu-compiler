# SPDX-License-Identifier: GPL-3.0-or-later
"""Execution plan: concrete Tasks with DMA addresses resolved."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from ..hardware import Task
    from ..npu.handles import TensorHandle


@dataclass
class ExecPlan:
    """Concrete execution plan with all DMA addresses resolved.

    An ExecPlan contains a list of hardware Tasks with RegCmds that have
    concrete DMA addresses patched in. It's ready to be executed by the
    NPU driver.

    Attributes:
        tasks: List of hardware Tasks in execution order
        regcmd_buffer: Packed RegCmd buffer for DMA upload
        total_regcmds: Total number of RegCmds across all tasks
        base_addr: Base DMA address for allocations
        metadata: Execution metadata (task names, dependencies, etc.)
    """
    tasks: list['Task'] = field(default_factory=list)
    regcmd_buffer: bytes = b''
    total_regcmds: int = 0
    base_addr: int = 0x10000000
    metadata: dict = field(default_factory=dict)

    def add_task(self, task: 'Task', name: str = '') -> None:
        """Add a task to the execution plan.

        Args:
            task: Hardware Task to add
            name: Optional task name for debugging
        """
        self.tasks.append(task)
        self.total_regcmds += len(task.regcmds)

        if name:
            self.metadata[f'task_{len(self.tasks) - 1}'] = name

    def pack_regcmds(self) -> None:
        """Pack all RegCmds into a buffer for DMA upload.

        Creates a flat buffer of 64-bit RegCmd values that can be
        directly uploaded to the NPU's register command DMA buffer.
        """
        from ..hardware import pack_regcmds

        all_regcmds = []
        for task in self.tasks:
            all_regcmds.extend(task.regcmds)

        self.regcmd_buffer = pack_regcmds(all_regcmds)

    def get_task_info(self, index: int) -> dict:
        """Get metadata for a task by index.

        Args:
            index: Task index

        Returns:
            Dictionary with task metadata
        """
        if index < 0 or index >= len(self.tasks):
            raise IndexError(f"Task index {index} out of range [0, {len(self.tasks)})")

        info = {
            'index': index,
            'num_regcmds': len(self.tasks[index].regcmds),
            'enable_mask': self.tasks[index].enable_mask,
            'int_mask': self.tasks[index].int_mask,
        }

        # Add name if available
        task_key = f'task_{index}'
        if task_key in self.metadata:
            info['name'] = self.metadata[task_key]

        return info

    def __repr__(self) -> str:
        """String representation."""
        return (f"ExecPlan(tasks={len(self.tasks)}, "
                f"regcmds={self.total_regcmds}, "
                f"buffer_size={len(self.regcmd_buffer)}B)")


@dataclass
class ExecPlanBuilder:
    """Builds an ExecPlan from an NpuGraph with allocated TensorHandles.

    The ExecPlanBuilder takes an NpuGraph with AbstractTasks and TensorHandles
    (which have DMA addresses assigned by the Allocator) and generates a
    concrete ExecPlan with hardware Tasks.

    Attributes:
        base_addr: Base DMA address (should match Allocator's base_addr)
    """
    base_addr: int = 0x10000000

    def build(self, npu_graph, regcmd_generator) -> ExecPlan:
        """Build an ExecPlan from an NpuGraph.

        Args:
            npu_graph: NpuGraph with allocated TensorHandles
            regcmd_generator: RegCmdGenerator instance

        Returns:
            ExecPlan ready for execution
        """
        from ..npu.abstract import AbstractMatmulTask, AbstractElementwiseTask

        plan = ExecPlan(base_addr=self.base_addr)

        # Generate hardware tasks for each abstract task
        for task_index, abstract_task in enumerate(npu_graph.tasks):
            hw_task = self._build_hw_task(abstract_task, npu_graph, regcmd_generator)

            # Get task name from metadata or use generic name
            task_name = getattr(abstract_task, 'op_name', f'task_{task_index}')

            plan.add_task(hw_task, task_name)

        # Pack RegCmds into buffer
        plan.pack_regcmds()

        return plan

    def _build_hw_task(self, abstract_task, npu_graph, regcmd_generator):
        """Build a hardware Task from an AbstractTask.

        Args:
            abstract_task: AbstractTask to lower
            npu_graph: NpuGraph with TensorHandles
            regcmd_generator: RegCmdGenerator instance

        Returns:
            Hardware Task
        """
        from ..npu.abstract import AbstractMatmulTask, AbstractElementwiseTask

        if isinstance(abstract_task, AbstractMatmulTask):
            return self._build_matmul_task(abstract_task, npu_graph, regcmd_generator)
        elif isinstance(abstract_task, AbstractElementwiseTask):
            return self._build_elementwise_task(abstract_task, npu_graph, regcmd_generator)
        else:
            raise ValueError(f"Unsupported task type: {type(abstract_task)}")

    def _build_matmul_task(self, abstract_task, npu_graph, regcmd_generator):
        """Build hardware Task for matmul.

        Args:
            abstract_task: AbstractMatmulTask
            npu_graph: NpuGraph with TensorHandles
            regcmd_generator: RegCmdGenerator instance

        Returns:
            Hardware Task for matmul
        """
        # Get input/output handles
        input_a = abstract_task.inputs[0]
        input_b = abstract_task.inputs[1]
        output_c = abstract_task.outputs[0]

        # Generate hardware task with RegCmds
        hw_task = regcmd_generator.generate_matmul(
            abstract_task,
            input_a,
            input_b,
            output_c,
        )

        # Patch DMA addresses into RegCmds
        self._patch_dma_addresses(hw_task, [input_a, input_b, output_c])

        return hw_task

    def _build_elementwise_task(self, abstract_task, npu_graph, regcmd_generator):
        """Build hardware Task for elementwise operation.

        Args:
            abstract_task: AbstractElementwiseTask
            npu_graph: NpuGraph with TensorHandles
            regcmd_generator: RegCmdGenerator instance

        Returns:
            Hardware Task for elementwise
        """
        # Get input/output handles
        inputs = abstract_task.inputs
        output = abstract_task.outputs[0]

        # Generate hardware task with RegCmds
        hw_task = regcmd_generator.generate_elementwise(
            abstract_task,
            inputs,
            output,
        )

        # Patch DMA addresses into RegCmds
        all_tensors = list(inputs) + [output]
        self._patch_dma_addresses(hw_task, all_tensors)

        return hw_task

    def _patch_dma_addresses(self, hw_task, tensor_handles):
        """Patch DMA addresses into Task's RegCmds.

        Currently a no-op since RegCmdGenerator already uses addresses
        from TensorHandles. This method exists for future enhancements
        where addresses might be patched later.

        Args:
            hw_task: Hardware Task
            tensor_handles: List of TensorHandles with DMA addresses
        """
        # DMA addresses are already embedded in RegCmds by RegCmdGenerator
        # This is a placeholder for potential future optimizations
        pass
