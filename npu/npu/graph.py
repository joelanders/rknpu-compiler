# SPDX-License-Identifier: GPL-3.0-or-later
"""NPU graph: DAG of AbstractTasks with TensorHandles.

NpuGraph is the NPU-specific intermediate representation. It contains
AbstractTasks (address-agnostic) that can be optimized before lowering
to concrete Tasks with DMA addresses.
"""

from dataclasses import dataclass, field
from typing import Any

from .abstract import AbstractTask
from .handles import TensorHandle


@dataclass
class NpuGraph:
    """Graph of NPU-specific abstract tasks.

    Created by lowering OpGraph to AbstractTasks. Contains all information
    needed for allocation and lowering to ExecPlan.

    Attributes:
        tasks: List of abstract tasks in topological order
        tensors: Map from tensor name to TensorHandle
        inputs: Set of graph input tensors
        outputs: Set of graph output tensors
    """
    tasks: list[AbstractTask] = field(default_factory=list)
    tensors: dict[str, TensorHandle] = field(default_factory=dict)
    inputs: set[str] = field(default_factory=set)
    outputs: set[str] = field(default_factory=set)
    derived_weights: dict = field(default_factory=dict)  # name → numpy array or derivation spec

    def add_task(self, task: AbstractTask) -> None:
        """Add a task to the graph.

        Args:
            task: AbstractTask to add
        """
        self.tasks.append(task)

    def add_tensor(self, tensor: TensorHandle) -> None:
        """Add a tensor handle to the graph.

        Args:
            tensor: TensorHandle to add
        """
        self.tensors[tensor.name] = tensor

    def set_inputs(self, tensor_names: list[str]) -> None:
        """Mark tensors as graph inputs.

        Args:
            tensor_names: List of tensor names that are graph inputs
        """
        for name in tensor_names:
            if name in self.tensors:
                self.inputs.add(name)

    def set_outputs(self, tensor_names: list[str]) -> None:
        """Mark tensors as graph outputs.

        Args:
            tensor_names: List of tensor names that are graph outputs
        """
        for name in tensor_names:
            if name in self.tensors:
                self.outputs.add(name)

    def get_tensor(self, name: str) -> TensorHandle | None:
        """Get tensor handle by name.

        Args:
            name: Tensor name

        Returns:
            TensorHandle or None if not found
        """
        return self.tensors.get(name)

    @property
    def total_regcmds(self) -> int:
        """Total number of RegCmds across all tasks.

        Useful for allocating regcmd buffer.
        """
        total = 0
        for task in self.tasks:
            if hasattr(task, 'M'):  # AbstractMatmulTask
                total += 112  # CNA+DPU task
            else:  # AbstractElementwiseTask
                total += 73   # Elementwise task
        return total

    def __repr__(self) -> str:
        """String representation."""
        return f"NpuGraph(tasks={len(self.tasks)}, tensors={len(self.tensors)})"
