# SPDX-License-Identifier: GPL-3.0-or-later
"""Operation graph: DAG of Ops and Tensors.

OpGraph is the intermediate representation between ONNX and NPU-specific code.
It captures the computation graph at a high level, independent of NPU details.
"""

from dataclasses import dataclass, field
from typing import Any

from .ops import Op
from .tensors import Tensor


@dataclass
class OpGraph:
    """Directed acyclic graph of operations.

    Created by pattern-matching ONNX nodes to Ops. Contains all metadata
    needed for lowering to NPU-specific NpuGraph.

    Attributes:
        ops: List of operations in topological order
        tensors: Map from tensor name to Tensor object
        inputs: Set of graph input tensor names (no producer)
        outputs: Set of graph output tensor names (no consumers)
    """
    ops: list[Op] = field(default_factory=list)
    tensors: dict[str, Tensor] = field(default_factory=dict)
    inputs: set[str] = field(default_factory=set)  # Store names (Tensors unhashable)
    outputs: set[str] = field(default_factory=set)

    def add_op(self, op: Op) -> None:
        """Add an operation to the graph.

        Args:
            op: Operation to add
        """
        self.ops.append(op)

        # Register output tensors
        for tensor in op.outputs:
            if tensor.name not in self.tensors:
                self.tensors[tensor.name] = tensor

    def add_tensor(self, tensor: Tensor) -> None:
        """Add a tensor to the graph (e.g., graph input)."""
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

    def get_tensor(self, name: str) -> Tensor | None:
        """Get tensor by name.

        Args:
            name: Tensor name

        Returns:
            Tensor object or None if not found
        """
        return self.tensors.get(name)

    def validate(self) -> None:
        """Validate graph consistency.

        Raises:
            ValueError: If graph is inconsistent
        """
        # Check all ops have at least one input and output
        for op in self.ops:
            if not op.inputs:
                raise ValueError(f"Op {op.name} has no inputs")
            if not op.outputs:
                raise ValueError(f"Op {op.name} has no outputs")

        # Check all tensors are connected
        for name, tensor in self.tensors.items():
            if tensor.producer is None and name not in self.inputs:
                raise ValueError(f"Tensor {name} has no producer and is not a graph input")
            if not tensor.users and name not in self.outputs:
                raise ValueError(f"Tensor {name} has no consumers and is not a graph output")

    def topological_sort(self) -> list[Op]:
        """Return ops in topological order.

        Returns:
            List of ops sorted such that consumers appear after producers.

        Raises:
            ValueError: If graph contains cycles
        """
        # Build dependency map: op depends on ops that produce its inputs
        # in_degree = number of unsatisfied input dependencies for each op
        in_degree = {id(op): 0 for op in self.ops}
        consumers = {id(op): [] for op in self.ops}  # op -> list of ops that depend on it

        for op in self.ops:
            # For each input tensor, find its producer
            for tensor in op.inputs:
                if tensor.producer is not None:
                    producer_id = id(tensor.producer)
                    in_degree[id(op)] += 1
                    consumers[producer_id].append(op)

        # Start with ops that have no dependencies
        queue = [op for op in self.ops if in_degree[id(op)] == 0]
        result = []

        while queue:
            op = queue.pop(0)
            result.append(op)

            # For each op that depends on this one, reduce its in-degree
            for dependent in consumers[id(op)]:
                in_degree[id(dependent)] -= 1
                if in_degree[id(dependent)] == 0:
                    queue.append(dependent)

        if len(result) != len(self.ops):
            raise ValueError("Graph contains cycles")

        return result

    def __repr__(self) -> str:
        """String representation."""
        return f"OpGraph(ops={len(self.ops)}, tensors={len(self.tensors)})"
