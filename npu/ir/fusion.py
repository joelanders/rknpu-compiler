# SPDX-License-Identifier: GPL-3.0-or-later
"""Graph-level op fusion pass.

Merges activation and bias ops into preceding compute ops before lowering.
Patterns:
  - Conv2D/Matmul → ReLU/Clip(0,6)  →  Conv2D/Matmul with relu=True
  - Conv2D/Matmul → Add(bias)        →  Conv2D/Matmul with bias field set
"""

from __future__ import annotations

from .graph import OpGraph
from .ops import MatmulOp, Conv2DOp, ElementwiseOp
from .tensors import Tensor


class FusionPass:
    """Graph-level op fusion: merges activation/bias ops into preceding compute ops."""

    def run(self, graph: OpGraph) -> OpGraph:
        """Run all fusion patterns on the graph. Mutates graph in-place."""
        changed = True
        while changed:
            changed = False
            changed |= self._fuse_relu(graph)
            changed |= self._fuse_bias(graph)
        return graph

    def _fuse_relu(self, graph: OpGraph) -> bool:
        """Fuse ReLU/Clip(0,*) into preceding MatmulOp or Conv2DOp.

        Pattern: {MatmulOp, Conv2DOp} -> tensor_mid -> ElementwiseOp(Relu|Clip) -> tensor_out

        Conditions:
          - tensor_mid has exactly one consumer (the ReLU/Clip op)
          - producer is MatmulOp or Conv2DOp
          - producer doesn't already have relu=True
        """
        for op in list(graph.ops):
            if not isinstance(op, ElementwiseOp):
                continue
            if op.op_type not in ("Relu", "Clip"):
                continue

            # Get the single input tensor (ReLU/Clip is unary)
            if len(op.inputs) != 1:
                continue
            tensor_mid = op.inputs[0]

            # Single-consumer check
            if len(tensor_mid.users) != 1:
                continue

            # Producer must be a compute op
            producer = tensor_mid.producer
            if not isinstance(producer, (MatmulOp, Conv2DOp)):
                continue

            # Don't double-fuse
            if producer.relu:
                continue

            # --- Perform fusion ---
            tensor_out = op.output  # ElementwiseOp dataclass field

            # 1. Set relu flag
            producer.relu = True

            # 2. Update producer's output to point to tensor_out
            producer.outputs = [tensor_out]
            if isinstance(producer, MatmulOp):
                producer.C = tensor_out
            elif isinstance(producer, Conv2DOp):
                producer.output = tensor_out

            # 3. Update tensor_out's producer
            tensor_out.set_producer(producer)

            # 4. Remove intermediate tensor and ReLU op
            graph.ops.remove(op)
            del graph.tensors[tensor_mid.name]

            # 5. Update graph outputs if tensor_mid was listed (shouldn't be, but safety)
            if tensor_mid.name in graph.outputs:
                graph.outputs.discard(tensor_mid.name)
                graph.outputs.add(tensor_out.name)

            return True  # restart scan

        return False

    def _fuse_bias(self, graph: OpGraph) -> bool:
        """Fuse Add(bias) into preceding MatmulOp or Conv2DOp.

        Pattern: {MatmulOp, Conv2DOp} -> tensor_mid -> ElementwiseOp(Add) -> tensor_out
        where the other Add input is a 1D constant (bias vector).

        Conditions:
          - tensor_mid has exactly one consumer (the Add op)
          - one Add input comes from a MatmulOp/Conv2DOp
          - the other Add input is a 1D tensor (bias) that is a graph input
          - producer doesn't already have a bias
        """
        for op in list(graph.ops):
            if not isinstance(op, ElementwiseOp):
                continue
            if op.op_type != "Add":
                continue
            if len(op.inputs) != 2:
                continue

            # Identify which input is the compute output and which is the bias
            compute_input = None
            bias_input = None

            for inp in op.inputs:
                if inp.producer is not None and isinstance(inp.producer, (MatmulOp, Conv2DOp)):
                    compute_input = inp
                elif len(inp.shape) == 1 and inp.name in graph.inputs:
                    bias_input = inp

            if compute_input is None or bias_input is None:
                continue

            # Single-consumer check on the compute output
            if len(compute_input.users) != 1:
                continue

            producer = compute_input.producer

            # Don't double-fuse
            if producer.bias is not None:
                continue

            # --- Perform fusion ---
            tensor_out = op.output  # ElementwiseOp dataclass field

            # 1. Set bias on the compute op
            producer.bias = bias_input

            # 2. Add bias tensor to producer's inputs (for graph connectivity)
            producer.inputs.append(bias_input)
            bias_input.add_consumer(producer)

            # 3. Remove producer from bias's old consumer (the Add op)
            #    (bias_input.users still has the Add op; we'll clean up below)

            # 4. Update producer's output to point to tensor_out
            producer.outputs = [tensor_out]
            if isinstance(producer, MatmulOp):
                producer.C = tensor_out
            elif isinstance(producer, Conv2DOp):
                producer.output = tensor_out

            # 5. Update tensor_out's producer
            tensor_out.set_producer(producer)

            # 6. Clean up: remove Add op from tensor users lists
            if op in compute_input.users:
                compute_input.users.remove(op)
            if op in bias_input.users:
                bias_input.users.remove(op)

            # 7. Remove Add op and intermediate tensor
            graph.ops.remove(op)
            del graph.tensors[compute_input.name]

            # 8. Update graph outputs if needed
            if compute_input.name in graph.outputs:
                graph.outputs.discard(compute_input.name)
                graph.outputs.add(tensor_out.name)

            return True  # restart scan

        return False
