# SPDX-License-Identifier: GPL-3.0-or-later
"""PatternMatcher: converts ONNX models to OpGraph.

This module implements pattern matching to recognize ONNX operation patterns
and convert them to our IR Ops (MatmulOp, ElementwiseOp, etc.).
"""

from typing import Any
import numpy as np

from .onnx_loader import ONNXTensorInfo, dtype_from_onnx, get_tensor_value
from ._shape_inference import _get_node_attrs, infer_output_shapes
from ._op_matchers import match_node
from ..ir import (
    Tensor, OpGraph, LayerNormOp,
)


class PatternMatcher:
    """Matches ONNX operations and converts to OpGraph.

    The PatternMatcher traverses an ONNX model graph and converts each
    node to the corresponding IR Op by pattern matching.

    Supported patterns:
    - MatMul, Gemm → MatmulOp
    - Add, Mul, Sub, Div → ElementwiseOp
    - Relu, Sigmoid, Tanh → ElementwiseOp
    """

    def __init__(self):
        """Initialize pattern matcher."""
        self.tensor_info: dict[str, ONNXTensorInfo] = {}

    def match(self, onnx_model: Any) -> OpGraph:
        """Match ONNX model and create OpGraph.

        Args:
            onnx_model: Loaded ONNX model (onnx.ModelProto)

        Returns:
            OpGraph with matched operations
        """
        # Step 1: Extract tensor information
        self._extract_tensor_info(onnx_model)

        # Step 2: Create OpGraph
        graph = OpGraph()

        # Step 3: Create IR Tensors for all ONNX tensors
        for name, info in self.tensor_info.items():
            tensor = Tensor(
                name=name,
                shape=info.shape,
                dtype=info.dtype_str,
            )
            graph.add_tensor(tensor)

        # Step 4a: Detect decomposed LayerNorm patterns (pre-pass)
        fused_layernorms, consumed_nodes = self._detect_layernorm_patterns(onnx_model)

        # Step 4b: Match operations and create Ops
        # (now that all tensors are added to the graph)
        for node in onnx_model.graph.node:
            if node.name in consumed_nodes:
                continue
            op = match_node(node, graph, self.tensor_info)
            if op is not None:
                graph.add_op(op)

        # Step 4c: Add fused LayerNorm ops
        for ln_info in fused_layernorms:
            input_tensor = graph.get_tensor(ln_info['input_name'])
            output_tensor = graph.get_tensor(ln_info['output_name'])
            weight_tensor = graph.get_tensor(ln_info['weight_name']) if ln_info['weight_name'] else None
            bias_tensor = graph.get_tensor(ln_info['bias_name']) if ln_info['bias_name'] else None

            op = LayerNormOp(
                name=ln_info['name'],
                input=input_tensor,
                output=output_tensor,
                normalized_shape=ln_info['normalized_shape'],
                weight=weight_tensor,
                bias=bias_tensor,
                eps=ln_info['eps'],
            )
            graph.add_op(op)

        # Step 4d: Drop constant tensors that no op ended up consuming.
        #
        # A matcher may substitute a rewritten copy of a weight — a Gemm with
        # transB=1 replaces its [N, K] weight with a transposed [K, N] one —
        # which leaves the original with no users.  Callers build the weights
        # dict by walking graph.tensors (see npu.runtime.llm_cli), so an
        # orphaned initializer becomes a weight with no buffer in the compiled
        # graph.
        self._drop_orphan_constants(graph)

        # Step 5: Mark graph inputs and outputs
        self._mark_inputs_outputs(onnx_model, graph)

        return graph

    def _drop_orphan_constants(self, graph: OpGraph) -> None:
        """Remove constant tensors with no producer and no consumers."""
        for name, tensor in list(graph.tensors.items()):
            if tensor.users or tensor.producer is not None:
                continue
            info = self.tensor_info.get(name)
            if info is None or not info.is_constant:
                continue
            del graph.tensors[name]

    def _extract_tensor_info(self, onnx_model: Any) -> None:
        """Extract tensor information from ONNX model.

        Args:
            onnx_model: ONNX model
        """
        import onnx

        # Map value_info to names
        value_info = {}

        for vi in onnx_model.graph.value_info:
            dtype = dtype_from_onnx(vi.type.tensor_type.elem_type)
            shape = tuple(vi.type.tensor_type.shape.dim)
            # Convert dim values to ints
            shape = tuple(int(d.dim_value) if d.dim_value > 0 else 1 for d in shape)
            value_info[vi.name] = (dtype, shape)

        # Check initializers for constants
        initializer_names = set(init.name for init in onnx_model.graph.initializer)

        # Build tensor info from value_info and initializers
        self.tensor_info = {}
        for name in set(value_info.keys()) | initializer_names:
            if name in value_info:
                dtype, shape = value_info[name]
            else:
                # Initializer without value_info
                for init in onnx_model.graph.initializer:
                    if init.name == name:
                        dtype = dtype_from_onnx(init.data_type)
                        shape = tuple(init.dims)
                        break
                else:
                    dtype = np.float32
                    shape = ()

            is_constant = name in initializer_names
            value = None
            if is_constant:
                value = get_tensor_value(onnx_model, name)

            self.tensor_info[name] = ONNXTensorInfo(
                name=name,
                dtype=dtype,
                shape=shape,
                is_constant=is_constant,
                value=value,
            )

        # Always add graph inputs and outputs (not just when value_info is empty).
        # Graph inputs/outputs carry their own shape info and may not be in value_info.
        for inp in onnx_model.graph.input:
            if inp.name not in self.tensor_info:
                dtype = dtype_from_onnx(inp.type.tensor_type.elem_type)
                shape = tuple(inp.type.tensor_type.shape.dim)
                shape = tuple(int(d.dim_value) if d.dim_value > 0 else 1 for d in shape)
                self.tensor_info[inp.name] = ONNXTensorInfo(
                    name=inp.name,
                    dtype=dtype,
                    shape=shape,
                    is_constant=inp.name in initializer_names,
                )

        for outp in onnx_model.graph.output:
            if outp.name not in self.tensor_info:
                dtype = dtype_from_onnx(outp.type.tensor_type.elem_type)
                shape = tuple(outp.type.tensor_type.shape.dim)
                shape = tuple(int(d.dim_value) if d.dim_value > 0 else 1 for d in shape)
                self.tensor_info[outp.name] = ONNXTensorInfo(
                    name=outp.name,
                    dtype=dtype,
                    shape=shape,
                    is_constant=False,
                )

        # Extract intermediate tensors from node connections
        # These are tensors that are neither inputs, outputs, nor initializers
        all_tensor_names = set(self.tensor_info.keys())
        for node in onnx_model.graph.node:
            # Infer shapes for outputs based on op type and input shapes
            output_shapes = infer_output_shapes(node, self.tensor_info)

            for i, input_name in enumerate(node.input):
                if input_name and input_name not in all_tensor_names:
                    # Input might be from initializer
                    for init in onnx_model.graph.initializer:
                        if init.name == input_name:
                            dtype = dtype_from_onnx(init.data_type)
                            shape = tuple(init.dims)
                            self.tensor_info[input_name] = ONNXTensorInfo(
                                name=input_name,
                                dtype=dtype,
                                shape=shape,
                                is_constant=True,
                                value=get_tensor_value(onnx_model, input_name),
                            )
                            all_tensor_names.add(input_name)
                            break

            for i, output_name in enumerate(node.output):
                if output_name and output_name not in all_tensor_names:
                    shape = output_shapes[i] if i < len(output_shapes) else ()
                    self.tensor_info[output_name] = ONNXTensorInfo(
                        name=output_name,
                        dtype=np.float32,  # TODO: infer from op
                        shape=shape,
                        is_constant=False,
                    )
                    all_tensor_names.add(output_name)

        # Batch dimension collapse pass: [1, M, K] → [M, K]
        # For tensors with 3D shape where leading dim is 1, collapse to 2D.
        # This allows the NPU matmul/elementwise engines to handle them directly.
        for name, info in self.tensor_info.items():
            if (len(info.shape) == 3 and info.shape[0] == 1):
                collapsed = info.shape[1:]
                if info.is_constant and info.value is not None:
                    new_value = info.value.reshape(collapsed) if info.value.ndim == 3 else info.value
                    self.tensor_info[name] = ONNXTensorInfo(
                        name=info.name, dtype=info.dtype, shape=collapsed,
                        is_constant=info.is_constant, value=new_value,
                    )
                else:
                    self.tensor_info[name] = ONNXTensorInfo(
                        name=info.name, dtype=info.dtype, shape=collapsed,
                        is_constant=info.is_constant, value=info.value,
                    )

    def _detect_layernorm_patterns(self, onnx_model: Any) -> tuple[list[dict], set[int]]:
        """Detect 9-node decomposed LayerNorm patterns and mark them for fusion.

        At opset 12, F.layer_norm decomposes into:
            ReduceMean → Sub → Pow(exp=2) → ReduceMean → Add(eps) → Sqrt → Div → Mul(gamma) → Add(beta)

        Returns:
            Tuple of (fused_layernorm_info_list, consumed_node_ids)
            where consumed_node_ids is a set of id(node) for nodes consumed by fusion.
        """
        nodes = list(onnx_model.graph.node)
        if not nodes:
            return [], set()

        # Build lookup tables
        output_to_node = {}  # tensor_name → node that produces it
        input_to_consumers = {}  # tensor_name → list of nodes that consume it

        for node in nodes:
            for out_name in node.output:
                output_to_node[out_name] = node
            for inp_name in node.input:
                if inp_name not in input_to_consumers:
                    input_to_consumers[inp_name] = []
                input_to_consumers[inp_name].append(node)

        fused = []
        consumed = set()  # set of node names
        ln_idx = 0

        for node in nodes:
            if node.name in consumed:
                continue
            if node.op_type != 'ReduceMean':
                continue

            # Try to match the 9-node chain starting from this ReduceMean
            result = self._try_match_layernorm_chain(
                node, output_to_node, input_to_consumers, ln_idx)
            if result is not None:
                ln_info, chain_nodes = result
                for n in chain_nodes:
                    consumed.add(n.name)
                fused.append(ln_info)
                ln_idx += 1

        return fused, consumed

    def _try_match_layernorm_chain(self, reduce_mean_1, output_to_node,
                                    input_to_consumers, idx) -> tuple[dict, list] | None:
        """Try to match a 9-node LayerNorm chain starting from a ReduceMean node.

        Pattern: ReduceMean → Sub → Pow(2) → ReduceMean → Add(eps) → Sqrt → Div → Mul(gamma) → Add(beta)

        Returns (info_dict, list_of_9_nodes) or None if pattern doesn't match.
        """
        # Node 1: ReduceMean (compute mean)
        if reduce_mean_1.op_type != 'ReduceMean':
            return None
        rm1_output = reduce_mean_1.output[0]
        rm1_input = reduce_mean_1.input[0]  # This is the LayerNorm input

        # Get the axis from ReduceMean
        attrs = _get_node_attrs(reduce_mean_1, {'axes': (), 'keepdims': True})
        axes = attrs['axes']

        # Node 2: Sub (x - mean)
        consumers = input_to_consumers.get(rm1_output, [])
        sub_node = None
        for c in consumers:
            if c.op_type == 'Sub' and c.input[0] == rm1_input and c.input[1] == rm1_output:
                sub_node = c
                break
        if sub_node is None:
            return None

        sub_output = sub_node.output[0]

        # Node 3: Pow(x, 2) — squaring the difference
        consumers = input_to_consumers.get(sub_output, [])
        pow_node = None
        for c in consumers:
            if c.op_type == 'Pow':
                # Verify exponent is constant 2
                exp_info = self.tensor_info.get(c.input[1])
                if exp_info and exp_info.value is not None:
                    exp_val = float(exp_info.value.flatten()[0])
                    if exp_val == 2.0:
                        pow_node = c
                        break
        if pow_node is None:
            return None

        pow_output = pow_node.output[0]

        # Node 4: ReduceMean (compute variance)
        consumers = input_to_consumers.get(pow_output, [])
        reduce_mean_2 = None
        for c in consumers:
            if c.op_type == 'ReduceMean':
                reduce_mean_2 = c
                break
        if reduce_mean_2 is None:
            return None

        rm2_output = reduce_mean_2.output[0]

        # Node 5: Add(eps) — variance + epsilon
        consumers = input_to_consumers.get(rm2_output, [])
        add_eps_node = None
        eps_value = 1e-5  # default
        for c in consumers:
            if c.op_type == 'Add':
                # One input should be a small scalar constant (epsilon)
                for inp_idx in range(2):
                    other_idx = 1 - inp_idx
                    eps_info = self.tensor_info.get(c.input[inp_idx])
                    if (eps_info and eps_info.is_constant and eps_info.value is not None
                            and eps_info.value.size == 1):
                        val = float(eps_info.value.flatten()[0])
                        if val < 0.1:  # epsilon should be small
                            if c.input[other_idx] == rm2_output:
                                add_eps_node = c
                                eps_value = val
                                break
                if add_eps_node is not None:
                    break
        if add_eps_node is None:
            return None

        add_eps_output = add_eps_node.output[0]

        # Node 6: Sqrt
        consumers = input_to_consumers.get(add_eps_output, [])
        sqrt_node = None
        for c in consumers:
            if c.op_type == 'Sqrt':
                sqrt_node = c
                break
        if sqrt_node is None:
            return None

        sqrt_output = sqrt_node.output[0]

        # Node 7: Div (normalized = (x - mean) / sqrt(var + eps))
        consumers = input_to_consumers.get(sqrt_output, [])
        div_node = None
        for c in consumers:
            if c.op_type == 'Div' and c.input[0] == sub_output and c.input[1] == sqrt_output:
                div_node = c
                break
        if div_node is None:
            return None

        div_output = div_node.output[0]

        # Node 8: Mul(gamma) — scale by weight
        consumers = input_to_consumers.get(div_output, [])
        mul_gamma_node = None
        weight_name = None
        for c in consumers:
            if c.op_type == 'Mul':
                for inp_idx in range(2):
                    other_idx = 1 - inp_idx
                    if c.input[inp_idx] == div_output:
                        gamma_info = self.tensor_info.get(c.input[other_idx])
                        if gamma_info and gamma_info.is_constant:
                            mul_gamma_node = c
                            weight_name = c.input[other_idx]
                            break
                if mul_gamma_node is not None:
                    break
        if mul_gamma_node is None:
            return None

        mul_output = mul_gamma_node.output[0]

        # Node 9: Add(beta) — shift by bias
        consumers = input_to_consumers.get(mul_output, [])
        add_beta_node = None
        bias_name = None
        for c in consumers:
            if c.op_type == 'Add':
                for inp_idx in range(2):
                    other_idx = 1 - inp_idx
                    if c.input[inp_idx] == mul_output:
                        beta_info = self.tensor_info.get(c.input[other_idx])
                        if beta_info and beta_info.is_constant:
                            add_beta_node = c
                            bias_name = c.input[other_idx]
                            break
                if add_beta_node is not None:
                    break
        if add_beta_node is None:
            return None

        # All 9 nodes matched! Compute normalized_shape from axes.
        input_info = self.tensor_info.get(rm1_input)
        rm1_attrs = _get_node_attrs(reduce_mean_1, {'axes': ()})
        rm1_axes = rm1_attrs['axes']
        if input_info and input_info.shape and rm1_axes:
            first_axis = min(int(a) if a >= 0 else len(input_info.shape) + int(a) for a in rm1_axes)
            normalized_shape = input_info.shape[first_axis:]
        else:
            normalized_shape = ()

        chain_nodes = [reduce_mean_1, sub_node, pow_node, reduce_mean_2,
                       add_eps_node, sqrt_node, div_node, mul_gamma_node, add_beta_node]

        ln_info = {
            'name': f'fused_layernorm_{idx}',
            'input_name': rm1_input,
            'output_name': add_beta_node.output[0],
            'weight_name': weight_name,
            'bias_name': bias_name,
            'eps': eps_value,
            'normalized_shape': normalized_shape,
        }

        return ln_info, chain_nodes

    def _mark_inputs_outputs(self, onnx_model: Any, graph: OpGraph) -> None:
        """Mark graph inputs and outputs.

        Args:
            onnx_model: ONNX model
            graph: OpGraph being built
        """
        import onnx

        # Mark inputs
        input_names = set(inp.name for inp in onnx_model.graph.input)
        # Remove inputs that are initializers (weights)
        initializer_names = set(init.name for init in onnx_model.graph.initializer)
        input_names = input_names - initializer_names

        if input_names:
            graph.set_inputs(list(input_names))

        # Mark outputs
        output_names = set(outp.name for outp in onnx_model.graph.output)
        if output_names:
            graph.set_outputs(list(output_names))
