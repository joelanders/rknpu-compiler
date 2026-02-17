# SPDX-License-Identifier: GPL-3.0-or-later
"""PatternMatcher: converts ONNX models to OpGraph.

This module implements pattern matching to recognize ONNX operation patterns
and convert them to our IR Ops (MatmulOp, ElementwiseOp, etc.).
"""

from typing import Any
import numpy as np

from .onnx_loader import ONNXTensorInfo, dtype_from_onnx, get_tensor_value
from ..ir import Tensor, OpGraph, MatmulOp, ElementwiseOp, ReduceMeanOp, LayerNormOp, CastOp, Conv2DOp, MaxPoolOp, ConcatOp, Precision


def _get_node_attrs(node, defaults):
    """Extract named attributes from an ONNX node.

    Args:
        node: ONNX NodeProto
        defaults: dict of {name: default_value} — type is inferred from default
                  (int→attr.i, float→attr.f, list→attr.ints, tuple→tuple(attr.ints))
    Returns:
        dict with same keys, values replaced by node attributes where present.
    """
    result = dict(defaults)
    for attr in node.attribute:
        if attr.name in result:
            default = defaults[attr.name]
            if isinstance(default, float):
                result[attr.name] = attr.f
            elif isinstance(default, bool):
                result[attr.name] = bool(attr.i)
            elif isinstance(default, int):
                result[attr.name] = attr.i
            elif isinstance(default, tuple):
                result[attr.name] = tuple(attr.ints)
            elif isinstance(default, list):
                result[attr.name] = list(attr.ints)
    return result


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

        # Step 4: Match operations and create Ops
        # (now that all tensors are added to the graph)
        for node in onnx_model.graph.node:
            op = self._match_node(node, graph)
            if op is not None:
                graph.add_op(op)

        # Step 5: Mark graph inputs and outputs
        self._mark_inputs_outputs(onnx_model, graph)

        return graph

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

        # If value_info was empty, extract from inputs and outputs
        # Also extract intermediate tensors from node connections
        if not value_info:
            # Add inputs
            for inp in onnx_model.graph.input:
                dtype = dtype_from_onnx(inp.type.tensor_type.elem_type)
                shape = tuple(inp.type.tensor_type.shape.dim)
                shape = tuple(int(d.dim_value) if d.dim_value > 0 else 1 for d in shape)

                self.tensor_info[inp.name] = ONNXTensorInfo(
                    name=inp.name,
                    dtype=dtype,
                    shape=shape,
                    is_constant=False,
                )

            # Add outputs
            for outp in onnx_model.graph.output:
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
            output_shapes = self._infer_output_shapes(node, all_tensor_names)

            for i, input_name in enumerate(node.input):
                if input_name not in all_tensor_names:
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
                if output_name not in all_tensor_names:
                    shape = output_shapes[i] if i < len(output_shapes) else ()
                    self.tensor_info[output_name] = ONNXTensorInfo(
                        name=output_name,
                        dtype=np.float32,  # TODO: infer from op
                        shape=shape,
                        is_constant=False,
                    )
                    all_tensor_names.add(output_name)

    def _infer_output_shapes(self, node: Any, known_tensor_names: set[str]) -> list[tuple[int, ...]]:
        """Infer output shapes for a node.

        Args:
            node: ONNX node
            known_tensor_names: Set of tensors with known shapes

        Returns:
            List of output shapes
        """
        if node.op_type == 'MatMul':
            # MatMul(A, B) -> C
            # A: [M, K], B: [K, N], C: [M, N]
            a_info = self.tensor_info.get(node.input[0])
            b_info = self.tensor_info.get(node.input[1])

            if a_info and a_info.shape and b_info and b_info.shape:
                # Known shapes
                M = a_info.shape[0]
                K = a_info.shape[1]
                N = b_info.shape[1]
                return [(M, N)]
            else:
                return [()]

        elif node.op_type in ('Add', 'Mul', 'Sub', 'Div'):
            # Binary elementwise: output shape = input shape
            a_info = self.tensor_info.get(node.input[0])
            if a_info:
                return [a_info.shape]
            return [()]

        elif node.op_type in ('Relu', 'Sigmoid', 'Tanh'):
            # Unary elementwise: output shape = input shape
            a_info = self.tensor_info.get(node.input[0])
            if a_info:
                return [a_info.shape]
            return [()]

        elif node.op_type == 'ReduceMean':
            # ReduceMean: output shape depends on axes and keepdims
            a_info = self.tensor_info.get(node.input[0])
            if a_info and a_info.shape:
                attrs = _get_node_attrs(node, {'axes': [], 'keepdims': True})
                axes = attrs['axes']
                keepdims = attrs['keepdims']

                if keepdims:
                    output_shape = list(a_info.shape)
                    for axis in axes:
                        if axis < 0:
                            axis = len(output_shape) + axis
                        output_shape[axis] = 1
                    return [tuple(output_shape)]
                else:
                    output_shape = [s for i, s in enumerate(a_info.shape) if i not in axes]
                    return [tuple(output_shape) if output_shape else (1,)]
            return [()]

        elif node.op_type == 'LayerNormalization':
            # LayerNorm: output shape = input shape
            a_info = self.tensor_info.get(node.input[0])
            if a_info:
                return [a_info.shape]
            return [()]

        elif node.op_type == 'Cast':
            # Cast: output shape = input shape (only dtype changes)
            a_info = self.tensor_info.get(node.input[0])
            if a_info:
                return [a_info.shape]
            return [()]

        elif node.op_type == 'Conv':
            # Conv: compute HWC output shape
            a_info = self.tensor_info.get(node.input[0])
            w_info = self.tensor_info.get(node.input[1])
            if a_info and a_info.shape and len(a_info.shape) == 4 and w_info and w_info.shape:
                attrs = _get_node_attrs(node, {
                    'kernel_shape': (1, 1), 'strides': (1, 1), 'pads': (0, 0, 0, 0),
                })
                N_b, C, H, W = a_info.shape
                kH, kW = attrs['kernel_shape']
                sH, sW = attrs['strides']
                pads = attrs['pads']
                pt, pl, pb, pr = pads[0], pads[1], pads[2], pads[3]
                H_out = (H + pt + pb - kH) // sH + 1
                W_out = (W + pl + pr - kW) // sW + 1
                N_f = w_info.shape[0]
                return [(H_out, W_out, N_f)]
            return [()]

        elif node.op_type == 'MaxPool':
            # MaxPool: compute HWC output shape
            a_info = self.tensor_info.get(node.input[0])
            if a_info and a_info.shape and len(a_info.shape) == 4:
                attrs = _get_node_attrs(node, {
                    'kernel_shape': (1, 1), 'strides': (1, 1), 'pads': (0, 0, 0, 0),
                })
                N_b, C, H, W = a_info.shape
                kH, kW = attrs['kernel_shape']
                sH, sW = attrs['strides']
                pads = attrs['pads']
                pt, pl, pb, pr = pads[0], pads[1], pads[2], pads[3]
                H_out = (H + pt + pb - kH) // sH + 1
                W_out = (W + pl + pr - kW) // sW + 1
                return [(H_out, W_out, C)]
            return [()]

        elif node.op_type == 'Concat':
            # Concat: sum channels on axis (default 1 = NCHW channel)
            attrs = _get_node_attrs(node, {'axis': 1})
            # Sum along the specified axis
            shapes = [self.tensor_info.get(n) for n in node.input]
            if all(s and s.shape and len(s.shape) == 4 for s in shapes):
                N_b, _, H, W = shapes[0].shape
                total_C = sum(s.shape[1] for s in shapes)
                return [(H, W, total_C)]
            return [()]

        elif node.op_type == 'Reshape':
            # Reshape: compute from constant shape input
            a_info = self.tensor_info.get(node.input[0])
            shape_info = self.tensor_info.get(node.input[1]) if len(node.input) > 1 else None
            if a_info and a_info.shape and shape_info and shape_info.value is not None:
                target = tuple(int(d) for d in shape_info.value.flatten())
                total = 1
                for d in a_info.shape:
                    total *= d
                known = 1
                neg_idx = -1
                for i, d in enumerate(target):
                    if d == -1:
                        neg_idx = i
                    elif d == 0:
                        known *= a_info.shape[i]
                    else:
                        known *= d
                if neg_idx >= 0:
                    target = tuple(
                        total // known if i == neg_idx else (a_info.shape[i] if d == 0 else d)
                        for i, d in enumerate(target)
                    )
                else:
                    target = tuple(
                        a_info.shape[i] if d == 0 else d
                        for i, d in enumerate(target)
                    )
                return [target]
            return [()]

        elif node.op_type == 'Gemm':
            # Gemm(A, B) -> C, shape same as MatMul
            a_info = self.tensor_info.get(node.input[0])
            b_info = self.tensor_info.get(node.input[1])
            if a_info and a_info.shape and b_info and b_info.shape:
                M = a_info.shape[0]
                N = b_info.shape[1]
                return [(M, N)]
            return [()]

        else:
            return [()] * len(node.output)

    def _match_node(self, node: Any, graph: OpGraph) -> Any:
        """Match ONNX node to IR Op.

        Args:
            node: ONNX node
            graph: OpGraph being built

        Returns:
            IR Op (MatmulOp, ElementwiseOp, etc.) or None if not matched
        """
        op_type = node.op_type

        # Matrix multiplication
        if op_type == "MatMul":
            return self._match_matmul(node, graph)
        elif op_type == "Gemm":
            return self._match_gemm(node, graph)

        # Elementwise binary
        elif op_type in ("Add", "Mul", "Sub", "Div"):
            return self._match_elementwise_binary(node, op_type, graph)

        # Elementwise unary
        elif op_type in ("Relu", "Sigmoid", "Tanh"):
            return self._match_elementwise_unary(node, op_type, graph)

        # Reduction operations
        elif op_type == "ReduceMean":
            return self._match_reducemean(node, graph)

        # Normalization operations
        elif op_type == "LayerNormalization":
            return self._match_layernorm(node, graph)

        # Type conversion
        elif op_type == "Cast":
            return self._match_cast(node, graph)

        # Convolution
        elif op_type == "Conv":
            return self._match_conv(node, graph)

        # Pooling
        elif op_type == "MaxPool":
            return self._match_maxpool(node, graph)

        # Concatenation
        elif op_type == "Concat":
            return self._match_concat(node, graph)

        # Reshape (passthrough)
        elif op_type == "Reshape":
            return self._match_reshape(node, graph)

        # Unsupported operation
        else:
            print(f"[PatternMatcher] Warning: unsupported op type: {op_type}")
            return None

    def _match_matmul(self, node: Any, graph: OpGraph) -> MatmulOp:
        """Match MatMul node.

        Args:
            node: ONNX MatMul node
            graph: OpGraph being built

        Returns:
            MatmulOp
        """
        # MatMul(A, B) -> C
        # A: [M, K], B: [K, N], C: [M, N]
        a_name = node.input[0]
        b_name = node.input[1]
        c_name = node.output[0]

        A = graph.get_tensor(a_name)
        B = graph.get_tensor(b_name)
        C = graph.get_tensor(c_name)

        return MatmulOp(
            name=node.name,
            A=A,
            B=B,
            C=C,
            relu=False,
            precision=Precision.FP16,
        )

    def _match_gemm(self, node: Any, graph: OpGraph) -> MatmulOp:
        """Match Gemm node (General Matrix Multiplication).

        Gemm is often used for fully connected layers. Can include:
        - Bias addition: C = alpha * A @ B + beta * C
        - Relu activation

        Args:
            node: ONNX Gemm node
            graph: OpGraph being built

        Returns:
            MatmulOp (with relu=True if fused)
        """
        # Gemm(A, B, C, alpha, beta, transA, transB)
        # We'll handle the common case: C = A @ B + C
        # Attributes: transA, transB for transpose
        a_name = node.input[0]
        b_name = node.input[1]

        # Optional bias
        if len(node.input) > 2 and node.input[2]:
            c_name = node.input[2]  # Bias
            output_name = node.output[0]
        else:
            c_name = None
            output_name = node.output[0]

        A = graph.get_tensor(a_name)
        B = graph.get_tensor(b_name)
        output = graph.get_tensor(output_name)

        bias_tensor = graph.get_tensor(c_name) if c_name else None

        return MatmulOp(
            name=node.name,
            A=A,
            B=B,
            C=output,
            relu=False,
            precision=Precision.FP16,
            bias=bias_tensor,
        )

    def _match_elementwise_binary(self, node: Any, op_type: str, graph: OpGraph) -> ElementwiseOp:
        """Match binary elementwise operation.

        Args:
            node: ONNX node
            op_type: Operation type (Add, Mul, etc.)
            graph: OpGraph being built

        Returns:
            ElementwiseOp
        """
        # Binary op: C = op(A, B)
        a_name = node.input[0]
        b_name = node.input[1]
        c_name = node.output[0]

        A = graph.get_tensor(a_name)
        B = graph.get_tensor(b_name)
        C = graph.get_tensor(c_name)

        return ElementwiseOp(
            name=node.name,
            op_type=op_type,
            inputs=[A, B],
            output=C,
        )

    def _match_elementwise_unary(self, node: Any, op_type: str, graph: OpGraph) -> ElementwiseOp:
        """Match unary elementwise operation.

        Args:
            node: ONNX node
            op_type: Operation type (Relu, Sigmoid, Tanh)
            graph: OpGraph being built

        Returns:
            ElementwiseOp
        """
        # Unary op: B = op(A)
        a_name = node.input[0]
        b_name = node.output[0]

        A = graph.get_tensor(a_name)

        # Handle in-place operations (input name == output name)
        # ONNX sometimes represents in-place ops like Relu(x) -> x as:
        #   input: ['x'], output: ['x']
        # But in our IR, we need separate input/output tensors
        if a_name == b_name:
            # Create a new output tensor with a unique name
            # This preserves dataflow semantics: op consumes input, produces output
            from npu.ir.tensors import Tensor
            B = Tensor(
                name=f"{b_name}_{node.name}",  # Unique name
                shape=A.shape,
                dtype=A.dtype,
            )
            # Add to graph tensor registry
            graph.tensors[B.name] = B
        else:
            B = graph.get_tensor(b_name)

        return ElementwiseOp(
            name=node.name,
            op_type=op_type,
            inputs=[A],
            output=B,
        )

    def _match_reducemean(self, node: Any, graph: OpGraph) -> ReduceMeanOp:
        """Match ReduceMean node.

        Args:
            node: ONNX ReduceMean node
            graph: OpGraph being built

        Returns:
            ReduceMeanOp
        """
        # ReduceMean(data, axes, keepdims) -> output
        input_name = node.input[0]
        output_name = node.output[0]

        # Get axes attribute
        attrs = _get_node_attrs(node, {'axes': (), 'keepdims': True})
        axes = attrs['axes']
        keepdims = attrs['keepdims']

        input_tensor = graph.get_tensor(input_name)
        output_tensor = graph.get_tensor(output_name)

        return ReduceMeanOp(
            name=node.name,
            input=input_tensor,
            output=output_tensor,
            axes=axes,
            keepdims=keepdims,
        )

    def _match_layernorm(self, node: Any, graph: OpGraph) -> LayerNormOp:
        """Match LayerNormalization node.

        Args:
            node: ONNX LayerNormalization node
            graph: OpGraph being built

        Returns:
            LayerNormOp
        """
        # LayerNormalization(X, W, B, axis, epsilon) -> Y
        input_name = node.input[0]
        weight_name = node.input[1] if len(node.input) > 1 else None
        bias_name = node.input[2] if len(node.input) > 2 else None
        output_name = node.output[0]

        # Get attributes
        attrs = _get_node_attrs(node, {'epsilon': 1e-5, 'axis': -1})
        eps = attrs['epsilon']
        axis = attrs['axis']

        input_tensor = graph.get_tensor(input_name)
        output_tensor = graph.get_tensor(output_name)

        weight_tensor = graph.get_tensor(weight_name) if weight_name else None
        bias_tensor = graph.get_tensor(bias_name) if bias_name else None

        # Compute normalized_shape from axis
        if axis < 0:
            axis = len(input_tensor.shape) + axis
        normalized_shape = input_tensor.shape[axis:]

        return LayerNormOp(
            name=node.name,
            input=input_tensor,
            output=output_tensor,
            normalized_shape=normalized_shape,
            weight=weight_tensor,
            bias=bias_tensor,
            eps=eps,
        )

    def _match_cast(self, node: Any, graph: OpGraph) -> CastOp:
        """Match Cast node.

        Args:
            node: ONNX Cast node
            graph: OpGraph being built

        Returns:
            CastOp
        """
        # Cast(input, to) -> output
        input_name = node.input[0]
        output_name = node.output[0]

        # Get target type
        to_type = None
        for attr in node.attribute:
            if attr.name == "to":
                # ONNX tensor type enum
                onnx_type = attr.i
                # Convert to numpy dtype
                type_map = {
                    1: np.float32,
                    2: np.uint8,
                    3: np.int8,
                    4: np.uint16,
                    5: np.int16,
                    6: np.int32,
                    7: np.int64,
                    10: np.float16,
                    11: np.double,
                }
                to_type = type_map.get(onnx_type, np.float32)

        input_tensor = graph.get_tensor(input_name)
        output_tensor = graph.get_tensor(output_name)

        return CastOp(
            name=node.name,
            input=input_tensor,
            output=output_tensor,
            to_type=to_type,
        )

    def _ensure_hwc_tensor(self, graph: OpGraph, name: str) -> Tensor:
        """If tensor is 4D NCHW (N,C,H,W), replace with HWC (H,W,C) in graph.

        Returns the (possibly replaced) tensor.
        """
        tensor = graph.get_tensor(name)
        if len(tensor.shape) == 4:
            N, C, H, W = tensor.shape
            hwc_tensor = Tensor(name=name, shape=(H, W, C), dtype=tensor.dtype)
            graph.tensors[name] = hwc_tensor
            return hwc_tensor
        return tensor

    def _match_conv(self, node: Any, graph: OpGraph) -> Conv2DOp:
        """Match Conv node → Conv2DOp.

        Extracts kernel_shape, strides, pads, group from ONNX attributes.
        Converts input/output from NCHW to HWC layout.
        """
        attrs = _get_node_attrs(node, {
            'kernel_shape': (1, 1),
            'strides': (1, 1),
            'pads': (0, 0, 0, 0),
            'group': 1,
        })
        kernel_shape = attrs['kernel_shape']
        strides = attrs['strides']
        pads = attrs['pads']  # ONNX: (top, left, bottom, right)
        group = attrs['group']

        # Convert ONNX pads [top, left, bottom, right] → IR (top, bottom, left, right)
        padding = (pads[0], pads[2], pads[1], pads[3])

        # Input tensor → HWC
        input_tensor = self._ensure_hwc_tensor(graph, node.input[0])
        H, W, C = input_tensor.shape

        # Weight tensor (keep NCHW — [N, C/g, kH, kW])
        weight_tensor = graph.get_tensor(node.input[1])

        # Optional bias tensor
        bias_tensor = None
        if len(node.input) > 2 and node.input[2]:
            bias_tensor = graph.get_tensor(node.input[2])

        # Compute output spatial dims
        kH, kW = kernel_shape
        sH, sW = strides
        pt, pb, pl, pr = padding
        H_out = (H + pt + pb - kH) // sH + 1
        W_out = (W + pl + pr - kW) // sW + 1
        N_filters = weight_tensor.shape[0]

        # Create/replace output tensor with HWC shape
        out_name = node.output[0]
        out_tensor = Tensor(name=out_name, shape=(H_out, W_out, N_filters), dtype=input_tensor.dtype)
        graph.tensors[out_name] = out_tensor

        return Conv2DOp(
            name=node.name,
            input=input_tensor,
            weight=weight_tensor,
            output=out_tensor,
            kernel_size=kernel_shape,
            strides=strides,
            padding=padding,
            relu=False,
            bias=bias_tensor,
            mode=0,
            groups=group,
        )

    def _match_maxpool(self, node: Any, graph: OpGraph) -> MaxPoolOp:
        """Match MaxPool node → MaxPoolOp.

        Extracts kernel_shape, strides, pads from ONNX attributes.
        Converts input/output from NCHW to HWC layout.
        """
        attrs = _get_node_attrs(node, {
            'kernel_shape': (1, 1),
            'strides': (1, 1),
            'pads': (0, 0, 0, 0),
        })
        kernel_shape = attrs['kernel_shape']
        strides = attrs['strides']
        pads = attrs['pads']

        # Convert ONNX pads [top, left, bottom, right] → IR (top, bottom, left, right)
        padding = (pads[0], pads[2], pads[1], pads[3])

        # Input tensor → HWC
        input_tensor = self._ensure_hwc_tensor(graph, node.input[0])
        H, W, C = input_tensor.shape

        # Compute output spatial dims
        kH, kW = kernel_shape
        sH, sW = strides
        pt, pb, pl, pr = padding
        H_out = (H + pt + pb - kH) // sH + 1
        W_out = (W + pl + pr - kW) // sW + 1

        # Create/replace output tensor with HWC shape
        out_name = node.output[0]
        out_tensor = Tensor(name=out_name, shape=(H_out, W_out, C), dtype=input_tensor.dtype)
        graph.tensors[out_name] = out_tensor

        return MaxPoolOp(
            name=node.name,
            input=input_tensor,
            output=out_tensor,
            kernel_size=kernel_shape,
            strides=strides,
            padding=padding,
        )

    def _match_concat(self, node: Any, graph: OpGraph) -> ConcatOp:
        """Match Concat node → ConcatOp.

        Gathers input tensors, ensures HWC layout, sums channels.
        """
        attrs = _get_node_attrs(node, {'axis': 1})
        axis = attrs['axis']

        # Ensure all inputs are HWC
        input_tensors = []
        for inp_name in node.input:
            t = self._ensure_hwc_tensor(graph, inp_name)
            input_tensors.append(t)

        # Sum channels (last dim in HWC)
        H, W, _ = input_tensors[0].shape
        total_C = sum(t.shape[-1] for t in input_tensors)

        # Create/replace output tensor
        out_name = node.output[0]
        out_tensor = Tensor(name=out_name, shape=(H, W, total_C), dtype=input_tensors[0].dtype)
        graph.tensors[out_name] = out_tensor

        return ConcatOp(
            name=node.name,
            concat_inputs=input_tensors,
            output=out_tensor,
            axis=-1,
        )

    def _match_reshape(self, node: Any, graph: OpGraph) -> None:
        """Match Reshape node — passthrough (no IR op).

        Reads target shape from the 2nd input (constant initializer),
        computes actual shape (handles -1 dim), and updates the output
        tensor's shape in the graph.
        """
        input_tensor = graph.get_tensor(node.input[0])

        # Read target shape from 2nd input (constant)
        shape_info = self.tensor_info.get(node.input[1])
        if shape_info is not None and shape_info.value is not None:
            target_shape = tuple(int(d) for d in shape_info.value.flatten())
        else:
            # Can't resolve shape — leave output as-is
            return None

        # Handle -1 dimension
        total_elems = 1
        for d in input_tensor.shape:
            total_elems *= d

        known_product = 1
        neg_idx = -1
        for i, d in enumerate(target_shape):
            if d == -1:
                neg_idx = i
            elif d == 0:
                # 0 means "copy from input"
                known_product *= input_tensor.shape[i]
            else:
                known_product *= d

        if neg_idx >= 0:
            inferred = total_elems // known_product
            target_shape = tuple(
                inferred if i == neg_idx else (input_tensor.shape[i] if d == 0 else d)
                for i, d in enumerate(target_shape)
            )
        else:
            target_shape = tuple(
                input_tensor.shape[i] if d == 0 else d
                for i, d in enumerate(target_shape)
            )

        # Update output tensor shape
        out_name = node.output[0]
        out_tensor = Tensor(name=out_name, shape=target_shape, dtype=input_tensor.dtype)
        graph.tensors[out_name] = out_tensor

        return None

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
