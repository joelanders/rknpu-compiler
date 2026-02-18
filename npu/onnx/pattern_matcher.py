# SPDX-License-Identifier: GPL-3.0-or-later
"""PatternMatcher: converts ONNX models to OpGraph.

This module implements pattern matching to recognize ONNX operation patterns
and convert them to our IR Ops (MatmulOp, ElementwiseOp, etc.).
"""

from typing import Any
import numpy as np

from .onnx_loader import ONNXTensorInfo, dtype_from_onnx, get_tensor_value
from ..ir import (
    Tensor, OpGraph, MatmulOp, ElementwiseOp, ReduceMeanOp, ReduceSumOp, ShapeOp,
    LayerNormOp, RMSNormOp, SkipRMSNormOp, CastOp, Conv2DOp, MaxPoolOp, ConcatOp,
    SigmoidOp, SiLUOp, RoPEOp, RotaryEmbeddingOp, SoftmaxOp, GroupQueryAttentionOp,
    TransposeOp, SliceOp, GatherOp, ScatterNDOp, WhereOp, EqualOp,
    PowOp, SqrtOp, SplitOp, Precision,
)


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

        # Step 4a: Detect decomposed LayerNorm patterns (pre-pass)
        fused_layernorms, consumed_nodes = self._detect_layernorm_patterns(onnx_model)

        # Step 4b: Match operations and create Ops
        # (now that all tensors are added to the graph)
        for node in onnx_model.graph.node:
            if node.name in consumed_nodes:
                continue
            op = self._match_node(node, graph)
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
            output_shapes = self._infer_output_shapes(node, all_tensor_names)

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
            # 2D: A: [M, K], B: [K, N], C: [M, N]
            # 3D: A: [B, M, K], B: [K, N], C: [B, M, N]
            a_info = self.tensor_info.get(node.input[0])
            b_info = self.tensor_info.get(node.input[1])

            if a_info and a_info.shape and b_info and b_info.shape:
                if len(a_info.shape) == 3 and len(b_info.shape) == 2:
                    B_dim, M, K = a_info.shape
                    N = b_info.shape[1]
                    return [(B_dim, M, N)]
                elif len(a_info.shape) == 2 and len(b_info.shape) == 2:
                    M = a_info.shape[0]
                    N = b_info.shape[1]
                    return [(M, N)]
                else:
                    # Fallback: use last two dims
                    M = a_info.shape[-2]
                    N = b_info.shape[-1]
                    return [a_info.shape[:-2] + (M, N)]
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

        elif node.op_type == 'ReduceSum':
            a_info = self.tensor_info.get(node.input[0])
            if a_info and a_info.shape:
                attrs = _get_node_attrs(node, {'keepdims': True})
                keepdims = attrs['keepdims']

                axes = None
                if len(node.input) > 1:
                    axes_info = self.tensor_info.get(node.input[1])
                    if axes_info and axes_info.value is not None:
                        axes = tuple(int(x) for x in axes_info.value.flatten().tolist())
                if axes is None:
                    axes = tuple(range(len(a_info.shape)))

                if keepdims:
                    out_shape = list(a_info.shape)
                    for axis in axes:
                        ax = axis if axis >= 0 else len(out_shape) + axis
                        out_shape[ax] = 1
                    return [tuple(out_shape)]

                out_shape = [s for i, s in enumerate(a_info.shape) if i not in {a if a >= 0 else len(a_info.shape) + a for a in axes}]
                return [tuple(out_shape) if out_shape else ()]
            return [()]

        elif node.op_type == 'Shape':
            a_info = self.tensor_info.get(node.input[0])
            if a_info and a_info.shape:
                return [(len(a_info.shape),)]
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

        elif node.op_type == 'Softmax':
            # Softmax: output shape = input shape
            a_info = self.tensor_info.get(node.input[0])
            if a_info:
                return [a_info.shape]
            return [()]

        elif node.op_type == 'SimplifiedLayerNormalization':
            # RMSNorm form: output shape = input shape
            a_info = self.tensor_info.get(node.input[0])
            if a_info:
                return [a_info.shape]
            return [()]

        elif node.op_type == 'SkipSimplifiedLayerNormalization':
            # First output is normalized output, optional 4th output is residual sum.
            a_info = self.tensor_info.get(node.input[0])
            out_shapes = [()] * len(node.output)
            if a_info:
                if len(out_shapes) > 0:
                    out_shapes[0] = a_info.shape
                if len(out_shapes) > 3:
                    out_shapes[3] = a_info.shape
            return out_shapes

        elif node.op_type == 'GroupQueryAttention':
            out_shapes = [()] * len(node.output)
            q_info = self.tensor_info.get(node.input[0]) if len(node.input) > 0 else None
            k_info = self.tensor_info.get(node.input[1]) if len(node.input) > 1 else None
            past_k_info = self.tensor_info.get(node.input[3]) if len(node.input) > 3 and node.input[3] else None
            past_v_info = self.tensor_info.get(node.input[4]) if len(node.input) > 4 and node.input[4] else None

            if q_info and len(out_shapes) > 0:
                out_shapes[0] = q_info.shape

            if k_info and len(k_info.shape) == 3:
                attrs = _get_node_attrs(node, {'kv_num_heads': 0})
                kv_heads = int(attrs['kv_num_heads']) if attrs['kv_num_heads'] else 1
                head_dim = k_info.shape[-1] // max(kv_heads, 1)
                B = k_info.shape[0]
                S_new = k_info.shape[1]
                S_past = 0
                if past_k_info and len(past_k_info.shape) == 4:
                    S_past = past_k_info.shape[2]
                S_total = S_past + S_new
                pk_shape = (B, max(kv_heads, 1), S_total, head_dim)
                if len(out_shapes) > 1:
                    out_shapes[1] = pk_shape
                if len(out_shapes) > 2:
                    out_shapes[2] = pk_shape if not (past_v_info and len(past_v_info.shape) == 4) else (
                        past_v_info.shape[0], past_v_info.shape[1], S_total, past_v_info.shape[3])
            return out_shapes

        elif node.op_type == 'Transpose':
            # Transpose: permute input dims
            a_info = self.tensor_info.get(node.input[0])
            if a_info and a_info.shape:
                attrs = _get_node_attrs(node, {'perm': ()})
                perm = attrs['perm']
                if perm:
                    return [tuple(a_info.shape[p] for p in perm)]
                return [a_info.shape]
            return [()]

        elif node.op_type == 'Slice':
            # Slice: compute from starts/ends/axes
            a_info = self.tensor_info.get(node.input[0])
            if a_info and a_info.shape:
                out_shape = list(a_info.shape)
                # Read constant inputs for starts/ends/axes/steps
                starts_info = self.tensor_info.get(node.input[1]) if len(node.input) > 1 else None
                ends_info = self.tensor_info.get(node.input[2]) if len(node.input) > 2 else None
                axes_info = self.tensor_info.get(node.input[3]) if len(node.input) > 3 else None
                if (starts_info and starts_info.value is not None and
                        ends_info and ends_info.value is not None):
                    starts = starts_info.value.flatten().tolist()
                    ends = ends_info.value.flatten().tolist()
                    if axes_info and axes_info.value is not None:
                        axes = axes_info.value.flatten().tolist()
                    else:
                        axes = list(range(len(starts)))
                    steps_info = self.tensor_info.get(node.input[4]) if len(node.input) > 4 else None
                    if steps_info and steps_info.value is not None:
                        steps = steps_info.value.flatten().tolist()
                    else:
                        steps = [1] * len(starts)
                    for s, e, a, st in zip(starts, ends, axes, steps):
                        a = a if a >= 0 else len(out_shape) + a
                        dim = out_shape[a]
                        # Clamp end to dim size
                        e_clamped = min(e, dim) if e >= 0 else max(dim + e, 0)
                        s_clamped = min(s, dim) if s >= 0 else max(dim + s, 0)
                        out_shape[a] = max(0, (e_clamped - s_clamped + abs(st) - 1) // abs(st))
                    return [tuple(out_shape)]
            return [()]

        elif node.op_type == 'Gather':
            # Gather: replace gathered axis dim with indices shape
            a_info = self.tensor_info.get(node.input[0])
            idx_info = self.tensor_info.get(node.input[1])
            if a_info and a_info.shape:
                attrs = _get_node_attrs(node, {'axis': 0})
                axis = attrs['axis']
                if axis < 0:
                    axis = len(a_info.shape) + axis
                out_shape = list(a_info.shape[:axis])
                if idx_info and idx_info.shape:
                    out_shape.extend(idx_info.shape)
                out_shape.extend(a_info.shape[axis + 1:])
                return [tuple(out_shape)]
            return [()]

        elif node.op_type == 'ScatterND':
            # ScatterND: output shape = data shape
            a_info = self.tensor_info.get(node.input[0])
            if a_info:
                return [a_info.shape]
            return [()]

        elif node.op_type == 'Where':
            # Where: shape = first input shape (broadcast simplified)
            a_info = self.tensor_info.get(node.input[0])
            if a_info:
                return [a_info.shape]
            return [()]

        elif node.op_type == 'Equal':
            # Equal: shape = first input shape
            a_info = self.tensor_info.get(node.input[0])
            if a_info:
                return [a_info.shape]
            return [()]

        elif node.op_type in ('Pow', 'Sqrt'):
            # Pow/Sqrt: element-wise, output shape = input shape
            a_info = self.tensor_info.get(node.input[0])
            if a_info:
                return [a_info.shape]
            return [()]

        elif node.op_type == 'Split':
            # Split: divide input along axis into N parts
            a_info = self.tensor_info.get(node.input[0])
            if a_info and a_info.shape:
                attrs = _get_node_attrs(node, {'axis': 0})
                axis = attrs['axis']
                if axis < 0:
                    axis = len(a_info.shape) + axis
                dim = a_info.shape[axis]
                num_outputs = len(node.output)

                # Try to get split sizes from attribute (opset < 13)
                split_attr = _get_node_attrs(node, {'split': []})
                split_sizes = split_attr['split']

                if not split_sizes and len(node.input) > 1:
                    # opset >= 13: split sizes from second input
                    split_info = self.tensor_info.get(node.input[1])
                    if split_info and split_info.value is not None:
                        split_sizes = [int(v) for v in split_info.value.flatten()]

                if not split_sizes:
                    # Equal split
                    chunk_size = dim // num_outputs
                    split_sizes = [chunk_size] * num_outputs

                out_shapes = []
                for sz in split_sizes:
                    shape = list(a_info.shape)
                    shape[axis] = sz
                    out_shapes.append(tuple(shape))
                return out_shapes
            return [()] * len(node.output)

        else:
            return [()] * len(node.output)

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
        # The Sub node consumes the original input AND the ReduceMean output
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
                # One input should be the div output, other should be gamma (weight)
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
            # axes tells us which dims are normalized
            # For LayerNorm, normalized_shape = input_shape[first_axis:]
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

    def _match_node(self, node: Any, graph: OpGraph) -> Any:
        """Match ONNX node to IR Op.

        Args:
            node: ONNX node
            graph: OpGraph being built

        Returns:
            IR Op (MatmulOp, ElementwiseOp, etc.) or None if not matched
        """
        op_type = node.op_type

        # Be defensive around partially-resolved ONNX graphs:
        # optional outputs can be empty ("") and unsupported upstream nodes
        # may leave dangling tensor references. Skip such nodes gracefully.
        tensor_refs = [n for n in list(node.input) + list(node.output) if n]
        missing = [n for n in tensor_refs if graph.get_tensor(n) is None]
        if missing:
            print(f"[PatternMatcher] Warning: skipping node '{node.name}' ({op_type}) due to missing tensors: {missing}")
            return None

        # Matrix multiplication
        if op_type == "MatMul":
            return self._match_matmul(node, graph)
        elif op_type == "Gemm":
            return self._match_gemm(node, graph)

        # Elementwise binary
        elif op_type in ("Add", "Mul", "Sub", "Div"):
            return self._match_elementwise_binary(node, op_type, graph)

        # Elementwise unary
        elif op_type in ("Relu", "Tanh"):
            return self._match_elementwise_unary(node, op_type, graph)
        elif op_type == "Sigmoid":
            return self._match_sigmoid(node, graph)
        elif op_type in ("SiLU", "Swish"):
            return self._match_silu(node, graph)
        elif op_type in ("RotaryEmbedding", "RoPE", "Rope"):
            return self._match_rope(node, graph)

        # Reduction operations
        elif op_type == "ReduceMean":
            return self._match_reducemean(node, graph)
        elif op_type == "ReduceSum":
            return self._match_reducesum(node, graph)

        # Normalization operations
        elif op_type == "LayerNormalization":
            return self._match_layernorm(node, graph)
        elif op_type == "SimplifiedLayerNormalization":
            return self._match_simplified_layernorm(node, graph)
        elif op_type == "SkipSimplifiedLayerNormalization":
            return self._match_skip_simplified_layernorm(node, graph)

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
        elif op_type == "Shape":
            return self._match_shape(node, graph)

        # Softmax
        elif op_type == "Softmax":
            return self._match_softmax(node, graph)
        elif op_type == "GroupQueryAttention":
            return self._match_group_query_attention(node, graph)

        # Transpose
        elif op_type == "Transpose":
            return self._match_transpose(node, graph)

        # Slice
        elif op_type == "Slice":
            return self._match_slice(node, graph)

        # Gather
        elif op_type == "Gather":
            return self._match_gather(node, graph)

        # ScatterND
        elif op_type == "ScatterND":
            return self._match_scatternd(node, graph)

        # Where
        elif op_type == "Where":
            return self._match_where(node, graph)

        # Equal
        elif op_type == "Equal":
            return self._match_equal(node, graph)

        # Pow
        elif op_type == "Pow":
            return self._match_pow(node, graph)

        # Sqrt
        elif op_type == "Sqrt":
            return self._match_sqrt(node, graph)

        # Split
        elif op_type == "Split":
            return self._match_split(node, graph)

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

        # Broadcast constant operands to match shapes.
        # Handles: scalar [] or [1] with [M,K], and 1D [N] with [M,N].
        a_info = self.tensor_info.get(a_name)
        b_info = self.tensor_info.get(b_name)
        if a_info and b_info and A.shape != B.shape:
            A, a_name = self._maybe_broadcast_constant(A, B, a_info, b_info, graph, node.name, 'a')
            B, b_name = self._maybe_broadcast_constant(B, A, b_info, a_info, graph, node.name, 'b')

        # Update output shape to match the (possibly broadcast) inputs
        C = graph.get_tensor(c_name)
        if C.shape != A.shape and A.shape == B.shape:
            C = Tensor(name=c_name, shape=A.shape, dtype=C.dtype)
            graph.tensors[c_name] = C

        return ElementwiseOp(
            name=node.name,
            op_type=op_type,
            inputs=[A, B],
            output=C,
        )

    def _maybe_broadcast_constant(self, src, target, src_info, target_info, graph, node_name, suffix):
        """Broadcast a constant tensor to match the target tensor's shape.

        Returns (tensor, name) — unchanged if no broadcast needed.
        """
        if src.shape == target.shape:
            return src, src.name
        if not src_info.is_constant or src_info.value is None:
            return src, src.name

        target_shape = target.shape
        src_shape = src_info.shape

        # Scalar [] or [1] → broadcast to target shape
        is_scalar = (src_shape == () or src_shape == (1,) or
                     (len(src_shape) == 1 and src_shape[0] == 1))
        # 1D [N] → broadcast to [M, N] if target is 2D
        is_1d_bias = (len(src_shape) == 1 and len(target_shape) == 2 and
                      src_shape[0] == target_shape[-1])

        if is_scalar or is_1d_bias:
            data = np.broadcast_to(src_info.value, target_shape).copy()
            bc_name = f"{src.name}_bc_{node_name}_{suffix}"
            bc_tensor = Tensor(name=bc_name, shape=target_shape, dtype=src.dtype)
            graph.tensors[bc_name] = bc_tensor
            # Register in tensor_info so downstream can find the constant data
            self.tensor_info[bc_name] = ONNXTensorInfo(
                name=bc_name, dtype=src_info.dtype, shape=target_shape,
                is_constant=True, value=data,
            )
            return bc_tensor, bc_name

        return src, src.name

    def _match_elementwise_unary(self, node: Any, op_type: str, graph: OpGraph) -> 'ElementwiseOp | SoftmaxOp':
        """Match unary elementwise operation.

        Args:
            node: ONNX node
            op_type: Operation type (Relu, Sigmoid, Tanh)
            graph: OpGraph being built

        Returns:
            ElementwiseOp, or a CPU-fallback op for Sigmoid on 2D tensors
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

        # Sigmoid on 2D (non-HWC) data: route to CPU fallback.
        # The NPU sigmoid LUT expects spatial [C/8, H, W, 8] layout.
        # For 2D linear data (e.g., after MatMul in MLP), use CPU sigmoid.
        if op_type == 'Sigmoid' and len(A.shape) == 2:
            from npu.ir.ops import SigmoidCpuOp
            return SigmoidCpuOp(
                name=node.name,
                input=A,
                output=B,
            )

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

    def _match_reducesum(self, node: Any, graph: OpGraph) -> ReduceSumOp:
        """Match ReduceSum node → ReduceSumOp."""
        input_name = node.input[0]
        output_name = node.output[0]
        attrs = _get_node_attrs(node, {'keepdims': True})
        keepdims = attrs['keepdims']

        axes = ()
        if len(node.input) > 1:
            axes_info = self.tensor_info.get(node.input[1])
            if axes_info is not None and axes_info.value is not None:
                axes = tuple(int(v) for v in axes_info.value.flatten().tolist())
        if not axes:
            in_rank = len(graph.get_tensor(input_name).shape)
            axes = tuple(range(in_rank))

        return ReduceSumOp(
            name=node.name,
            input=graph.get_tensor(input_name),
            output=graph.get_tensor(output_name),
            axes=axes,
            keepdims=keepdims,
        )

    def _match_sigmoid(self, node: Any, graph: OpGraph) -> SigmoidOp:
        """Match Sigmoid node to SigmoidOp.

        SigmoidOp lowers to NPU LUT tasks for HWC tensors and CPU fallback
        for non-spatial tensors.
        """
        input_name = node.input[0]
        output_name = node.output[0]

        input_tensor = graph.get_tensor(input_name)
        output_tensor = graph.get_tensor(output_name)
        return SigmoidOp(
            name=node.name,
            input=input_tensor,
            output=output_tensor,
        )

    def _match_silu(self, node: Any, graph: OpGraph) -> SiLUOp:
        """Match SiLU/Swish node to SiLUOp."""
        input_name = node.input[0]
        output_name = node.output[0]
        input_tensor = graph.get_tensor(input_name)
        output_tensor = graph.get_tensor(output_name)
        return SiLUOp(
            name=node.name,
            input=input_tensor,
            output=output_tensor,
        )

    def _match_rope(self, node: Any, graph: OpGraph) -> RoPEOp:
        """Match RotaryEmbedding/RoPE custom node to RoPEOp.

        Expected input order: [x, cos, sin]
        """
        # ONNX Runtime RotaryEmbedding variant:
        #   [x, position_ids, cos_cache, sin_cache]
        if len(node.input) >= 4:
            x = graph.get_tensor(node.input[0])
            pos = graph.get_tensor(node.input[1])
            cos = graph.get_tensor(node.input[2])
            sin = graph.get_tensor(node.input[3])
            out = graph.get_tensor(node.output[0])
            return RotaryEmbeddingOp(
                name=node.name,
                input=x,
                position_ids=pos,
                cos_cache=cos,
                sin_cache=sin,
                output=out,
            )

        # Legacy/custom variant: [x, cos, sin]
        if len(node.input) < 3:
            raise ValueError(f"RoPE node '{node.name}' expects at least 3 inputs")
        x = graph.get_tensor(node.input[0])
        cos = graph.get_tensor(node.input[1])
        sin = graph.get_tensor(node.input[2])
        out = graph.get_tensor(node.output[0])
        return RoPEOp(name=node.name, input=x, cos=cos, sin=sin, output=out)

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

    def _match_simplified_layernorm(self, node: Any, graph: OpGraph) -> RMSNormOp:
        """Match SimplifiedLayerNormalization node to RMSNormOp."""
        input_name = node.input[0]
        weight_name = node.input[1]
        output_name = node.output[0]

        attrs = _get_node_attrs(node, {'epsilon': 1e-5, 'axis': -1})
        eps = attrs['epsilon']
        axis = attrs['axis']

        return RMSNormOp(
            name=node.name,
            input=graph.get_tensor(input_name),
            weight=graph.get_tensor(weight_name),
            output=graph.get_tensor(output_name),
            eps=eps,
            axis=axis,
        )

    def _match_skip_simplified_layernorm(self, node: Any, graph: OpGraph) -> SkipRMSNormOp:
        """Match SkipSimplifiedLayerNormalization node to SkipRMSNormOp."""
        if len(node.input) < 3:
            raise ValueError(f"SkipSimplifiedLayerNormalization '{node.name}' expects 3 inputs")

        input_name = node.input[0]
        residual_name = node.input[1]
        weight_name = node.input[2]

        output_name = node.output[0]
        residual_out_name = node.output[3] if len(node.output) > 3 and node.output[3] else None
        residual_out_tensor = graph.get_tensor(residual_out_name) if residual_out_name else None

        attrs = _get_node_attrs(node, {'epsilon': 1e-5, 'axis': -1})
        eps = attrs['epsilon']
        axis = attrs['axis']

        return SkipRMSNormOp(
            name=node.name,
            input=graph.get_tensor(input_name),
            residual=graph.get_tensor(residual_name),
            weight=graph.get_tensor(weight_name),
            output=graph.get_tensor(output_name),
            residual_out=residual_out_tensor,
            eps=eps,
            axis=axis,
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

    def _match_shape(self, node: Any, graph: OpGraph) -> ShapeOp:
        """Match Shape node → ShapeOp."""
        input_tensor = graph.get_tensor(node.input[0])
        output_tensor = graph.get_tensor(node.output[0])
        return ShapeOp(
            name=node.name,
            input=input_tensor,
            output=output_tensor,
        )

    def _match_softmax(self, node: Any, graph: OpGraph) -> SoftmaxOp:
        """Match Softmax node → SoftmaxOp."""
        attrs = _get_node_attrs(node, {'axis': -1})
        axis = attrs['axis']

        input_tensor = graph.get_tensor(node.input[0])
        output_tensor = graph.get_tensor(node.output[0])

        return SoftmaxOp(
            name=node.name,
            input=input_tensor,
            output=output_tensor,
            axis=axis,
        )

    def _match_group_query_attention(self, node: Any, graph: OpGraph) -> GroupQueryAttentionOp:
        """Match GroupQueryAttention node → GroupQueryAttentionOp."""
        attrs = _get_node_attrs(node, {
            'num_heads': 0,
            'kv_num_heads': 0,
            'scale': 1.0,
        })
        query = graph.get_tensor(node.input[0])
        key = graph.get_tensor(node.input[1])
        value = graph.get_tensor(node.input[2])

        past_key = graph.get_tensor(node.input[3]) if len(node.input) > 3 and node.input[3] else None
        past_value = graph.get_tensor(node.input[4]) if len(node.input) > 4 and node.input[4] else None
        attn_mask = graph.get_tensor(node.input[5]) if len(node.input) > 5 and node.input[5] else None
        seqlens_k = graph.get_tensor(node.input[6]) if len(node.input) > 6 and node.input[6] else None

        output = graph.get_tensor(node.output[0])
        present_key = graph.get_tensor(node.output[1]) if len(node.output) > 1 and node.output[1] else None
        present_value = graph.get_tensor(node.output[2]) if len(node.output) > 2 and node.output[2] else None

        return GroupQueryAttentionOp(
            name=node.name,
            query=query,
            key=key,
            value=value,
            past_key=past_key,
            past_value=past_value,
            attn_mask=attn_mask,
            seqlens_k=seqlens_k,
            output=output,
            present_key=present_key,
            present_value=present_value,
            num_heads=attrs['num_heads'],
            kv_num_heads=attrs['kv_num_heads'],
            scale=attrs['scale'],
        )

    def _match_transpose(self, node: Any, graph: OpGraph) -> TransposeOp:
        """Match Transpose node → TransposeOp.

        If perm converts NCHW→NHWC, converts input to HWC via _ensure_hwc_tensor.
        """
        attrs = _get_node_attrs(node, {'perm': ()})
        perm = attrs['perm']

        input_name = node.input[0]
        out_name = node.output[0]

        # Check if this is NCHW→NHWC transpose on a 4D tensor
        input_info = self.tensor_info.get(input_name)
        if perm == (0, 2, 3, 1) and input_info and len(input_info.shape) == 4:
            # This is a layout conversion — use _ensure_hwc_tensor
            input_tensor = self._ensure_hwc_tensor(graph, input_name)
            # Output is same HWC shape (the transpose is implicit)
            out_tensor = Tensor(name=out_name, shape=input_tensor.shape, dtype=input_tensor.dtype)
            graph.tensors[out_name] = out_tensor
        else:
            input_tensor = graph.get_tensor(input_name)
            # Compute output shape by permuting
            if perm and input_tensor.shape:
                out_shape = tuple(input_tensor.shape[p] for p in perm)
            else:
                out_shape = input_tensor.shape
            out_tensor = Tensor(name=out_name, shape=out_shape, dtype=input_tensor.dtype)
            graph.tensors[out_name] = out_tensor

        return TransposeOp(
            name=node.name,
            input=input_tensor,
            output=out_tensor,
            perm=perm,
        )

    def _match_slice(self, node: Any, graph: OpGraph) -> SliceOp:
        """Match Slice node → SliceOp.

        Reads starts/ends/axes/steps from constant inputs.
        If slicing on the channel axis of a 4D NCHW tensor, converts to HWC.
        """
        input_name = node.input[0]
        out_name = node.output[0]

        # Read constant inputs
        starts_info = self.tensor_info.get(node.input[1]) if len(node.input) > 1 else None
        ends_info = self.tensor_info.get(node.input[2]) if len(node.input) > 2 else None
        axes_info = self.tensor_info.get(node.input[3]) if len(node.input) > 3 else None
        steps_info = self.tensor_info.get(node.input[4]) if len(node.input) > 4 else None

        starts = tuple(int(v) for v in starts_info.value.flatten()) if starts_info and starts_info.value is not None else (0,)
        ends = tuple(int(v) for v in ends_info.value.flatten()) if ends_info and ends_info.value is not None else (0,)
        if axes_info and axes_info.value is not None:
            axes = tuple(int(v) for v in axes_info.value.flatten())
        else:
            axes = tuple(range(len(starts)))
        if steps_info and steps_info.value is not None:
            steps = tuple(int(v) for v in steps_info.value.flatten())
        else:
            steps = (1,) * len(starts)

        input_info = self.tensor_info.get(input_name)
        is_channel_slice = (input_info and len(input_info.shape) == 4 and
                            len(axes) == 1 and axes[0] == 1)

        if is_channel_slice:
            # Channel-axis slice on 4D NCHW → convert to HWC
            input_tensor = self._ensure_hwc_tensor(graph, input_name)
            H, W, C_in = input_tensor.shape
            # Remap: NCHW axis 1 → HWC axis 2 (channel axis)
            start_c = max(0, starts[0])
            end_c = min(C_in, ends[0]) if ends[0] >= 0 else max(0, C_in + ends[0])
            step_c = steps[0]
            C_out = max(0, (end_c - start_c + step_c - 1) // step_c)
            out_tensor = Tensor(name=out_name, shape=(H, W, C_out), dtype=input_tensor.dtype)
            graph.tensors[out_name] = out_tensor
            # Remap axes/starts/ends to HWC
            axes = (2,)
            starts = (start_c,)
            ends = (end_c,)
        else:
            input_tensor = graph.get_tensor(input_name)
            # Compute output shape
            out_shape = list(input_tensor.shape)
            for s, e, a, st in zip(starts, ends, axes, steps):
                a = a if a >= 0 else len(out_shape) + a
                if a < len(out_shape):
                    dim = out_shape[a]
                    e_clamped = min(e, dim) if e >= 0 else max(dim + e, 0)
                    s_clamped = min(s, dim) if s >= 0 else max(dim + s, 0)
                    out_shape[a] = max(0, (e_clamped - s_clamped + abs(st) - 1) // abs(st))
            out_tensor = Tensor(name=out_name, shape=tuple(out_shape), dtype=input_tensor.dtype)
            graph.tensors[out_name] = out_tensor

        return SliceOp(
            name=node.name,
            input=input_tensor,
            output=out_tensor,
            starts=starts,
            ends=ends,
            axes=axes,
            steps=steps,
        )

    def _match_gather(self, node: Any, graph: OpGraph) -> GatherOp:
        """Match Gather node → GatherOp."""
        attrs = _get_node_attrs(node, {'axis': 0})
        axis = attrs['axis']

        input_tensor = graph.get_tensor(node.input[0])
        indices_tensor = graph.get_tensor(node.input[1])
        output_tensor = graph.get_tensor(node.output[0])

        return GatherOp(
            name=node.name,
            input=input_tensor,
            indices=indices_tensor,
            output=output_tensor,
            axis=axis,
        )

    def _match_scatternd(self, node: Any, graph: OpGraph) -> ScatterNDOp:
        """Match ScatterND node → ScatterNDOp."""
        data_tensor = graph.get_tensor(node.input[0])
        indices_tensor = graph.get_tensor(node.input[1])
        updates_tensor = graph.get_tensor(node.input[2])
        output_tensor = graph.get_tensor(node.output[0])

        return ScatterNDOp(
            name=node.name,
            data=data_tensor,
            indices=indices_tensor,
            updates=updates_tensor,
            output=output_tensor,
        )

    def _match_where(self, node: Any, graph: OpGraph) -> WhereOp:
        """Match Where node → WhereOp."""
        condition_tensor = graph.get_tensor(node.input[0])
        x_tensor = graph.get_tensor(node.input[1])
        y_tensor = graph.get_tensor(node.input[2])
        output_tensor = graph.get_tensor(node.output[0])

        return WhereOp(
            name=node.name,
            condition=condition_tensor,
            x=x_tensor,
            y=y_tensor,
            output=output_tensor,
        )

    def _match_equal(self, node: Any, graph: OpGraph) -> EqualOp:
        """Match Equal node → EqualOp."""
        a_tensor = graph.get_tensor(node.input[0])
        b_tensor = graph.get_tensor(node.input[1])
        output_tensor = graph.get_tensor(node.output[0])

        return EqualOp(
            name=node.name,
            a=a_tensor,
            b=b_tensor,
            output=output_tensor,
        )

    def _match_pow(self, node: Any, graph: OpGraph) -> 'PowOp':
        """Match Pow node → PowOp (CPU fallback)."""
        base_tensor = graph.get_tensor(node.input[0])
        exponent_tensor = graph.get_tensor(node.input[1])
        output_tensor = graph.get_tensor(node.output[0])

        return PowOp(
            name=node.name,
            base=base_tensor,
            exponent=exponent_tensor,
            output=output_tensor,
        )

    def _match_sqrt(self, node: Any, graph: OpGraph) -> 'SqrtOp':
        """Match Sqrt node → SqrtOp (CPU fallback)."""
        input_tensor = graph.get_tensor(node.input[0])
        output_tensor = graph.get_tensor(node.output[0])

        return SqrtOp(
            name=node.name,
            input=input_tensor,
            output=output_tensor,
        )

    def _match_split(self, node: Any, graph: OpGraph) -> 'SplitOp':
        """Match Split node → SplitOp (CPU fallback).

        Handles both opset < 13 (split sizes as attribute) and
        opset >= 13 (split sizes as second input tensor).
        """
        input_tensor = graph.get_tensor(node.input[0])

        # Get axis
        attrs = _get_node_attrs(node, {'axis': 0})
        axis = attrs['axis']
        if axis < 0:
            axis = len(input_tensor.shape) + axis

        dim = input_tensor.shape[axis]
        num_outputs = len(node.output)

        # Get split sizes: try attribute first (opset < 13)
        split_attr = _get_node_attrs(node, {'split': []})
        split_sizes = split_attr['split']

        if not split_sizes and len(node.input) > 1:
            # opset >= 13: split sizes from second input tensor
            split_info = self.tensor_info.get(node.input[1])
            if split_info and split_info.value is not None:
                split_sizes = [int(v) for v in split_info.value.flatten()]

        if not split_sizes:
            # Equal split
            chunk_size = dim // num_outputs
            split_sizes = [chunk_size] * num_outputs

        # Create output tensors with computed shapes
        output_tensors = []
        for i, out_name in enumerate(node.output):
            out_shape = list(input_tensor.shape)
            out_shape[axis] = split_sizes[i]
            out_tensor = Tensor(name=out_name, shape=tuple(out_shape), dtype=input_tensor.dtype)
            graph.tensors[out_name] = out_tensor
            output_tensors.append(out_tensor)

        return SplitOp(
            name=node.name,
            input=input_tensor,
            outputs=output_tensors,
            axis=axis,
            split_sizes=tuple(split_sizes),
        )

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
