# SPDX-License-Identifier: GPL-3.0-or-later
"""ONNX shape inference for PatternMatcher.

Infers output shapes for ONNX nodes based on op type and input shapes.
"""

from typing import Any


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


def infer_output_shapes(node: Any, tensor_info: dict) -> list[tuple[int, ...]]:
    """Infer output shapes for an ONNX node.

    Args:
        node: ONNX node
        tensor_info: dict mapping tensor names to ONNXTensorInfo

    Returns:
        List of output shapes
    """
    if node.op_type == 'MatMul':
        a_info = tensor_info.get(node.input[0])
        b_info = tensor_info.get(node.input[1])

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
                M = a_info.shape[-2]
                N = b_info.shape[-1]
                return [a_info.shape[:-2] + (M, N)]
        else:
            return [()]

    elif node.op_type in ('Add', 'Mul', 'Sub', 'Div'):
        a_info = tensor_info.get(node.input[0])
        if a_info:
            return [a_info.shape]
        return [()]

    elif node.op_type in ('Relu', 'Sigmoid', 'Tanh'):
        a_info = tensor_info.get(node.input[0])
        if a_info:
            return [a_info.shape]
        return [()]

    elif node.op_type == 'ReduceMean':
        a_info = tensor_info.get(node.input[0])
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
        a_info = tensor_info.get(node.input[0])
        if a_info and a_info.shape:
            attrs = _get_node_attrs(node, {'keepdims': True})
            keepdims = attrs['keepdims']

            axes = None
            if len(node.input) > 1:
                axes_info = tensor_info.get(node.input[1])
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
        a_info = tensor_info.get(node.input[0])
        if a_info and a_info.shape:
            return [(len(a_info.shape),)]
        return [()]

    elif node.op_type == 'LayerNormalization':
        a_info = tensor_info.get(node.input[0])
        if a_info:
            return [a_info.shape]
        return [()]

    elif node.op_type == 'Cast':
        a_info = tensor_info.get(node.input[0])
        if a_info:
            return [a_info.shape]
        return [()]

    elif node.op_type == 'Conv':
        a_info = tensor_info.get(node.input[0])
        w_info = tensor_info.get(node.input[1])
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
        a_info = tensor_info.get(node.input[0])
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
        attrs = _get_node_attrs(node, {'axis': 1})
        shapes = [tensor_info.get(n) for n in node.input]
        if all(s and s.shape and len(s.shape) == 4 for s in shapes):
            N_b, _, H, W = shapes[0].shape
            total_C = sum(s.shape[1] for s in shapes)
            return [(H, W, total_C)]
        return [()]

    elif node.op_type == 'Reshape':
        a_info = tensor_info.get(node.input[0])
        shape_info = tensor_info.get(node.input[1]) if len(node.input) > 1 else None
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
        a_info = tensor_info.get(node.input[0])
        b_info = tensor_info.get(node.input[1])
        if a_info and a_info.shape and b_info and b_info.shape:
            # Gemm computes A' @ B', with A' = A^T if transA and B' = B^T if
            # transB.  Ignoring transB here made a transposed-B Gemm claim an
            # output width of in_features instead of out_features.
            attrs = _get_node_attrs(node, {'transA': 0, 'transB': 0})
            M = a_info.shape[1] if int(attrs['transA']) else a_info.shape[0]
            N = b_info.shape[0] if int(attrs['transB']) else b_info.shape[1]
            return [(M, N)]
        return [()]

    elif node.op_type == 'Clip':
        a_info = tensor_info.get(node.input[0])
        if a_info:
            return [a_info.shape]
        return [()]

    elif node.op_type == 'Softmax':
        a_info = tensor_info.get(node.input[0])
        if a_info:
            return [a_info.shape]
        return [()]

    elif node.op_type == 'SimplifiedLayerNormalization':
        a_info = tensor_info.get(node.input[0])
        if a_info:
            return [a_info.shape]
        return [()]

    elif node.op_type == 'SkipSimplifiedLayerNormalization':
        a_info = tensor_info.get(node.input[0])
        out_shapes = [()] * len(node.output)
        if a_info:
            if len(out_shapes) > 0:
                out_shapes[0] = a_info.shape
            if len(out_shapes) > 3:
                out_shapes[3] = a_info.shape
        return out_shapes

    elif node.op_type == 'GroupQueryAttention':
        out_shapes = [()] * len(node.output)
        q_info = tensor_info.get(node.input[0]) if len(node.input) > 0 else None
        k_info = tensor_info.get(node.input[1]) if len(node.input) > 1 else None
        past_k_info = tensor_info.get(node.input[3]) if len(node.input) > 3 and node.input[3] else None
        past_v_info = tensor_info.get(node.input[4]) if len(node.input) > 4 and node.input[4] else None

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
        a_info = tensor_info.get(node.input[0])
        if a_info and a_info.shape:
            attrs = _get_node_attrs(node, {'perm': ()})
            perm = attrs['perm']
            if perm:
                return [tuple(a_info.shape[p] for p in perm)]
            return [a_info.shape]
        return [()]

    elif node.op_type == 'Slice':
        a_info = tensor_info.get(node.input[0])
        if a_info and a_info.shape:
            out_shape = list(a_info.shape)
            starts_info = tensor_info.get(node.input[1]) if len(node.input) > 1 else None
            ends_info = tensor_info.get(node.input[2]) if len(node.input) > 2 else None
            axes_info = tensor_info.get(node.input[3]) if len(node.input) > 3 else None
            if (starts_info and starts_info.value is not None and
                    ends_info and ends_info.value is not None):
                starts = starts_info.value.flatten().tolist()
                ends = ends_info.value.flatten().tolist()
                if axes_info and axes_info.value is not None:
                    axes = axes_info.value.flatten().tolist()
                else:
                    axes = list(range(len(starts)))
                steps_info = tensor_info.get(node.input[4]) if len(node.input) > 4 else None
                if steps_info and steps_info.value is not None:
                    steps = steps_info.value.flatten().tolist()
                else:
                    steps = [1] * len(starts)
                for s, e, a, st in zip(starts, ends, axes, steps):
                    a = a if a >= 0 else len(out_shape) + a
                    dim = out_shape[a]
                    e_clamped = min(e, dim) if e >= 0 else max(dim + e, 0)
                    s_clamped = min(s, dim) if s >= 0 else max(dim + s, 0)
                    out_shape[a] = max(0, (e_clamped - s_clamped + abs(st) - 1) // abs(st))
                return [tuple(out_shape)]
        return [()]

    elif node.op_type == 'Gather':
        a_info = tensor_info.get(node.input[0])
        idx_info = tensor_info.get(node.input[1])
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
        a_info = tensor_info.get(node.input[0])
        if a_info:
            return [a_info.shape]
        return [()]

    elif node.op_type == 'Where':
        a_info = tensor_info.get(node.input[0])
        if a_info:
            return [a_info.shape]
        return [()]

    elif node.op_type == 'Equal':
        a_info = tensor_info.get(node.input[0])
        if a_info:
            return [a_info.shape]
        return [()]

    elif node.op_type in ('Pow', 'Sqrt'):
        a_info = tensor_info.get(node.input[0])
        if a_info:
            return [a_info.shape]
        return [()]

    elif node.op_type == 'Split':
        a_info = tensor_info.get(node.input[0])
        if a_info and a_info.shape:
            attrs = _get_node_attrs(node, {'axis': 0})
            axis = attrs['axis']
            if axis < 0:
                axis = len(a_info.shape) + axis
            dim = a_info.shape[axis]
            num_outputs = len(node.output)

            split_attr = _get_node_attrs(node, {'split': []})
            split_sizes = split_attr['split']

            if not split_sizes and len(node.input) > 1:
                split_info = tensor_info.get(node.input[1])
                if split_info and split_info.value is not None:
                    split_sizes = [int(v) for v in split_info.value.flatten()]

            if not split_sizes:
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
