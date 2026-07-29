# SPDX-License-Identifier: GPL-3.0-or-later
"""ONNX op matchers for PatternMatcher.

Each function matches a specific ONNX op type and returns the corresponding
IR Op. The dispatcher `match_node` routes nodes to the appropriate matcher.
"""

from typing import Any
import numpy as np

from .onnx_loader import ONNXTensorInfo
from ._shape_inference import _get_node_attrs
from ..ir import (
    Tensor, OpGraph, MatmulOp, ElementwiseOp, ReduceMeanOp, ReduceSumOp, ShapeOp,
    LayerNormOp, RMSNormOp, SkipRMSNormOp, CastOp, Conv2DOp, MaxPoolOp, ConcatOp,
    SigmoidOp, SiLUOp, RoPEOp, RotaryEmbeddingOp, SoftmaxOp, GroupQueryAttentionOp,
    TransposeOp, SliceOp, GatherOp, ScatterNDOp, WhereOp, EqualOp,
    PowOp, SqrtOp, SplitOp, Precision,
)


def match_node(node: Any, graph: OpGraph, tensor_info: dict) -> Any:
    """Match ONNX node to IR Op.

    Args:
        node: ONNX node
        graph: OpGraph being built
        tensor_info: dict mapping tensor names to ONNXTensorInfo

    Returns:
        IR Op (MatmulOp, ElementwiseOp, etc.) or None if not matched
    """
    op_type = node.op_type

    # Be defensive around partially-resolved ONNX graphs
    tensor_refs = [n for n in list(node.input) + list(node.output) if n]
    missing = [n for n in tensor_refs if graph.get_tensor(n) is None]
    if missing:
        print(f"[PatternMatcher] Warning: skipping node '{node.name}' ({op_type}) due to missing tensors: {missing}")
        return None

    if op_type == "MatMul":
        return _match_matmul(node, graph, tensor_info)
    elif op_type == "Gemm":
        return _match_gemm(node, graph, tensor_info)
    elif op_type in ("Add", "Mul", "Sub", "Div"):
        return _match_elementwise_binary(node, op_type, graph, tensor_info)
    elif op_type in ("Relu", "Tanh"):
        return _match_elementwise_unary(node, op_type, graph, tensor_info)
    elif op_type == "Clip":
        return _match_clip(node, graph, tensor_info)
    elif op_type == "Sigmoid":
        return _match_sigmoid(node, graph, tensor_info)
    elif op_type in ("SiLU", "Swish"):
        return _match_silu(node, graph, tensor_info)
    elif op_type in ("RotaryEmbedding", "RoPE", "Rope"):
        return _match_rope(node, graph, tensor_info)
    elif op_type == "ReduceMean":
        return _match_reducemean(node, graph, tensor_info)
    elif op_type == "ReduceSum":
        return _match_reducesum(node, graph, tensor_info)
    elif op_type == "LayerNormalization":
        return _match_layernorm(node, graph, tensor_info)
    elif op_type == "SimplifiedLayerNormalization":
        return _match_simplified_layernorm(node, graph, tensor_info)
    elif op_type == "SkipSimplifiedLayerNormalization":
        return _match_skip_simplified_layernorm(node, graph, tensor_info)
    elif op_type == "Cast":
        return _match_cast(node, graph, tensor_info)
    elif op_type == "Conv":
        return _match_conv(node, graph, tensor_info)
    elif op_type == "MaxPool":
        return _match_maxpool(node, graph, tensor_info)
    elif op_type == "Concat":
        return _match_concat(node, graph, tensor_info)
    elif op_type == "Reshape":
        return _match_reshape(node, graph, tensor_info)
    elif op_type == "Shape":
        return _match_shape(node, graph, tensor_info)
    elif op_type == "Softmax":
        return _match_softmax(node, graph, tensor_info)
    elif op_type == "GroupQueryAttention":
        return _match_group_query_attention(node, graph, tensor_info)
    elif op_type == "Transpose":
        return _match_transpose(node, graph, tensor_info)
    elif op_type == "Slice":
        return _match_slice(node, graph, tensor_info)
    elif op_type == "Gather":
        return _match_gather(node, graph, tensor_info)
    elif op_type == "ScatterND":
        return _match_scatternd(node, graph, tensor_info)
    elif op_type == "Where":
        return _match_where(node, graph, tensor_info)
    elif op_type == "Equal":
        return _match_equal(node, graph, tensor_info)
    elif op_type == "Pow":
        return _match_pow(node, graph, tensor_info)
    elif op_type == "Sqrt":
        return _match_sqrt(node, graph, tensor_info)
    elif op_type == "Split":
        return _match_split(node, graph, tensor_info)
    else:
        print(f"[PatternMatcher] Warning: unsupported op type: {op_type}")
        return None


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _ensure_hwc_tensor(graph: OpGraph, name: str) -> Tensor:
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


def _maybe_broadcast_constant(src, target, src_info, target_info, graph, tensor_info, node_name, suffix):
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
        tensor_info[bc_name] = ONNXTensorInfo(
            name=bc_name, dtype=src_info.dtype, shape=target_shape,
            is_constant=True, value=data,
        )
        return bc_tensor, bc_name

    return src, src.name


# ---------------------------------------------------------------------------
# Individual op matchers
# ---------------------------------------------------------------------------

def _match_matmul(node: Any, graph: OpGraph, tensor_info: dict) -> MatmulOp:
    """Match MatMul node."""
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


def _match_gemm(node: Any, graph: OpGraph, tensor_info: dict) -> MatmulOp:
    """Match Gemm node (General Matrix Multiplication).

    ONNX Gemm is ``Y = alpha * A' * B' + beta * C`` where ``A' = A^T`` if
    ``transA`` and ``B' = B^T`` if ``transB``.  MatmulOp is only ``A @ B``
    with ``A:[M, K]``, ``B:[K, N]``.

    ``transB=1`` is the normal shape of an exported ``nn.Linear`` (weights are
    ``[out, in]``).  These attributes used to be ignored outright, so such a
    Gemm produced ``N = B.shape[1] = in_features`` — a silently wrong output
    shape rather than an error.  Now a constant ``B`` is materialised
    transposed, and everything else is rejected.
    """
    attrs = _get_node_attrs(node, {
        'alpha': 1.0,
        'beta': 1.0,
        'transA': 0,
        'transB': 0,
    })

    if float(attrs['alpha']) != 1.0:
        raise NotImplementedError(
            f"Gemm '{node.name}': alpha={attrs['alpha']} is not supported "
            f"(MatmulOp has no output scale). Fold alpha into the weights."
        )
    if float(attrs['beta']) != 1.0 and len(node.input) > 2 and node.input[2]:
        raise NotImplementedError(
            f"Gemm '{node.name}': beta={attrs['beta']} is not supported "
            f"(the fused bias is added with unit scale). Fold beta into C."
        )
    if int(attrs['transA']):
        raise NotImplementedError(
            f"Gemm '{node.name}': transA=1 is not supported. A is an "
            f"activation, so transposing it needs a real transpose op; "
            f"MatmulOp reads A as [M, K] directly and would otherwise compute "
            f"the wrong product with no error."
        )

    a_name = node.input[0]
    b_name = node.input[1]

    if len(node.input) > 2 and node.input[2]:
        c_name = node.input[2]
        output_name = node.output[0]
    else:
        c_name = None
        output_name = node.output[0]

    A = graph.get_tensor(a_name)
    B = graph.get_tensor(b_name)
    output = graph.get_tensor(output_name)

    if int(attrs['transB']):
        B = _transposed_constant(
            B, graph, tensor_info,
            reason=f"Gemm '{node.name}': transB=1",
        )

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


def _transposed_constant(B: Tensor, graph: OpGraph, tensor_info: dict,
                         *, reason: str) -> Tensor:
    """Return a new tensor holding ``B`` transposed.

    Only works when ``B`` is a rank-2 constant whose value is known, which is
    the case for every exported ``nn.Linear`` weight.  The transposed value is
    registered in *tensor_info* so that the caller's weight-collection walk
    (see ``npu.runtime.llm_cli.load_and_compile``) picks it up under the new
    name.
    """
    info = tensor_info.get(B.name)
    if len(B.shape) != 2:
        raise NotImplementedError(
            f"{reason}: B must be rank-2 to transpose, got shape "
            f"{tuple(B.shape)}."
        )
    if info is None or not info.is_constant or info.value is None:
        raise NotImplementedError(
            f"{reason}: B ({B.name!r}) is not a constant initializer, so it "
            f"cannot be transposed at compile time. MatmulOp requires "
            f"B:[K, N]; there is no transpose op that can produce it on the "
            f"NPU. Transpose the weight in the exporter instead."
        )

    value = np.ascontiguousarray(np.asarray(info.value).T)
    t_name = f"{B.name}_transposed"
    t_shape = (B.shape[1], B.shape[0])
    t_tensor = Tensor(name=t_name, shape=t_shape, dtype=B.dtype)
    graph.tensors[t_name] = t_tensor
    tensor_info[t_name] = ONNXTensorInfo(
        name=t_name, dtype=info.dtype, shape=t_shape,
        is_constant=True, value=value,
    )
    return t_tensor


def _match_elementwise_binary(node: Any, op_type: str, graph: OpGraph, tensor_info: dict) -> ElementwiseOp:
    """Match binary elementwise operation."""
    a_name = node.input[0]
    b_name = node.input[1]
    c_name = node.output[0]

    A = graph.get_tensor(a_name)
    B = graph.get_tensor(b_name)

    a_info = tensor_info.get(a_name)
    b_info = tensor_info.get(b_name)
    if a_info and b_info and A.shape != B.shape:
        A, a_name = _maybe_broadcast_constant(A, B, a_info, b_info, graph, tensor_info, node.name, 'a')
        B, b_name = _maybe_broadcast_constant(B, A, b_info, a_info, graph, tensor_info, node.name, 'b')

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


def _match_elementwise_unary(node: Any, op_type: str, graph: OpGraph, tensor_info: dict) -> 'ElementwiseOp | SoftmaxOp':
    """Match unary elementwise operation."""
    a_name = node.input[0]
    b_name = node.output[0]

    A = graph.get_tensor(a_name)

    if a_name == b_name:
        from npu.ir.tensors import Tensor
        B = Tensor(
            name=f"{b_name}_{node.name}",
            shape=A.shape,
            dtype=A.dtype,
        )
        graph.tensors[B.name] = B
    else:
        B = graph.get_tensor(b_name)

    if op_type == 'Sigmoid' and len(A.shape) == 2:
        from npu.ir.ops import SigmoidOp
        return SigmoidOp(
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


def _clip_bound(node: Any, tensor_info: dict, idx: int, attr_name: str,
                default: float | None) -> float | None:
    """Read a Clip bound from input *idx* (opset 11+) or attribute (opset 6)."""
    if len(node.input) > idx and node.input[idx]:
        info = tensor_info.get(node.input[idx])
        if info is None or not info.is_constant or info.value is None:
            raise NotImplementedError(
                f"Clip '{node.name}': the {attr_name} bound is a runtime "
                f"tensor. Only compile-time constant bounds are supported."
            )
        return float(np.asarray(info.value).reshape(-1)[0])
    for attr in node.attribute:
        if attr.name == attr_name:
            return float(attr.f)
    return default


def _match_clip(node: Any, graph: OpGraph, tensor_info: dict) -> ElementwiseOp:
    """Match Clip node → ElementwiseOp('Clip') carrying its real bounds.

    Clip is how ReLU6 (``nn.Hardtanh(0, 6)``) reaches ONNX. The bounds must
    travel with the op: fusion into a preceding Conv2D reads them back, and
    dropping them is what turned every fused ReLU into a ReLU6.
    """
    a_name = node.input[0]
    out_name = node.output[0]

    A = graph.get_tensor(a_name)
    out = graph.get_tensor(out_name)
    if out is None or out.shape != A.shape:
        out = Tensor(name=out_name, shape=A.shape, dtype=A.dtype)
        graph.tensors[out_name] = out

    clip_min = _clip_bound(node, tensor_info, 1, 'min', None)
    clip_max = _clip_bound(node, tensor_info, 2, 'max', None)

    return ElementwiseOp(
        name=node.name,
        op_type="Clip",
        inputs=[A],
        output=out,
        clip_min=clip_min,
        clip_max=clip_max,
    )


def _match_reducemean(node: Any, graph: OpGraph, tensor_info: dict) -> ReduceMeanOp:
    """Match ReduceMean node."""
    input_name = node.input[0]
    output_name = node.output[0]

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


def _match_reducesum(node: Any, graph: OpGraph, tensor_info: dict) -> ReduceSumOp:
    """Match ReduceSum node → ReduceSumOp."""
    input_name = node.input[0]
    output_name = node.output[0]
    attrs = _get_node_attrs(node, {'keepdims': True})
    keepdims = attrs['keepdims']

    axes = ()
    if len(node.input) > 1:
        axes_info = tensor_info.get(node.input[1])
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


def _match_sigmoid(node: Any, graph: OpGraph, tensor_info: dict) -> SigmoidOp:
    """Match Sigmoid node to SigmoidOp."""
    input_name = node.input[0]
    output_name = node.output[0]

    input_tensor = graph.get_tensor(input_name)
    output_tensor = graph.get_tensor(output_name)
    return SigmoidOp(
        name=node.name,
        input=input_tensor,
        output=output_tensor,
    )


def _match_silu(node: Any, graph: OpGraph, tensor_info: dict) -> SiLUOp:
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


def _match_rope(node: Any, graph: OpGraph, tensor_info: dict) -> RoPEOp:
    """Match RotaryEmbedding/RoPE custom node to RoPEOp."""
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

    if len(node.input) < 3:
        raise ValueError(f"RoPE node '{node.name}' expects at least 3 inputs")
    x = graph.get_tensor(node.input[0])
    cos = graph.get_tensor(node.input[1])
    sin = graph.get_tensor(node.input[2])
    out = graph.get_tensor(node.output[0])
    return RoPEOp(name=node.name, input=x, cos=cos, sin=sin, output=out)


def _match_layernorm(node: Any, graph: OpGraph, tensor_info: dict) -> LayerNormOp:
    """Match LayerNormalization node."""
    input_name = node.input[0]
    weight_name = node.input[1] if len(node.input) > 1 else None
    bias_name = node.input[2] if len(node.input) > 2 else None
    output_name = node.output[0]

    attrs = _get_node_attrs(node, {'epsilon': 1e-5, 'axis': -1})
    eps = attrs['epsilon']
    axis = attrs['axis']

    input_tensor = graph.get_tensor(input_name)
    output_tensor = graph.get_tensor(output_name)

    weight_tensor = graph.get_tensor(weight_name) if weight_name else None
    bias_tensor = graph.get_tensor(bias_name) if bias_name else None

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


def _match_simplified_layernorm(node: Any, graph: OpGraph, tensor_info: dict) -> RMSNormOp:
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


def _match_skip_simplified_layernorm(node: Any, graph: OpGraph, tensor_info: dict) -> SkipRMSNormOp:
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


def _match_cast(node: Any, graph: OpGraph, tensor_info: dict) -> CastOp:
    """Match Cast node."""
    input_name = node.input[0]
    output_name = node.output[0]

    to_type = None
    for attr in node.attribute:
        if attr.name == "to":
            onnx_type = attr.i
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


def _match_conv(node: Any, graph: OpGraph, tensor_info: dict) -> Conv2DOp:
    """Match Conv node → Conv2DOp."""
    attrs = _get_node_attrs(node, {
        'kernel_shape': (1, 1),
        'strides': (1, 1),
        'pads': (0, 0, 0, 0),
        'group': 1,
        # `dilations` used to be neither read nor rejected here, so a dilated
        # ONNX conv compiled to an ordinary dense one.  Read it and hand it to
        # Conv2DOp, whose validation rejects anything but (1, 1).
        'dilations': (1, 1),
    })
    kernel_shape = attrs['kernel_shape']
    strides = attrs['strides']
    pads = attrs['pads']
    group = attrs['group']
    dilations = tuple(attrs['dilations']) or (1, 1)

    padding = (pads[0], pads[2], pads[1], pads[3])

    input_tensor = _ensure_hwc_tensor(graph, node.input[0])
    H, W, C = input_tensor.shape

    weight_tensor = graph.get_tensor(node.input[1])

    bias_tensor = None
    if len(node.input) > 2 and node.input[2]:
        bias_tensor = graph.get_tensor(node.input[2])

    kH, kW = kernel_shape
    sH, sW = strides
    pt, pb, pl, pr = padding
    H_out = (H + pt + pb - kH) // sH + 1
    W_out = (W + pl + pr - kW) // sW + 1
    N_filters = weight_tensor.shape[0]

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
        dilations=dilations,
    )


def _match_maxpool(node: Any, graph: OpGraph, tensor_info: dict) -> MaxPoolOp:
    """Match MaxPool node → MaxPoolOp."""
    attrs = _get_node_attrs(node, {
        'kernel_shape': (1, 1),
        'strides': (1, 1),
        'pads': (0, 0, 0, 0),
    })
    kernel_shape = attrs['kernel_shape']
    strides = attrs['strides']
    pads = attrs['pads']

    padding = (pads[0], pads[2], pads[1], pads[3])

    input_tensor = _ensure_hwc_tensor(graph, node.input[0])
    H, W, C = input_tensor.shape

    kH, kW = kernel_shape
    sH, sW = strides
    pt, pb, pl, pr = padding
    H_out = (H + pt + pb - kH) // sH + 1
    W_out = (W + pl + pr - kW) // sW + 1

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


def _match_concat(node: Any, graph: OpGraph, tensor_info: dict) -> ConcatOp:
    """Match Concat node → ConcatOp."""
    attrs = _get_node_attrs(node, {'axis': 1})
    axis = attrs['axis']

    input_tensors = []
    for inp_name in node.input:
        t = _ensure_hwc_tensor(graph, inp_name)
        input_tensors.append(t)

    H, W, _ = input_tensors[0].shape
    total_C = sum(t.shape[-1] for t in input_tensors)

    out_name = node.output[0]
    out_tensor = Tensor(name=out_name, shape=(H, W, total_C), dtype=input_tensors[0].dtype)
    graph.tensors[out_name] = out_tensor

    return ConcatOp(
        name=node.name,
        concat_inputs=input_tensors,
        output=out_tensor,
        axis=-1,
    )


def _match_reshape(node: Any, graph: OpGraph, tensor_info: dict) -> None:
    """Match Reshape node — passthrough (no IR op)."""
    input_tensor = graph.get_tensor(node.input[0])

    shape_info = tensor_info.get(node.input[1])
    if shape_info is not None and shape_info.value is not None:
        target_shape = tuple(int(d) for d in shape_info.value.flatten())
    else:
        return None

    total_elems = 1
    for d in input_tensor.shape:
        total_elems *= d

    known_product = 1
    neg_idx = -1
    for i, d in enumerate(target_shape):
        if d == -1:
            neg_idx = i
        elif d == 0:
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

    out_name = node.output[0]
    out_tensor = Tensor(name=out_name, shape=target_shape, dtype=input_tensor.dtype)
    graph.tensors[out_name] = out_tensor

    return None


def _match_shape(node: Any, graph: OpGraph, tensor_info: dict) -> ShapeOp:
    """Match Shape node → ShapeOp."""
    input_tensor = graph.get_tensor(node.input[0])
    output_tensor = graph.get_tensor(node.output[0])
    return ShapeOp(
        name=node.name,
        input=input_tensor,
        output=output_tensor,
    )


def _match_softmax(node: Any, graph: OpGraph, tensor_info: dict) -> SoftmaxOp:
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


def _match_group_query_attention(node: Any, graph: OpGraph, tensor_info: dict) -> GroupQueryAttentionOp:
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


def _match_transpose(node: Any, graph: OpGraph, tensor_info: dict) -> TransposeOp:
    """Match Transpose node → TransposeOp."""
    attrs = _get_node_attrs(node, {'perm': ()})
    perm = attrs['perm']

    input_name = node.input[0]
    out_name = node.output[0]

    input_info = tensor_info.get(input_name)
    if perm == (0, 2, 3, 1) and input_info and len(input_info.shape) == 4:
        input_tensor = _ensure_hwc_tensor(graph, input_name)
        out_tensor = Tensor(name=out_name, shape=input_tensor.shape, dtype=input_tensor.dtype)
        graph.tensors[out_name] = out_tensor
    else:
        input_tensor = graph.get_tensor(input_name)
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


def _match_slice(node: Any, graph: OpGraph, tensor_info: dict) -> SliceOp:
    """Match Slice node → SliceOp."""
    input_name = node.input[0]
    out_name = node.output[0]

    starts_info = tensor_info.get(node.input[1]) if len(node.input) > 1 else None
    ends_info = tensor_info.get(node.input[2]) if len(node.input) > 2 else None
    axes_info = tensor_info.get(node.input[3]) if len(node.input) > 3 else None
    steps_info = tensor_info.get(node.input[4]) if len(node.input) > 4 else None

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

    input_info = tensor_info.get(input_name)
    is_channel_slice = (input_info and len(input_info.shape) == 4 and
                        len(axes) == 1 and axes[0] == 1)

    if is_channel_slice:
        input_tensor = _ensure_hwc_tensor(graph, input_name)
        H, W, C_in = input_tensor.shape
        start_c = max(0, starts[0])
        end_c = min(C_in, ends[0]) if ends[0] >= 0 else max(0, C_in + ends[0])
        step_c = steps[0]
        C_out = max(0, (end_c - start_c + step_c - 1) // step_c)
        out_tensor = Tensor(name=out_name, shape=(H, W, C_out), dtype=input_tensor.dtype)
        graph.tensors[out_name] = out_tensor
        axes = (2,)
        starts = (start_c,)
        ends = (end_c,)
    else:
        input_tensor = graph.get_tensor(input_name)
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


def _match_gather(node: Any, graph: OpGraph, tensor_info: dict) -> GatherOp:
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


def _match_scatternd(node: Any, graph: OpGraph, tensor_info: dict) -> ScatterNDOp:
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


def _match_where(node: Any, graph: OpGraph, tensor_info: dict) -> WhereOp:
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


def _match_equal(node: Any, graph: OpGraph, tensor_info: dict) -> EqualOp:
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


def _match_pow(node: Any, graph: OpGraph, tensor_info: dict) -> 'PowOp':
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


def _match_sqrt(node: Any, graph: OpGraph, tensor_info: dict) -> 'SqrtOp':
    """Match Sqrt node → SqrtOp (CPU fallback)."""
    input_tensor = graph.get_tensor(node.input[0])
    output_tensor = graph.get_tensor(node.output[0])

    return SqrtOp(
        name=node.name,
        input=input_tensor,
        output=output_tensor,
    )


def _match_split(node: Any, graph: OpGraph, tensor_info: dict) -> 'SplitOp':
    """Match Split node → SplitOp (CPU fallback)."""
    input_tensor = graph.get_tensor(node.input[0])

    attrs = _get_node_attrs(node, {'axis': 0})
    axis = attrs['axis']
    if axis < 0:
        axis = len(input_tensor.shape) + axis

    dim = input_tensor.shape[axis]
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
