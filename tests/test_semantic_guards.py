#!/usr/bin/env python3
"""Regression tests for silent-wrongness bugs in the frontend / IR / lowering.

Every test here guards a case where the compiler used to accept a graph and
produce a *different computation* than the one it was given — no exception, no
warning, just wrong numbers.  The hardware has no other failure mode, so the
property being tested is always the same one: either the compiler computes what
was asked, or it refuses out loud.

Reference: notes/opus/2026-07-29-fix-semantic-bugs.md
"""

import numpy as np
import pytest

from npu.ir import (
    Tensor, OpGraph, Conv2DOp, MatmulOp, ElementwiseOp, ReduceMeanOp, CastOp,
)
from npu.lowering import LoweringPass

from .conftest import ATOL, conv2d_atol, assert_close


# ===================================================================
# Bug 1 — `groups` was accepted and ignored unless groups == C
# ===================================================================

def _grouped_conv_ref(inp, weights, groups, stride=1):
    """CPU reference for a *grouped* conv at FP16 precision, HWC layout."""
    inp16 = inp.astype(np.float16).astype(np.float32)
    w16 = weights.astype(np.float16).astype(np.float32)
    H, W, C = inp16.shape
    N, C_per_group, kH, kW = w16.shape
    N_per_group = N // groups
    H_out = (H - kH) // stride + 1
    W_out = (W - kW) // stride + 1
    out = np.zeros((H_out, W_out, N), dtype=np.float32)
    for n in range(N):
        g = n // N_per_group
        c0 = g * C_per_group
        for ho in range(H_out):
            for wo in range(W_out):
                window = inp16[ho * stride:ho * stride + kH,
                               wo * stride:wo * stride + kW,
                               c0:c0 + C_per_group]
                out[ho, wo, n] = float(np.sum(window * w16[n].transpose(1, 2, 0)))
    return out


def test_grouped_conv_never_silently_dense():
    """groups=4 must not compile to a *dense* convolution.

    Before the fix this planned cleanly into ordinary dense conv tasks —
    ``fill_conv_mode0_descriptors()`` takes a ``groups`` argument and never
    reads it — so the NPU computed a full-channel convolution while the graph
    asked for a grouped one.  This test fails on that behaviour: either the
    compiler rejects the op, or its output matches the grouped reference.
    """
    H = W = 8
    C, N, G = 16, 16, 4
    kH = kW = 3
    rng = np.random.RandomState(7)
    inp = (rng.randn(H, W, C).astype(np.float32) * 0.5)
    weights = (rng.randn(N, C // G, kH, kW).astype(np.float32) * 0.3)

    ref = _grouped_conv_ref(inp, weights, G)

    graph = OpGraph()
    t_in = Tensor(name="input", shape=(H, W, C), dtype="float16")
    t_w = Tensor(name="weight", shape=(N, C // G, kH, kW), dtype="float16")
    t_out = Tensor(name="output", shape=ref.shape, dtype="float16")
    for t in (t_in, t_w, t_out):
        graph.add_tensor(t)

    try:
        graph.add_op(Conv2DOp(
            name="conv", input=t_in, weight=t_w, output=t_out,
            kernel_size=(kH, kW), strides=(1, 1), padding="valid",
            mode=0, groups=G,
        ))
    except NotImplementedError as exc:
        # Loud rejection is the accepted outcome.
        assert "grouped convolution" in str(exc)
        assert "groups=1" in str(exc) and "depthwise" in str(exc)
        return

    # If grouped conv ever gets implemented, it must actually be grouped.
    from npu.runtime import CompiledModel
    graph.set_inputs(["input", "weight"])
    graph.set_outputs(["output"])
    with CompiledModel(graph, weights={"weight": weights}) as model:
        npu_out = model(input=inp)["output"]
    npu_out = npu_out[:ref.shape[0], :ref.shape[1], :ref.shape[2]]
    assert np.max(np.abs(npu_out - ref)) < conv2d_atol(C // G, kH, kW), (
        "grouped conv compiled but did not compute a grouped convolution"
    )


def test_grouped_conv_with_full_width_weight_rejected():
    """The *silent* variant of the groups bug.

    A frontend that forwards ONNX/torch ``groups`` without slicing the weight
    hands over a full ``[N, C, kH, kW]`` kernel.  Pre-fix this compiled with no
    warning and computed a dense convolution: measured on hardware, the output
    matched a dense reference to 2e-3 and differed from the grouped reference
    it was asked for by 9.99 (values in [-10, 10]).
    """
    H = W = 8
    C = N = 32
    G = 4
    graph = OpGraph()
    t_in = Tensor(name="input", shape=(H, W, C), dtype="float16")
    t_w = Tensor(name="weight", shape=(N, C, 3, 3), dtype="float16")
    t_out = Tensor(name="output", shape=(6, 6, N), dtype="float16")
    for t in (t_in, t_w, t_out):
        graph.add_tensor(t)

    with pytest.raises(NotImplementedError, match="grouped convolution"):
        Conv2DOp(name="conv", input=t_in, weight=t_w, output=t_out,
                 kernel_size=(3, 3), strides=(1, 1), padding="valid",
                 mode=0, groups=G)


def test_groups_must_divide_channels():
    graph, t_in, t_w, t_out = _conv_tensors(C=16, N=16, groups=5)
    with pytest.raises(ValueError, match="does not divide"):
        Conv2DOp(name="conv", input=t_in, weight=t_w, output=t_out,
                 kernel_size=(1, 1), strides=(1, 1), padding="valid",
                 mode=0, groups=5)


def test_depthwise_and_dense_groups_still_accepted():
    """groups=1 and groups=C are the two supported cases."""
    _, t_in, t_w, t_out = _conv_tensors(C=16, N=16, groups=1)
    Conv2DOp(name="dense", input=t_in, weight=t_w, output=t_out,
             kernel_size=(1, 1), strides=(1, 1), padding="valid",
             mode=0, groups=1)

    _, t_in, t_w, t_out = _conv_tensors(C=16, N=16, groups=16)
    Conv2DOp(name="dw", input=t_in, weight=t_w, output=t_out,
             kernel_size=(1, 1), strides=(1, 1), padding="valid",
             mode=0, groups=16)


def _conv_tensors(C, N, groups, H=8, W=8, kH=1, kW=1):
    graph = OpGraph()
    t_in = Tensor(name="input", shape=(H, W, C), dtype="float16")
    c_per_group = C // groups if C % groups == 0 else 1
    t_w = Tensor(name="weight", shape=(N, c_per_group, kH, kW), dtype="float16")
    t_out = Tensor(name="output", shape=(H, W, N), dtype="float16")
    for t in (t_in, t_w, t_out):
        graph.add_tensor(t)
    return graph, t_in, t_w, t_out


# -------------------------------------------------------------------
# Bug 1b — dilation had no support anywhere and was ignored
# -------------------------------------------------------------------

def test_dilation_rejected():
    """A dilated conv must not be compiled as a dense one."""
    _, t_in, t_w, t_out = _conv_tensors(C=16, N=16, groups=1, kH=3, kW=3)
    with pytest.raises(NotImplementedError, match="dilations"):
        Conv2DOp(name="conv", input=t_in, weight=t_w, output=t_out,
                 kernel_size=(3, 3), strides=(1, 1), padding="valid",
                 mode=0, dilations=(2, 2))


def test_dilation_rejected_from_onnx():
    """The ONNX Conv matcher used not to read `dilations` at all."""
    onnx = pytest.importorskip("onnx")
    from onnx import helper, TensorProto, numpy_helper
    from npu.onnx import PatternMatcher

    w = np.random.RandomState(1).randn(8, 8, 3, 3).astype(np.float32)
    node = helper.make_node(
        "Conv", ["X", "W"], ["Y"], name="conv",
        kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1],
        dilations=[2, 2],
    )
    graph = helper.make_graph(
        [node], "g",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 8, 16, 16])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 8, 16, 16])],
        [numpy_helper.from_array(w, name="W")],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)])

    with pytest.raises(NotImplementedError, match="dilations"):
        PatternMatcher().match(model)


def test_grouped_conv_rejected_from_onnx():
    onnx = pytest.importorskip("onnx")
    from onnx import helper, TensorProto, numpy_helper
    from npu.onnx import PatternMatcher

    w = np.random.RandomState(2).randn(16, 4, 3, 3).astype(np.float32)
    node = helper.make_node(
        "Conv", ["X", "W"], ["Y"], name="conv",
        kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1], group=4,
    )
    graph = helper.make_graph(
        [node], "g",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 16, 16, 16])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 16, 16, 16])],
        [numpy_helper.from_array(w, name="W")],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)])

    with pytest.raises(NotImplementedError, match="grouped convolution"):
        PatternMatcher().match(model)


# ===================================================================
# Bug 2 — a fused ReLU on Conv2D was always ReLU6
# ===================================================================

def _conv_act_graph(H, W, C, N, act, clip_max=None):
    """conv2d (1x1, valid) -> activation, ready for FusionPass."""
    graph = OpGraph()
    t_in = Tensor(name="input", shape=(H, W, C), dtype="float16")
    t_w = Tensor(name="weight", shape=(N, C, 1, 1), dtype="float16")
    t_mid = Tensor(name="mid", shape=(H, W, N), dtype="float16")
    t_out = Tensor(name="output", shape=(H, W, N), dtype="float16")
    for t in (t_in, t_w, t_mid, t_out):
        graph.add_tensor(t)
    graph.add_op(Conv2DOp(
        name="conv", input=t_in, weight=t_w, output=t_mid,
        kernel_size=(1, 1), strides=(1, 1), padding="valid", mode=0,
    ))
    graph.add_op(ElementwiseOp(
        name="act", op_type=act, inputs=[t_mid], output=t_out,
        clip_min=0.0 if act == "Clip" else None,
        clip_max=clip_max,
    ))
    graph.set_inputs(["input", "weight"])
    graph.set_outputs(["output"])
    return graph


def test_fused_relu_is_not_relu6_in_the_ir():
    """FusionPass must record a plain ReLU as clip_max=0, not 6."""
    graph = _conv_act_graph(8, 8, 16, 16, "Relu")
    from npu.ir import FusionPass
    FusionPass().run(graph)
    conv = graph.ops[0]
    assert conv.relu is True
    assert conv.clip_max == 0.0, "a plain ReLU must not acquire an upper bound"


def test_fused_clip_keeps_its_bound_in_the_ir():
    graph = _conv_act_graph(8, 8, 16, 16, "Clip", clip_max=6.0)
    from npu.ir import FusionPass
    FusionPass().run(graph)
    conv = graph.ops[0]
    assert conv.relu is True
    assert conv.clip_max == 6.0


@pytest.mark.parametrize("act,expected_clip", [("Relu", 0.0), ("Clip", 6.0)])
def test_onnx_conv_activation_bounds_survive_to_the_ir(act, expected_clip):
    """ONNX Conv -> Relu / Clip(0, 6) must reach the IR with the right bound.

    'Clip' was not in the ONNX dispatcher at all before this change: ReLU6
    reached the matcher and was dropped with a printed warning, leaving its
    consumers with no producer.
    """
    pytest.importorskip("onnx")
    from onnx import helper, TensorProto, numpy_helper
    from npu.onnx import PatternMatcher
    from npu.ir import FusionPass

    w = np.random.RandomState(13).randn(8, 8, 3, 3).astype(np.float32)
    inits = [numpy_helper.from_array(w, name="W")]
    conv = helper.make_node("Conv", ["X", "W"], ["C"], name="conv",
                            kernel_shape=[3, 3], strides=[1, 1],
                            pads=[1, 1, 1, 1])
    if act == "Clip":
        inits += [
            numpy_helper.from_array(np.array(0.0, dtype=np.float32), name="mn"),
            numpy_helper.from_array(np.array(6.0, dtype=np.float32), name="mx"),
        ]
        node2 = helper.make_node("Clip", ["C", "mn", "mx"], ["Y"], name="act")
    else:
        node2 = helper.make_node("Relu", ["C"], ["Y"], name="act")

    graph = helper.make_graph(
        [conv, node2], "g",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 8, 16, 16])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 8, 16, 16])],
        inits,
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)])

    op_graph = PatternMatcher().match(model)
    FusionPass().run(op_graph)

    assert len(op_graph.ops) == 1
    fused = op_graph.ops[0]
    assert fused.relu is True
    assert fused.clip_max == expected_clip


def _conv_relu_reference(inp, weights, clip_max):
    """1x1 conv + activation, FP16 precision, HWC."""
    inp16 = inp.astype(np.float16).astype(np.float32)
    w16 = weights.astype(np.float16).astype(np.float32)
    ref = np.einsum('hwc,nc->hwn', inp16, w16[:, :, 0, 0])
    ref = np.maximum(ref, 0.0)
    if clip_max > 0:
        ref = np.minimum(ref, clip_max)
    return ref


@pytest.mark.hw
@pytest.mark.parametrize("act,clip_max", [("Relu", 0.0), ("Clip", 6.0)])
def test_fused_activation_matches_cpu_reference(act, clip_max):
    """The NPU must apply the activation the graph asked for.

    Inputs are scaled so that a good fraction of pre-activation values exceed
    6.  Before the fix, ``lower_conv`` set ``clip_max = 6.0 if op.relu else
    0.0``, so the ReLU case came back clamped at 6 and this comparison failed.
    """
    from npu.runtime import CompiledModel

    H = W = 8
    # C must be a multiple of 32: mode-0 1x1 conv with C < 32 has a large
    # pre-existing numeric error on this silicon (relative error > 1 even
    # without any activation), which would drown out the property under test.
    C = N = 32
    rng = np.random.RandomState(11)
    inp = (rng.randn(H, W, C).astype(np.float32) * 1.5)
    weights = (rng.randn(N, C, 1, 1).astype(np.float32) * 0.5)

    ref = _conv_relu_reference(inp, weights, clip_max)
    # The test is only meaningful if ReLU and ReLU6 actually differ here.
    unclamped = _conv_relu_reference(inp, weights, 0.0)
    assert np.max(unclamped) > 10.0, "test data does not exercise the clamp"

    graph = _conv_act_graph(H, W, C, N, act,
                            clip_max=clip_max if clip_max else None)
    with CompiledModel(graph, weights={"weight": weights}) as model:
        out = model(input=inp)["output"]
    out = out[:H, :W, :N]

    atol = conv2d_atol(C, 1, 1)
    max_diff = float(np.max(np.abs(out - ref)))
    assert max_diff < atol, (
        f"{act}: max_diff={max_diff:.4f} (atol={atol}); "
        f"npu range=[{out.min():.3f},{out.max():.3f}] "
        f"ref range=[{ref.min():.3f},{ref.max():.3f}]"
    )

    # The discriminating check: a plain ReLU must NOT come back clamped at 6.
    if clip_max == 0.0:
        assert float(out.max()) > 6.5, (
            "fused ReLU came back clamped — this is the ReLU6 bug"
        )
    else:
        assert float(out.max()) <= clip_max + 0.05


# ===================================================================
# Bug 3 — unknown dtypes silently produced fp16
# ===================================================================

@pytest.mark.parametrize("precision", ["float32", "nonsense", "float64", ""])
def test_unsupported_precision_rejected_at_ir_boundary(precision):
    """fp32 emitted regcmds byte-identical to fp16, and so did "nonsense".

    ``regcmd_gen.precision_map.get(task.precision, PREC_FP16_CFG)`` has no
    "float32" key, so anything unrecognised was reinterpreted as fp16 with no
    diagnostic.  Validation now happens at the IR boundary.
    """
    A = Tensor(name="A", shape=(64, 128), dtype="float16")
    B = Tensor(name="B", shape=(128, 64), dtype="float16")
    C = Tensor(name="C", shape=(64, 64), dtype="float16")
    with pytest.raises(ValueError, match="unsupported precision"):
        MatmulOp(name="mm", A=A, B=B, C=C, precision=precision)


@pytest.mark.parametrize("precision", ["float16", "int8", "int16", "bfloat16"])
def test_supported_precisions_still_accepted(precision):
    A = Tensor(name="A", shape=(64, 128), dtype="float16")
    B = Tensor(name="B", shape=(128, 64), dtype="float16")
    C = Tensor(name="C", shape=(64, 64), dtype="float16")
    op = MatmulOp(name="mm", A=A, B=B, C=C, precision=precision)
    assert op.precision == precision


# ===================================================================
# Bug 4 — ReduceMean and Cast crashed the plan builder
# ===================================================================

def _single_op_graph(op, inputs, outputs):
    graph = OpGraph()
    for t in inputs + outputs:
        graph.add_tensor(t)
    graph.add_op(op)
    graph.set_inputs([t.name for t in inputs])
    graph.set_outputs([t.name for t in outputs])
    return graph


def test_reducemean_rejected_with_an_actionable_message():
    """ReduceMean used to die as `ValueError: Unsupported task type` inside
    ExecPlanBuilder, after lowering and allocation had reported success."""
    t_in = Tensor(name="input", shape=(8, 64), dtype="float16")
    t_out = Tensor(name="output", shape=(8, 1), dtype="float16")
    graph = _single_op_graph(
        ReduceMeanOp(name="rm", input=t_in, output=t_out, axes=(1,)),
        [t_in], [t_out])

    with pytest.raises(NotImplementedError) as exc:
        LoweringPass().run(graph)
    msg = str(exc.value)
    assert "ReduceMean" in msg
    assert "CPU_OPS" in msg  # names the missing piece


def test_float_cast_is_folded_away():
    """A float->float Cast changes no bytes: NPU buffers are fp16 regardless
    of the (decorative) IR dtype label, so it becomes a zero-cost alias."""
    t_in = Tensor(name="input", shape=(8, 64), dtype="float32")
    t_out = Tensor(name="output", shape=(8, 64), dtype="float16")
    graph = _single_op_graph(
        CastOp(name="ct", input=t_in, output=t_out, to_type=np.float16),
        [t_in], [t_out])

    npu_graph = LoweringPass().run(graph)
    assert len(npu_graph.tasks) == 0
    assert npu_graph.tensors["output"].alias_parent is npu_graph.tensors["input"]


def test_non_float_cast_rejected():
    t_in = Tensor(name="input", shape=(8, 64), dtype="float16")
    t_out = Tensor(name="output", shape=(8, 64), dtype="int32")
    graph = _single_op_graph(
        CastOp(name="ct", input=t_in, output=t_out, to_type=np.int32),
        [t_in], [t_out])

    with pytest.raises(NotImplementedError) as exc:
        LoweringPass().run(graph)
    assert "Cast" in str(exc.value)
    assert "CPU_OPS" in str(exc.value)


@pytest.mark.hw
def test_matmul_then_float_cast_is_numerically_transparent():
    """Folding the Cast must not change the numbers."""
    from npu.runtime import CompiledModel

    M, K, N = 8, 64, 32
    rng = np.random.RandomState(3)
    a = (rng.randn(M, K).astype(np.float32) * 0.5)
    b = (rng.randn(K, N).astype(np.float32) * 0.5)
    ref = a.astype(np.float16).astype(np.float32) @ b.astype(np.float16).astype(np.float32)

    graph = OpGraph()
    t_a = Tensor(name="A", shape=(M, K), dtype="float16")
    t_b = Tensor(name="B", shape=(K, N), dtype="float16")
    t_mid = Tensor(name="mid", shape=(M, N), dtype="float16")
    t_out = Tensor(name="output", shape=(M, N), dtype="float32")
    for t in (t_a, t_b, t_mid, t_out):
        graph.add_tensor(t)
    graph.add_op(MatmulOp(name="mm", A=t_a, B=t_b, C=t_mid))
    graph.add_op(CastOp(name="ct", input=t_mid, output=t_out,
                        to_type=np.float32))
    graph.set_inputs(["A", "B"])
    graph.set_outputs(["output"])

    with CompiledModel(graph, weights={"B": b}) as model:
        out = model(A=a)["output"]
    assert_close(out, ref, "matmul+cast", atol=ATOL)


def test_elementwise_without_a_cpu_kernel_is_rejected():
    """An AbstractCpuTask naming a kernel that does not exist used to surface
    as a bare KeyError at execute time."""
    t_a = Tensor(name="A", shape=(8, 64), dtype="float16")
    t_out = Tensor(name="output", shape=(8, 64), dtype="float16")
    graph = _single_op_graph(
        ElementwiseOp(name="clip", op_type="Clip", inputs=[t_a],
                      output=t_out, clip_min=0.0, clip_max=6.0),
        [t_a], [t_out])

    with pytest.raises(NotImplementedError, match="no CPU kernel"):
        LoweringPass().run(graph)


# ===================================================================
# Bug 5 — _match_gemm ignored ONNX transB
# ===================================================================

def _gemm_model(w, *, transB, transA=0, alpha=1.0, beta=1.0, M=4):
    from onnx import helper, TensorProto, numpy_helper
    K = w.shape[1] if transB else w.shape[0]
    N = w.shape[0] if transB else w.shape[1]
    kwargs = {}
    if transB:
        kwargs['transB'] = 1
    if transA:
        kwargs['transA'] = 1
    if alpha != 1.0:
        kwargs['alpha'] = alpha
    if beta != 1.0:
        kwargs['beta'] = beta
    node = helper.make_node("Gemm", ["X", "W"], ["Y"], name="gemm", **kwargs)
    graph = helper.make_graph(
        [node], "g",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [M, K])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [M, N])],
        [numpy_helper.from_array(w, name="W")],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])


def test_gemm_transb_gives_the_right_shape():
    """transB=1 (the shape of every exported nn.Linear) used to produce
    N = in_features — a silently wrong output shape, not an error."""
    pytest.importorskip("onnx")
    from npu.onnx import PatternMatcher

    w = np.random.RandomState(5).randn(10, 128).astype(np.float32)  # [N, K]
    op_graph = PatternMatcher().match(_gemm_model(w, transB=1))

    op = op_graph.ops[0]
    assert op.K == 128
    assert op.N == 10, "transB ignored: N is in_features, not out_features"
    assert op.B.shape == (128, 10)


def test_gemm_transa_and_alpha_rejected():
    pytest.importorskip("onnx")
    from npu.onnx import PatternMatcher

    w = np.random.RandomState(6).randn(128, 10).astype(np.float32)
    with pytest.raises(NotImplementedError, match="transA"):
        PatternMatcher().match(_gemm_model(w, transB=0, transA=1))
    with pytest.raises(NotImplementedError, match="alpha"):
        PatternMatcher().match(_gemm_model(w, transB=0, alpha=2.0))


def test_gemm_transb_on_a_runtime_tensor_is_rejected():
    """A non-constant B cannot be transposed at compile time."""
    pytest.importorskip("onnx")
    from onnx import helper, TensorProto
    from npu.onnx import PatternMatcher

    node = helper.make_node("Gemm", ["X", "W"], ["Y"], name="gemm", transB=1)
    graph = helper.make_graph(
        [node], "g",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [4, 128]),
         helper.make_tensor_value_info("W", TensorProto.FLOAT, [10, 128])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [4, 10])],
        [],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)])

    with pytest.raises(NotImplementedError, match="not a constant"):
        PatternMatcher().match(model)


@pytest.mark.hw
def test_gemm_transb_matches_numpy_on_hardware():
    """End-to-end: a transposed-B Gemm must compute X @ W.T."""
    pytest.importorskip("onnx")
    from npu.onnx import PatternMatcher
    from npu.runtime import CompiledModel

    M, K, N = 8, 64, 16
    rng = np.random.RandomState(9)
    w = (rng.randn(N, K).astype(np.float32) * 0.3)   # [N, K], transB=1
    x = (rng.randn(M, K).astype(np.float32) * 0.5)

    ref = (x.astype(np.float16).astype(np.float32)
           @ w.astype(np.float16).astype(np.float32).T)

    matcher = PatternMatcher()
    op_graph = matcher.match(_gemm_model(w, transB=1, M=M))

    weights = {}
    for name in op_graph.tensors:
        info = matcher.tensor_info.get(name)
        if info is not None and info.is_constant and info.value is not None:
            weights[name] = info.value

    with CompiledModel(op_graph, weights=weights) as model:
        out = model(X=x)["Y"]

    assert_close(out, ref, "gemm transB", atol=ATOL)
