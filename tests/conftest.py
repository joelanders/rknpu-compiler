"""Pytest configuration: auto-detect NPU hardware + shared test helpers."""

import math
import pytest
import numpy as np


# ===================================================================
# NPU hardware detection
# ===================================================================

def pytest_configure(config):
    config.addinivalue_line("markers", "hw: requires NPU hardware")


NPU_UNAVAILABLE_REASON = None


def _detect_npu():
    """Try to open the NPU device. Returns True if available.

    Probes the device the runtime actually uses (/dev/dri/renderD128 via
    npu.runtime.device.Device).  Do NOT substitute an os.path.exists check on
    /dev/rknpu: that node does not exist on this hardware, and a test guarded
    on it skips silently and permanently.
    """
    global NPU_UNAVAILABLE_REASON
    try:
        from npu.runtime.device import Device
        d = Device()
        d.close()
        return True
    except Exception as exc:
        NPU_UNAVAILABLE_REASON = f"{type(exc).__name__}: {exc}"
        return False


# Cache at import time so we only probe once per session.
NPU_AVAILABLE = _detect_npu()


def pytest_report_header(config):
    """State the hardware situation at the top of every run.

    A run in which the hardware tests silently vanished must not look like a
    run in which they passed.
    """
    if NPU_AVAILABLE:
        return "NPU hardware: AVAILABLE — @pytest.mark.hw tests will RUN"
    return [
        "NPU hardware: NOT AVAILABLE — every @pytest.mark.hw test will be "
        "SKIPPED, NOT passed.",
        f"NPU probe failure: {NPU_UNAVAILABLE_REASON}",
    ]


def pytest_collection_modifyitems(config, items):
    """Skip tests marked @pytest.mark.hw when no NPU is present."""
    if NPU_AVAILABLE:
        return
    skip_hw = pytest.mark.skip(
        reason=f"No NPU hardware detected ({NPU_UNAVAILABLE_REASON})")
    n = 0
    for item in items:
        if "hw" in item.keywords:
            item.add_marker(skip_hw)
            n += 1
    if n:
        # Loud: a skipped hardware suite is a hole in the evidence, not a pass.
        config.issue_config_time_warning(
            pytest.PytestWarning(
                f"{n} hardware test(s) skipped: no NPU detected "
                f"({NPU_UNAVAILABLE_REASON}). No NPU numerics were verified "
                f"by this run."),
            stacklevel=1)


# ===================================================================
# Shared helpers
# ===================================================================

# ---------------------------------------------------------------------------
# Tolerances
# ---------------------------------------------------------------------------
ATOL = 1.5e-2  # FP16 accumulation: ~3-4 decimal digits (accounts for FP16 intermediates)


def conv2d_atol(C, kH, kW):
    """Compute tolerance scaled by sqrt(kernel area * channels).

    NPU internal FP16 accumulation diverges from FP16 CPU reference
    proportionally to sqrt(MACs) per output element.

    This used to be ``max(1.0, 0.4 * sqrt(C * kH * kW))``.  At C=16, 1x1 that
    is 1.6 — against a reference whose own maximum is 0.81.  A tolerance that
    admits an error twice the size of the signal is not a test.  It is the
    same failure as the return-instead-of-assert class, reached through a
    wide tolerance instead of a missing assert.

    The constants below come from measurement, not from taste: across
    1x1 and 3x3 at every C that mode-0 handles correctly, the observed max
    absolute error is 2e-4 to 1e-3.  0.01 * sqrt(MACs) leaves two orders of
    magnitude of headroom over that and still refuses anything remotely
    resembling a wrong answer.
    """
    return max(0.02, 0.01 * math.sqrt(C * kH * kW))


# ---------------------------------------------------------------------------
# Random data generation
# ---------------------------------------------------------------------------

def randn_fp16(shape, seed):
    """Small-magnitude FP16-rounded random data (returns float32 array)."""
    rng = np.random.RandomState(seed)
    return (rng.randn(*shape).astype(np.float32) * 0.5).astype(np.float16).astype(np.float32)


# ---------------------------------------------------------------------------
# Assertion helpers
# ---------------------------------------------------------------------------

def assert_close(output, reference, label, atol=ATOL):
    """Assert output matches reference within atol."""
    assert output is not None, f"{label}: no output"
    # trim alignment padding if output is larger
    if output.shape != reference.shape:
        assert output.shape[0] >= reference.shape[0], \
            f"{label}: shape mismatch {output.shape} vs {reference.shape}"
        output = output[:reference.shape[0], :reference.shape[1]]
    diff = np.abs(output - reference)
    max_diff = float(np.max(diff))
    assert max_diff < atol, (
        f"{label}: max_diff={max_diff:.6f} (atol={atol}), "
        f"ref range=[{reference.min():.4f},{reference.max():.4f}], "
        f"out range=[{output.min():.4f},{output.max():.4f}]"
    )


# ---------------------------------------------------------------------------
# Compile & execute pipeline
# ---------------------------------------------------------------------------

def compile_and_execute(graph, inputs):
    """Compile *graph* and execute on real NPU hardware.

    Returns (success, outputs_dict | None, error_str | None).
    """
    from npu.runtime import Executor

    try:
        npu_graph = lower_graph(graph)
        plan = build_plan(npu_graph)
        result = Executor().execute(plan, synchronous=True, inputs=inputs)
        if not result.success:
            return False, None, result.error
        return True, result.output_data, None
    except Exception as e:
        import traceback
        return False, None, f"{type(e).__name__}: {e}\n{traceback.format_exc()}"


def lower_graph(graph):
    """Lower an OpGraph to NPU graph."""
    from npu.lowering import LoweringPass
    return LoweringPass(default_precision="float16").run(graph)


def build_plan(npu_graph):
    """Allocate and build execution plan from a lowered NPU graph."""
    from npu.backend import Allocator, RegCmdGenerator
    from npu.runtime import ExecPlanBuilder
    Allocator(base_addr=0x10000000).allocate(npu_graph)
    return ExecPlanBuilder(base_addr=0x10000000).build(
        npu_graph, RegCmdGenerator(base_addr=0x10000000))


# ---------------------------------------------------------------------------
# Graph builders
# ---------------------------------------------------------------------------

def matmul_graph(M, K, N, relu=False):
    """Build OpGraph for a single matmul op."""
    from npu.ir import Tensor, MatmulOp, OpGraph, Precision

    g = OpGraph()
    A = Tensor(name="A", shape=(M, K), dtype="float16")
    B = Tensor(name="B", shape=(K, N), dtype="float16")
    C = Tensor(name="C", shape=(M, N), dtype="float16")
    g.add_tensor(A); g.add_tensor(B); g.add_tensor(C)
    g.add_op(MatmulOp(name="matmul", A=A, B=B, C=C,
                       precision=Precision.FP16, relu=relu))
    g.set_inputs(["A", "B"]); g.set_outputs(["C"])
    return g


def mlp_graph(M, K1, K2, N):
    """Build OpGraph: matmul+relu -> matmul."""
    from npu.ir import Tensor, MatmulOp, OpGraph

    g = OpGraph()
    A_t  = Tensor(name="input",  shape=(M, K1),  dtype="float16")
    W1_t = Tensor(name="W1",     shape=(K1, K2), dtype="float16")
    h_t  = Tensor(name="hidden", shape=(M, K2),  dtype="float16")
    W2_t = Tensor(name="W2",     shape=(K2, N),  dtype="float16")
    o_t  = Tensor(name="output", shape=(M, N),   dtype="float16")
    for t in [A_t, W1_t, h_t, W2_t, o_t]:
        g.add_tensor(t)
    g.add_op(MatmulOp(name="layer1", A=A_t,  B=W1_t, C=h_t, relu=True))
    g.add_op(MatmulOp(name="layer2", A=h_t,  B=W2_t, C=o_t, relu=False))
    g.set_inputs(["input", "W1", "W2"])
    g.set_outputs(["output"])
    return g


def elementwise_graph(H, C, op_type):
    """Build OpGraph for a binary elementwise op."""
    from npu.ir import Tensor, ElementwiseOp, OpGraph

    g = OpGraph()
    A = Tensor(name="A", shape=(H, C), dtype="float16")
    B = Tensor(name="B", shape=(H, C), dtype="float16")
    Out = Tensor(name="C", shape=(H, C), dtype="float16")
    g.add_tensor(A); g.add_tensor(B); g.add_tensor(Out)
    g.add_op(ElementwiseOp(name="ew", op_type=op_type,
                            inputs=[A, B], output=Out))
    g.set_inputs(["A", "B"]); g.set_outputs(["C"])
    return g


def conv2d_graph(H, W, C, N, kH, kW, stride, padding="valid",
                 relu=False, mode=0, bias=False, residual=False, groups=1):
    """Build OpGraph for a single conv2d op (unified version).

    Supports both Mode 0 and Mode 6, 'valid' and 'same' padding,
    optional bias, residual, and grouped/depthwise convolution.
    """
    from npu.ir import Tensor, Conv2DOp, OpGraph

    if padding == "same":
        H_out = (H + stride - 1) // stride
        W_out = (W + stride - 1) // stride
    else:
        H_out = (H - kH) // stride + 1
        W_out = (W - kW) // stride + 1

    C_per_group = C // groups

    g = OpGraph()
    inp = Tensor(name="input", shape=(H, W, C), dtype="float16")
    weight = Tensor(name="weight", shape=(N, C_per_group, kH, kW), dtype="float16")
    out = Tensor(name="output", shape=(H_out, W_out, N), dtype="float16")
    g.add_tensor(inp)
    g.add_tensor(weight)
    g.add_tensor(out)

    bias_tensor = None
    residual_tensor = None
    input_names = ["input", "weight"]

    if bias:
        bias_tensor = Tensor(name="bias", shape=(N,), dtype="float32")
        g.add_tensor(bias_tensor)
        input_names.append("bias")

    if residual:
        residual_tensor = Tensor(name="residual", shape=(H_out, W_out, N), dtype="float16")
        g.add_tensor(residual_tensor)
        input_names.append("residual")

    g.add_op(Conv2DOp(
        name="conv2d",
        input=inp,
        weight=weight,
        bias=bias_tensor,
        residual=residual_tensor,
        output=out,
        kernel_size=(kH, kW),
        strides=(stride, stride),
        padding=padding,
        relu=relu,
        mode=mode,
        groups=groups,
    ))
    g.set_inputs(input_names)
    g.set_outputs(["output"])
    return g


def compute_conv2d_padding(H, W, kH, kW, stride, padding="valid"):
    """Compute per-side padding values for conv2d reference."""
    if padding == "same":
        H_out = (H + stride - 1) // stride
        W_out = (W + stride - 1) // stride
        pad_h = max((H_out - 1) * stride + kH - H, 0)
        pad_w = max((W_out - 1) * stride + kW - W, 0)
        return pad_h // 2, pad_h - pad_h // 2, pad_w // 2, pad_w - pad_w // 2
    return 0, 0, 0, 0


def conv2d_ref(inp, weights, H, W, C, N, kH, kW, stride,
               pad_top=0, pad_bottom=0, pad_left=0, pad_right=0,
               relu=False, clip_max=0.0, bias=None, residual=None):
    """CPU reference conv2d at FP16 precision with optional padding.

    Supports optional bias and residual addition matching the DPU pipeline:
    conv → BS(bias) → BN(activation) → EW(residual).
    """
    inp16 = inp.astype(np.float16).astype(np.float32)
    w16 = weights.astype(np.float16).astype(np.float32)

    # Pad input if needed
    if pad_top or pad_bottom or pad_left or pad_right:
        inp16 = np.pad(inp16,
                       ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
                       mode='constant', constant_values=0)
        H_padded = H + pad_top + pad_bottom
        W_padded = W + pad_left + pad_right
    else:
        H_padded, W_padded = H, W

    H_out = (H_padded - kH) // stride + 1
    W_out = (W_padded - kW) // stride + 1
    ref = np.zeros((H_out, W_out, N), dtype=np.float32)

    for ho in range(H_out):
        for wo in range(W_out):
            for n in range(N):
                val = 0.0
                for kh in range(kH):
                    for kw_i in range(kW):
                        hi = ho * stride + kh
                        wi = wo * stride + kw_i
                        for c in range(C):
                            val += inp16[hi, wi, c] * w16[n, c, kh, kw_i]
                ref[ho, wo, n] = val

    # BS stage: add per-channel bias
    if bias is not None:
        ref += bias.astype(np.float32).reshape(1, 1, -1)

    # BN stage: activation
    if relu or clip_max > 0:
        ref = np.maximum(ref, 0)
    if clip_max > 0:
        ref = np.minimum(ref, clip_max)

    # EW stage: add residual
    if residual is not None:
        ref += residual.astype(np.float16).astype(np.float32)

    return ref


def conv2d_depthwise_ref(inp, weight, bias=None, stride=1,
                          pad_top=0, pad_bottom=0, pad_left=0, pad_right=0,
                          relu=False, clip_max=0.0):
    """CPU reference depthwise conv2d.

    Args:
        inp: [H, W, C] input
        weight: [C, 1, kH, kW] depthwise kernel
        bias: optional [C] per-channel bias (FP32)
        stride: spatial stride
        pad_top, pad_bottom, pad_left, pad_right: per-side padding
        relu: apply ReLU
        clip_max: 0=no clip, 6.0=Clip(0,6)

    Returns:
        [H_out, W_out, C] output (FP32)
    """
    inp16 = inp.astype(np.float16).astype(np.float32)
    w16 = weight.astype(np.float16).astype(np.float32)
    C = inp.shape[2]
    kH, kW = weight.shape[2], weight.shape[3]

    if pad_top or pad_bottom or pad_left or pad_right:
        inp16 = np.pad(inp16,
                       ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
                       mode='constant', constant_values=0)

    H_padded, W_padded = inp16.shape[0], inp16.shape[1]
    H_out = (H_padded - kH) // stride + 1
    W_out = (W_padded - kW) // stride + 1
    output = np.zeros((H_out, W_out, C), dtype=np.float32)

    for h in range(H_out):
        for w in range(W_out):
            for c in range(C):
                window = inp16[h*stride:h*stride+kH, w*stride:w*stride+kW, c]
                output[h, w, c] = np.sum(window * w16[c, 0])

    if bias is not None:
        output += bias.astype(np.float32).reshape(1, 1, -1)

    if relu or clip_max > 0:
        output = np.maximum(output, 0)
    if clip_max > 0:
        output = np.minimum(output, clip_max)

    return output


def compile_and_run(H, W, C, N, kH, kW, stride, padding="valid",
                    relu=False, has_bias=False, has_residual=False,
                    groups=1, seed=42, mode=0):
    """Compile conv2d graph, execute on NPU, return (npu_out, ref)."""
    from npu.runtime import CompiledModel

    np.random.seed(seed)
    C_per_group = C // groups
    inp = np.random.randn(H, W, C).astype(np.float32) * 0.5
    weights = np.random.randn(N, C_per_group, kH, kW).astype(np.float32) * 0.1

    pt, pb, pl, pr = compute_conv2d_padding(H, W, kH, kW, stride, padding)

    # Generate residual before bias to preserve random sequence from
    # the original compile_and_run_residual function.
    residual = None
    model_inputs = {"input": inp}
    if has_residual:
        if padding == "same":
            H_out = (H + stride - 1) // stride
            W_out = (W + stride - 1) // stride
        else:
            H_out = (H - kH) // stride + 1
            W_out = (W - kW) // stride + 1
        residual = np.random.randn(H_out, W_out, N).astype(np.float32) * 0.3
        model_inputs["residual"] = residual

    bias = None
    weight_dict = {"weight": weights}
    if has_bias:
        bias = np.random.randn(N).astype(np.float32) * 0.5
        weight_dict["bias"] = bias

    # Conv2DOp(relu=True) now means a *plain* ReLU: the upper bound lives in
    # Conv2DOp.clip_max and defaults to 0.0 (= no upper bound).  This used to
    # read `6.0 if relu else 0.0`, mirroring lower_conv's hardcoded ReLU6.
    clip_max = 0.0

    # Compute reference
    if groups > 1:
        ref = conv2d_depthwise_ref(
            inp, weights, bias=bias, stride=stride,
            pad_top=pt, pad_bottom=pb, pad_left=pl, pad_right=pr,
            relu=relu, clip_max=clip_max)
    else:
        ref = conv2d_ref(
            inp, weights, H, W, C, N, kH, kW, stride,
            pad_top=pt, pad_bottom=pb, pad_left=pl, pad_right=pr,
            relu=relu, clip_max=clip_max,
            bias=bias, residual=residual)

    graph = conv2d_graph(H, W, C, N, kH, kW, stride, padding=padding,
                         relu=relu, mode=mode, bias=has_bias,
                         residual=has_residual, groups=groups)
    with CompiledModel(graph, weights=weight_dict) as model:
        out = model(**model_inputs)
        npu_out = out["output"]

    return npu_out, ref
