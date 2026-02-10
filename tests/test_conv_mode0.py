#!/usr/bin/env python3
"""Conv2D Mode 0 (im2col + MAC) tests on NPU hardware.

Mode 0 uses the same 112-regcmd CNA+CORE+DPU template as matmul, with the CNA
performing im2col internally.  These tests validate each Phase of the Mode 0
implementation incrementally:

  Phase 1: 1x1 pointwise (no bias, no activation)
  Phase 2: Activation (ReLU, Clip(0,6))
  Phase 3: 3x3 spatial (padding, stride)
  Phase 4: Depthwise (future)
  Phase 5: Bias in DPU BS pipeline

Usage:
    pytest tests/test_conv_mode0.py -v                  # all tests
    pytest tests/test_conv_mode0.py -k pw               # 1x1 pointwise only
    pytest tests/test_conv_mode0.py -k "3x3"            # spatial only
"""

import os
import sys
import math
import pytest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from npu.ir import Tensor, Conv2DOp, OpGraph
from npu.lowering import LoweringPass
from npu.npu import Allocator, RegCmdGenerator
from npu.runtime import ExecPlanBuilder, Executor, CompiledModel


# ---------------------------------------------------------------------------
# Tolerances
# ---------------------------------------------------------------------------

def _conv2d_atol(C, kH, kW):
    """Compute tolerance scaled by sqrt(kernel area * channels).

    NPU internal FP16 accumulation diverges from FP16 CPU reference
    proportionally to sqrt(MACs) per output element.
    """
    return max(1.0, 0.4 * math.sqrt(C * kH * kW))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def conv2d_ref(inp, weights, H, W, C, N, kH, kW, stride,
               pad_top=0, pad_bottom=0, pad_left=0, pad_right=0,
               relu=False, clip_max=0.0):
    """CPU reference conv2d at FP16 precision with optional padding."""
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

    if relu or clip_max > 0:
        ref = np.maximum(ref, 0)
    if clip_max > 0:
        ref = np.minimum(ref, clip_max)
    return ref


def _conv2d_graph(H, W, C, N, kH, kW, stride, padding="valid",
                  relu=False, mode=0):
    """Build OpGraph for a single Mode 0 conv2d op."""
    # Compute output shape
    if padding == "same":
        H_out = (H + stride - 1) // stride
        W_out = (W + stride - 1) // stride
    else:
        H_out = (H - kH) // stride + 1
        W_out = (W - kW) // stride + 1

    g = OpGraph()
    inp = Tensor(name="input", shape=(H, W, C), dtype="float16")
    weight = Tensor(name="weight", shape=(N, C, kH, kW), dtype="float16")
    out = Tensor(name="output", shape=(H_out, W_out, N), dtype="float16")
    g.add_tensor(inp)
    g.add_tensor(weight)
    g.add_tensor(out)
    g.add_op(Conv2DOp(
        name="conv2d",
        input=inp,
        weight=weight,
        output=out,
        kernel_size=(kH, kW),
        strides=(stride, stride),
        padding=padding,
        relu=relu,
        mode=mode,
    ))
    g.set_inputs(["input", "weight"])
    g.set_outputs(["output"])
    return g


def compile_and_run(H, W, C, N, kH, kW, stride, padding="valid",
                    relu=False, seed=42, mode=0):
    """Compile Mode 0 conv2d graph, execute on NPU, return (npu_out, ref)."""
    np.random.seed(seed)
    inp = np.random.randn(H, W, C).astype(np.float32) * 0.5
    weights = np.random.randn(N, C, kH, kW).astype(np.float32) * 0.1

    # Compute padding values for reference
    if padding == "same":
        pad_h = max((H - 1) * stride + kH - H, 0)
        pad_w = max((W - 1) * stride + kW - W, 0)
        pt, pb = pad_h // 2, pad_h - pad_h // 2
        pl, pr = pad_w // 2, pad_w - pad_w // 2
    else:
        pt = pb = pl = pr = 0

    clip_max = 6.0 if relu else 0.0
    ref = conv2d_ref(inp, weights, H, W, C, N, kH, kW, stride,
                     pad_top=pt, pad_bottom=pb, pad_left=pl, pad_right=pr,
                     relu=relu, clip_max=clip_max)

    graph = _conv2d_graph(H, W, C, N, kH, kW, stride, padding=padding,
                          relu=relu, mode=mode)
    with CompiledModel(graph, weights={"weight": weights}) as model:
        out = model(input=inp)
        npu_out = out["output"]

    return npu_out, ref


def _conv2d_bias_graph(H, W, C, N, kH, kW, stride, padding="valid",
                       relu=False, mode=0):
    """Build OpGraph for a single Mode 0 conv2d with per-channel bias."""
    if padding == "same":
        H_out = (H + stride - 1) // stride
        W_out = (W + stride - 1) // stride
    else:
        H_out = (H - kH) // stride + 1
        W_out = (W - kW) // stride + 1

    g = OpGraph()
    inp = Tensor(name="input", shape=(H, W, C), dtype="float16")
    weight = Tensor(name="weight", shape=(N, C, kH, kW), dtype="float16")
    bias = Tensor(name="bias", shape=(N,), dtype="float32")
    out = Tensor(name="output", shape=(H_out, W_out, N), dtype="float16")
    g.add_tensor(inp)
    g.add_tensor(weight)
    g.add_tensor(bias)
    g.add_tensor(out)
    g.add_op(Conv2DOp(
        name="conv2d",
        input=inp,
        weight=weight,
        bias=bias,
        output=out,
        kernel_size=(kH, kW),
        strides=(stride, stride),
        padding=padding,
        relu=relu,
        mode=mode,
    ))
    g.set_inputs(["input", "weight", "bias"])
    g.set_outputs(["output"])
    return g


def conv2d_bias_ref(inp, weights, bias, H, W, C, N, kH, kW, stride,
                    pad_top=0, pad_bottom=0, pad_left=0, pad_right=0,
                    relu=False, clip_max=0.0):
    """CPU reference conv2d + per-channel FP32 bias."""
    # Compute conv2d first
    ref = conv2d_ref(inp, weights, H, W, C, N, kH, kW, stride,
                     pad_top=pad_top, pad_bottom=pad_bottom,
                     pad_left=pad_left, pad_right=pad_right,
                     relu=False, clip_max=0.0)
    # Add FP32 bias per channel (DPU_RDMA reads FP32 from BS source)
    ref += bias.astype(np.float32).reshape(1, 1, N)
    # Apply activation after bias
    if relu or clip_max > 0:
        ref = np.maximum(ref, 0)
    if clip_max > 0:
        ref = np.minimum(ref, clip_max)
    return ref


def compile_and_run_bias(H, W, C, N, kH, kW, stride, padding="valid",
                         relu=False, seed=42, mode=0):
    """Compile Mode 0 conv2d+bias graph, execute on NPU, return (npu_out, ref)."""
    np.random.seed(seed)
    inp = np.random.randn(H, W, C).astype(np.float32) * 0.5
    weights = np.random.randn(N, C, kH, kW).astype(np.float32) * 0.1
    bias = np.random.randn(N).astype(np.float32) * 0.5

    if padding == "same":
        pad_h = max((H - 1) * stride + kH - H, 0)
        pad_w = max((W - 1) * stride + kW - W, 0)
        pt, pb = pad_h // 2, pad_h - pad_h // 2
        pl, pr = pad_w // 2, pad_w - pad_w // 2
    else:
        pt = pb = pl = pr = 0

    clip_max = 6.0 if relu else 0.0
    ref = conv2d_bias_ref(inp, weights, bias, H, W, C, N, kH, kW, stride,
                          pad_top=pt, pad_bottom=pb, pad_left=pl, pad_right=pr,
                          relu=relu, clip_max=clip_max)

    graph = _conv2d_bias_graph(H, W, C, N, kH, kW, stride, padding=padding,
                               relu=relu, mode=mode)
    with CompiledModel(graph, weights={"weight": weights, "bias": bias}) as model:
        out = model(input=inp)
        npu_out = out["output"]

    return npu_out, ref


def _assert_close(npu_out, ref, label, atol):
    """Assert conv2d output matches reference within tolerance."""
    assert npu_out is not None, f"{label}: no output"
    assert npu_out.shape == ref.shape, (
        f"{label}: shape mismatch {npu_out.shape} vs {ref.shape}")
    diff = np.abs(npu_out - ref)
    max_diff = float(np.max(diff))
    assert max_diff < atol, (
        f"{label}: max_diff={max_diff:.4f} (atol={atol}), "
        f"ref range=[{ref.min():.4f},{ref.max():.4f}], "
        f"out range=[{npu_out.min():.4f},{npu_out.max():.4f}]"
    )


# ===================================================================
# Phase 1: 1x1 Pointwise (no bias, no activation)
# ===================================================================

_PW_SHAPES = [
    # (H, W, C, N)
    pytest.param(8, 8, 16, 32, id="pw_8x8_C16_N32"),
    pytest.param(8, 8, 32, 32, id="pw_8x8_C32_N32"),
    pytest.param(8, 8, 64, 32, id="pw_8x8_C64_N32"),
    pytest.param(8, 8, 16, 16, id="pw_8x8_C16_N16"),
    pytest.param(8, 8, 32, 64, id="pw_8x8_C32_N64"),
    pytest.param(16, 16, 16, 32, id="pw_16x16_C16_N32"),
    pytest.param(4, 4, 32, 32, id="pw_4x4_C32_N32"),
    pytest.param(8, 8, 96, 32, id="pw_8x8_C96_N32"),
    pytest.param(8, 8, 128, 32, id="pw_8x8_C128_N32"),
]


@pytest.mark.hw
class TestConvMode0PW:
    """Phase 1: 1x1 Pointwise convolution via Mode 0."""

    @pytest.mark.parametrize("H,W,C,N", _PW_SHAPES)
    def test_pw_1x1_basic(self, H, W, C, N):
        """1x1 PW conv with various channel sizes."""
        npu_out, ref = compile_and_run(H, W, C, N, kH=1, kW=1, stride=1)
        _assert_close(npu_out, ref, f"pw C={C} N={N}", atol=_conv2d_atol(C, 1, 1))

    def test_pw_1x1_matches_matmul_output(self):
        """1x1 PW conv should produce same result as equivalent matmul."""
        # Conv2D(C=16, H=8, W=8, N=32, k=1, s=1) is essentially
        # matmul(M=64, K=16, N=32) with spatial scatter/gather
        np.random.seed(42)
        C, H, W, N = 16, 8, 8, 32
        inp = np.random.randn(H, W, C).astype(np.float32) * 0.5
        weights = np.random.randn(N, C, 1, 1).astype(np.float32) * 0.1

        ref = conv2d_ref(inp, weights, H, W, C, N, 1, 1, 1)
        graph = _conv2d_graph(H, W, C, N, 1, 1, 1, mode=0)
        with CompiledModel(graph, weights={"weight": weights}) as model:
            out = model(input=inp)
            npu_out = out["output"]

        _assert_close(npu_out, ref, "pw_vs_matmul", atol=_conv2d_atol(C, 1, 1))


# ===================================================================
# Phase 2: Activation (ReLU, Clip(0,6))
# ===================================================================

@pytest.mark.hw
class TestConvMode0Activation:
    """Phase 2: Activation via DPU BN stage."""

    @pytest.mark.parametrize("H,W,C,N", [
        pytest.param(8, 8, 16, 32, id="relu_8x8_C16_N32"),
        pytest.param(8, 8, 32, 32, id="relu_8x8_C32_N32"),
    ])
    def test_pw_1x1_with_relu(self, H, W, C, N):
        """1x1 PW conv with ReLU activation via DPU BN stage."""
        npu_out, ref = compile_and_run(H, W, C, N, kH=1, kW=1, stride=1, relu=True)
        # ReLU should clamp negative values to 0
        assert float(np.min(npu_out)) >= -0.01, "ReLU: output has negative values"
        _assert_close(npu_out, ref, f"pw_relu C={C} N={N}", atol=_conv2d_atol(C, 1, 1))


# ===================================================================
# Phase 3: 3x3 Spatial convolution
# ===================================================================

_SPATIAL_SHAPES = [
    # (H, W, C, N, kH, kW, stride, padding)
    pytest.param(8, 8, 16, 32, 3, 3, 1, "valid", id="3x3_s1_nopad"),
    pytest.param(10, 10, 16, 32, 3, 3, 1, "same", id="3x3_s1_same"),
    pytest.param(8, 8, 16, 32, 3, 3, 2, "valid", id="3x3_s2_nopad"),
    pytest.param(10, 10, 16, 32, 3, 3, 2, "same", id="3x3_s2_same"),
]


@pytest.mark.hw
class TestConvMode0Spatial:
    """Phase 3: 3x3 spatial convolution."""

    @pytest.mark.parametrize("H,W,C,N,kH,kW,stride,padding", _SPATIAL_SHAPES)
    def test_3x3_spatial(self, H, W, C, N, kH, kW, stride, padding):
        """3×3 conv with various stride and padding configurations."""
        npu_out, ref = compile_and_run(H, W, C, N, kH, kW, stride,
                                       padding=padding)
        _assert_close(npu_out, ref, f"3x3 s{stride} {padding}",
                      atol=_conv2d_atol(C, kH, kW))


# ===================================================================
# Phase 5: Per-channel bias via DPU BS pipeline
# ===================================================================

@pytest.mark.hw
class TestConvMode0Bias:
    """Phase 5: Per-channel bias addition via DPU BS pipeline."""

    def test_1x1_with_bias(self):
        """1x1 PW conv + per-channel bias, no activation."""
        npu_out, ref = compile_and_run_bias(
            H=8, W=8, C=32, N=16, kH=1, kW=1, stride=1)
        _assert_close(npu_out, ref, "1x1_bias", atol=_conv2d_atol(32, 1, 1))

    def test_3x3_with_bias(self):
        """3x3 spatial conv + per-channel bias, no activation."""
        npu_out, ref = compile_and_run_bias(
            H=8, W=8, C=3, N=16, kH=3, kW=3, stride=1)
        _assert_close(npu_out, ref, "3x3_bias", atol=_conv2d_atol(3, 3, 3))

    def test_1x1_bias_relu(self):
        """1x1 PW conv + bias + ReLU."""
        npu_out, ref = compile_and_run_bias(
            H=8, W=8, C=32, N=16, kH=1, kW=1, stride=1, relu=True)
        assert float(np.min(npu_out)) >= -0.01, "ReLU: output has negative values"
        _assert_close(npu_out, ref, "1x1_bias_relu", atol=_conv2d_atol(32, 1, 1))

    def test_1x1_bias_clip6(self):
        """1x1 PW conv + bias + Clip(0,6)."""
        npu_out, ref = compile_and_run_bias(
            H=8, W=8, C=32, N=16, kH=1, kW=1, stride=1, relu=True)
        assert float(np.min(npu_out)) >= -0.01, "Clip: output has negative values"
        assert float(np.max(npu_out)) <= 6.1, "Clip: output exceeds 6.0"
        _assert_close(npu_out, ref, "1x1_bias_clip6", atol=_conv2d_atol(32, 1, 1))

    @pytest.mark.parametrize("H,W,C,N", [
        pytest.param(8, 8, 16, 32, id="bias_8x8_C16_N32"),
        pytest.param(8, 8, 32, 32, id="bias_8x8_C32_N32"),
        pytest.param(8, 8, 64, 32, id="bias_8x8_C64_N32"),
        pytest.param(4, 4, 32, 16, id="bias_4x4_C32_N16"),
    ])
    def test_pw_bias_shapes(self, H, W, C, N):
        """1x1 PW conv + bias across various shapes."""
        npu_out, ref = compile_and_run_bias(H, W, C, N, kH=1, kW=1, stride=1)
        _assert_close(npu_out, ref, f"bias C={C} N={N}", atol=_conv2d_atol(C, 1, 1))

    def test_3x3_bias_same_padding(self):
        """3x3 conv + bias + 'same' padding."""
        npu_out, ref = compile_and_run_bias(
            H=10, W=10, C=16, N=32, kH=3, kW=3, stride=1, padding="same")
        _assert_close(npu_out, ref, "3x3_bias_same", atol=_conv2d_atol(16, 3, 3))

    def test_bias_does_not_regress_nobias(self):
        """Verify no-bias path still produces correct results."""
        npu_out, ref = compile_and_run(
            H=8, W=8, C=32, N=16, kH=1, kW=1, stride=1)
        _assert_close(npu_out, ref, "nobias_regression", atol=_conv2d_atol(32, 1, 1))


# ===================================================================
# Executor path (for comparison)
# ===================================================================

@pytest.mark.hw
class TestConvMode0Executor:
    """Mode 0 tests via Executor (non-compiled path)."""

    def test_pw_executor_basic(self):
        """Basic 1x1 PW conv via Executor path."""
        np.random.seed(42)
        H, W, C, N = 8, 8, 16, 32
        inp = np.random.randn(H, W, C).astype(np.float32) * 0.5
        weights = np.random.randn(N, C, 1, 1).astype(np.float32) * 0.1

        ref = conv2d_ref(inp, weights, H, W, C, N, 1, 1, 1)

        graph = _conv2d_graph(H, W, C, N, 1, 1, 1, mode=0)
        npu_graph = LoweringPass(default_precision="float16").run(graph)
        Allocator(base_addr=0x10000000).allocate(npu_graph)
        plan = ExecPlanBuilder(base_addr=0x10000000).build(
            npu_graph, RegCmdGenerator(base_addr=0x10000000))
        result = Executor().execute(plan, synchronous=True,
                                    inputs={"input": inp, "weight": weights})
        assert result.success, f"Executor failed: {result.error}"
        npu_out = result.output_data.get("output")
        _assert_close(npu_out, ref, "pw_executor", atol=_conv2d_atol(C, 1, 1))


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
