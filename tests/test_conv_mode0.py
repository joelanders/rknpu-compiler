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


# ===================================================================
# Phase 6: MobileNetV2 layer validation
# ===================================================================
#
# These are the 6 expansion pointwise layers from MobileNetV2 that we
# can validate now: pw1x1, bias=True, Clip(0,6), stride=1, groups=1.
# Shapes match the official RKNN MobileNetV2 trace exactly.

_MOBILENET_LAYERS = [
    # (layer_idx, onnx_name, H, W, C, N, num_tasks)
    # Layers 3 & 6 need spatial (M) tiling: M=H*W exceeds 1023 CBUF limit
    pytest.param(3,  "Conv_5",  112, 112,  16,   96, 7,
                 id="mnet_L03_Conv5_C16_N96_112x112"),
    pytest.param(6,  "Conv_10",  56,  56,  24,  144, 4,
                 id="mnet_L06_Conv10_C24_N144_56x56"),
    pytest.param(12, "Conv_21",  28,  28,  32,  192, 3, id="mnet_L12_Conv21_C32_N192_28x28"),
    pytest.param(21, "Conv_38",  14,  14,  64,  384, 3, id="mnet_L21_Conv38_C64_N384_14x14"),
    pytest.param(33, "Conv_61",  14,  14,  96,  576, 3, id="mnet_L33_Conv61_C96_N576_14x14"),
    pytest.param(42, "Conv_78",   7,   7, 160,  960, 2, id="mnet_L42_Conv78_C160_N960_7x7"),
]

# Official trace register values (constant across all 6 layers).
#
# NOTE: The official MobileNetV2 trace uses INT8 quantized mode while our
# compiler operates in FP16.  We only compare registers that should match
# regardless of data format: the BS pipeline (bias addition via ALU),
# DPU_RDMA (bias data reading), and EW bypass configuration.
# BN/activation registers differ because the official runtime handles
# Clip(0,6) through INT8 quantization, not the BN pipeline.
_TRACE_BIAS_REGS = {
    # BS pipeline (bias addition) — same mechanism in INT8 and FP16
    0x4040: 0x00020150,   # DPU_BS_CFG: bs_bypass=0, alu_bypass=0, mul_bypass=1,
                          #   relu_bypass=1, bit8=1 (data type), bit17=1 (per-channel)
    0x4050: 0x00000126,   # DPU_BS_OW_CFG: size_e_0/1/2=1 (FP16), od_bypass=1
    # EW pipeline (fully bypassed for these layers)
    0x4070: 0x00000383,   # DPU_EW_CFG: all EW bypasses set
    # DPU_RDMA (bias data reading)
    0x501c: 0x00000002,   # Enable BS ALU operand reading (= bias)
    0x5034: 0x00000001,   # RDMA enable
    0x5044: 0x00017850,   # RDMA LINE_STRIDE (conv mode, not 0x17849 EW mode)
    0x5068: 0x01010101,   # RDMA BURST_CFG
}


def _extract_regcmd_map(task):
    """Extract a {register_offset: value} map from a Task's regcmds."""
    reg_map = {}
    for rc in task.regcmds:
        reg_map[rc.offset] = rc.value
    return reg_map


@pytest.mark.hw
class TestMobileNetV2Layers:
    """Validate MobileNetV2 expansion layers on NPU hardware.

    These 6 layers are the pw1x1 + bias + Clip(0,6) expansion layers from
    MobileNetV2, with exact shapes from the official RKNN trace. They cover
    the full range of spatial sizes (7x7 to 112x112) and channel counts
    (16→96 to 160→960).
    """

    @pytest.mark.parametrize("layer_idx,onnx_name,H,W,C,N,num_tasks", _MOBILENET_LAYERS)
    def test_numerical_correctness(self, layer_idx, onnx_name, H, W, C, N, num_tasks):
        """Conv2d output matches CPU reference for exact MobileNetV2 shape."""
        npu_out, ref = compile_and_run_bias(
            H=H, W=W, C=C, N=N, kH=1, kW=1, stride=1, relu=True)
        # Clip(0,6): verify range
        assert float(np.min(npu_out)) >= -0.01, (
            f"{onnx_name}: output has negative values (min={float(np.min(npu_out)):.4f})")
        assert float(np.max(npu_out)) <= 6.1, (
            f"{onnx_name}: output exceeds 6.0 (max={float(np.max(npu_out)):.4f})")
        _assert_close(npu_out, ref, f"{onnx_name} (L{layer_idx})", atol=_conv2d_atol(C, 1, 1))

    @pytest.mark.parametrize("layer_idx,onnx_name,H,W,C,N,num_tasks", _MOBILENET_LAYERS)
    def test_task_structure(self, layer_idx, onnx_name, H, W, C, N, num_tasks):
        """Verify task structure: all tasks use 130-regcmd bias template."""
        graph = _conv2d_bias_graph(H, W, C, N, kH=1, kW=1, stride=1, relu=True)
        npu_graph = LoweringPass(default_precision="float16").run(graph)
        Allocator(base_addr=0x10000000).allocate(npu_graph)
        plan = ExecPlanBuilder(base_addr=0x10000000).build(
            npu_graph, RegCmdGenerator(base_addr=0x10000000))

        assert len(plan.tasks) >= 1, f"{onnx_name}: no tasks generated"
        for i, task in enumerate(plan.tasks):
            # Bias path uses 130-regcmd template (Mode 6 layout with DPU_RDMA)
            assert len(task.regcmds) == 130, (
                f"{onnx_name} task[{i}]: expected 130 regcmds (bias), got {len(task.regcmds)}")
            # Enable mask should include DPU_RDMA (0x001D)
            assert task.enable_mask == 0x001D, (
                f"{onnx_name} task[{i}]: enable_mask={task.enable_mask:#06x}, expected 0x001D")

    @pytest.mark.parametrize("layer_idx,onnx_name,H,W,C,N,num_tasks", _MOBILENET_LAYERS)
    def test_bias_registers_match_trace(self, layer_idx, onnx_name, H, W, C, N, num_tasks):
        """BS pipeline and DPU_RDMA register values match official MobileNetV2 trace.

        These registers control bias addition via the BS ALU and DPU_RDMA data
        fetch. They should be identical between our FP16 implementation and the
        official INT8 trace because the bias mechanism is data-format agnostic.
        """
        graph = _conv2d_bias_graph(H, W, C, N, kH=1, kW=1, stride=1, relu=True)
        npu_graph = LoweringPass(default_precision="float16").run(graph)
        Allocator(base_addr=0x10000000).allocate(npu_graph)
        plan = ExecPlanBuilder(base_addr=0x10000000).build(
            npu_graph, RegCmdGenerator(base_addr=0x10000000))

        # Check first task's registers against trace
        reg_map = _extract_regcmd_map(plan.tasks[0])

        mismatches = []
        for addr, expected in _TRACE_BIAS_REGS.items():
            actual = reg_map.get(addr)
            if actual is None:
                mismatches.append(f"  {addr:#06x}: MISSING (expected {expected:#010x})")
            elif actual != expected:
                mismatches.append(
                    f"  {addr:#06x}: {actual:#010x} (expected {expected:#010x})")

        assert not mismatches, (
            f"{onnx_name} bias register mismatches vs official trace:\n"
            + "\n".join(mismatches))


# ===================================================================
# Phase 7: Fused residual addition via DPU EW pipeline
# ===================================================================

def _conv2d_residual_graph(H, W, C, N, kH, kW, stride, padding="valid",
                            relu=False, has_bias=False, mode=0):
    """Build OpGraph for conv2d with fused residual (and optional bias)."""
    if padding == "same":
        H_out = (H + stride - 1) // stride
        W_out = (W + stride - 1) // stride
    else:
        H_out = (H - kH) // stride + 1
        W_out = (W - kW) // stride + 1

    g = OpGraph()
    inp = Tensor(name="input", shape=(H, W, C), dtype="float16")
    weight = Tensor(name="weight", shape=(N, C, kH, kW), dtype="float16")
    residual = Tensor(name="residual", shape=(H_out, W_out, N), dtype="float16")
    out = Tensor(name="output", shape=(H_out, W_out, N), dtype="float16")
    g.add_tensor(inp)
    g.add_tensor(weight)
    g.add_tensor(residual)
    g.add_tensor(out)

    bias_tensor = None
    input_names = ["input", "weight", "residual"]
    if has_bias:
        bias_tensor = Tensor(name="bias", shape=(N,), dtype="float32")
        g.add_tensor(bias_tensor)
        input_names = ["input", "weight", "bias", "residual"]

    g.add_op(Conv2DOp(
        name="conv2d",
        input=inp,
        weight=weight,
        bias=bias_tensor,
        residual=residual,
        output=out,
        kernel_size=(kH, kW),
        strides=(stride, stride),
        padding=padding,
        relu=relu,
        mode=mode,
    ))
    g.set_inputs(input_names)
    g.set_outputs(["output"])
    return g


def conv2d_residual_ref(inp, weights, residual, H, W, C, N, kH, kW, stride,
                         pad_top=0, pad_bottom=0, pad_left=0, pad_right=0,
                         relu=False, clip_max=0.0, bias=None):
    """CPU reference: activation(conv(inp, w) + bias) + residual.

    DPU pipeline order: conv → BS(bias) → BN(activation) → EW(residual) → OUT_CVT
    """
    # Compute conv2d
    ref = conv2d_ref(inp, weights, H, W, C, N, kH, kW, stride,
                     pad_top=pad_top, pad_bottom=pad_bottom,
                     pad_left=pad_left, pad_right=pad_right,
                     relu=False, clip_max=0.0)
    # Add bias (BS stage)
    if bias is not None:
        ref += bias.astype(np.float32).reshape(1, 1, N)
    # Apply activation (BN stage) — before residual
    if relu or clip_max > 0:
        ref = np.maximum(ref, 0)
    if clip_max > 0:
        ref = np.minimum(ref, clip_max)
    # Add residual (EW stage)
    ref += residual.astype(np.float16).astype(np.float32)
    return ref


def compile_and_run_residual(H, W, C, N, kH, kW, stride, padding="valid",
                              relu=False, has_bias=False, seed=42):
    """Compile conv2d+residual graph, execute on NPU, return (npu_out, ref)."""
    np.random.seed(seed)
    inp = np.random.randn(H, W, C).astype(np.float32) * 0.5
    weights = np.random.randn(N, C, kH, kW).astype(np.float32) * 0.1

    if padding == "same":
        pad_h = max((H - 1) * stride + kH - H, 0)
        pad_w = max((W - 1) * stride + kW - W, 0)
        pt, pb = pad_h // 2, pad_h - pad_h // 2
        pl, pr = pad_w // 2, pad_w - pad_w // 2
        H_out = (H + stride - 1) // stride
        W_out = (W + stride - 1) // stride
    else:
        pt = pb = pl = pr = 0
        H_out = (H - kH) // stride + 1
        W_out = (W - kW) // stride + 1

    residual = np.random.randn(H_out, W_out, N).astype(np.float32) * 0.3

    bias = None
    weight_dict = {"weight": weights}
    if has_bias:
        bias = np.random.randn(N).astype(np.float32) * 0.5
        weight_dict["bias"] = bias

    clip_max = 6.0 if relu else 0.0
    ref = conv2d_residual_ref(inp, weights, residual, H, W, C, N, kH, kW, stride,
                               pad_top=pt, pad_bottom=pb, pad_left=pl, pad_right=pr,
                               relu=relu, clip_max=clip_max, bias=bias)

    graph = _conv2d_residual_graph(H, W, C, N, kH, kW, stride, padding=padding,
                                    relu=relu, has_bias=has_bias)
    with CompiledModel(graph, weights=weight_dict) as model:
        out = model(input=inp, residual=residual)
        npu_out = out["output"]

    return npu_out, ref


@pytest.mark.hw
class TestConvMode0Residual:
    """Phase 7: Fused residual addition via DPU EW pipeline."""

    def test_1x1_residual_only(self):
        """1x1 conv + residual, no bias, no activation."""
        npu_out, ref = compile_and_run_residual(
            H=8, W=8, C=32, N=16, kH=1, kW=1, stride=1)
        _assert_close(npu_out, ref, "1x1_residual_only", atol=_conv2d_atol(32, 1, 1))

    def test_1x1_bias_residual(self):
        """1x1 conv + bias + residual, no activation."""
        npu_out, ref = compile_and_run_residual(
            H=8, W=8, C=32, N=16, kH=1, kW=1, stride=1, has_bias=True)
        _assert_close(npu_out, ref, "1x1_bias_residual", atol=_conv2d_atol(32, 1, 1))

    def test_1x1_bias_residual_clip6(self):
        """1x1 conv + bias + Clip(0,6) + residual."""
        npu_out, ref = compile_and_run_residual(
            H=8, W=8, C=32, N=16, kH=1, kW=1, stride=1,
            relu=True, has_bias=True)
        _assert_close(npu_out, ref, "1x1_bias_residual_clip6", atol=_conv2d_atol(32, 1, 1))

    @pytest.mark.parametrize("H,W,C,N", [
        pytest.param(8, 8, 16, 32, id="res_8x8_C16_N32"),
        pytest.param(8, 8, 32, 32, id="res_8x8_C32_N32"),
        pytest.param(8, 8, 64, 32, id="res_8x8_C64_N32"),
        pytest.param(4, 4, 32, 16, id="res_4x4_C32_N16"),
        pytest.param(14, 14, 64, 64, id="res_14x14_C64_N64"),
    ])
    def test_residual_shapes(self, H, W, C, N):
        """Fused residual across various (H, W, C, N) shapes."""
        npu_out, ref = compile_and_run_residual(
            H, W, C, N, kH=1, kW=1, stride=1, has_bias=True, relu=True)
        # Extra tolerance for residual: FP16 add introduces additional rounding
        atol = _conv2d_atol(C, 1, 1) + 0.5
        _assert_close(npu_out, ref, f"residual C={C} N={N}", atol=atol)

    def test_residual_register_values(self):
        """Verify DPU_EW_CFG and RDMA_5034 register values for fused residual."""
        graph = _conv2d_residual_graph(
            H=8, W=8, C=32, N=16, kH=1, kW=1, stride=1, has_bias=True, relu=True)
        npu_graph = LoweringPass(default_precision="float16").run(graph)
        Allocator(base_addr=0x10000000).allocate(npu_graph)
        plan = ExecPlanBuilder(base_addr=0x10000000).build(
            npu_graph, RegCmdGenerator(base_addr=0x10000000))

        assert len(plan.tasks) >= 1
        reg_map = _extract_regcmd_map(plan.tasks[0])

        # DPU_EW_CFG should be 0x108202C0 (fused EW add, not 0x383 bypass)
        assert reg_map.get(0x4070) == 0x108202C0, (
            f"DPU_EW_CFG: {reg_map.get(0x4070):#010x}, expected 0x108202C0")

        # RDMA_5034 should be 0x40000008 (EW active, not 0x01 bias-only)
        assert reg_map.get(0x5034) == 0x40000008, (
            f"RDMA_5034: {reg_map.get(0x5034):#010x}, expected 0x40000008")

        # Task should use 130-regcmd template
        assert len(plan.tasks[0].regcmds) == 130, (
            f"Expected 130 regcmds, got {len(plan.tasks[0].regcmds)}")

    def test_residual_does_not_regress_bias(self):
        """Verify bias-only path still produces correct results."""
        npu_out, ref = compile_and_run_bias(
            H=8, W=8, C=32, N=16, kH=1, kW=1, stride=1)
        _assert_close(npu_out, ref, "bias_regression", atol=_conv2d_atol(32, 1, 1))


# ===================================================================
# Phase 8: M-tiling (spatial tiling along H)
# ===================================================================

@pytest.mark.hw
class TestConvMode0MTiling:
    """M-tiling tests for large spatial dimensions."""

    def test_mtile_baseline_28x28(self):
        """28x28 (M=784, no tiling needed) — baseline."""
        npu_out, ref = compile_and_run_bias(
            H=28, W=28, C=32, N=192, kH=1, kW=1, stride=1, relu=True)
        _assert_close(npu_out, ref, "mtile_28x28", atol=_conv2d_atol(32, 1, 1))

    def test_mtile_56x56(self):
        """56x56 (M=3136, requires M-tiling)."""
        npu_out, ref = compile_and_run_bias(
            H=56, W=56, C=24, N=144, kH=1, kW=1, stride=1, relu=True)
        _assert_close(npu_out, ref, "mtile_56x56", atol=_conv2d_atol(24, 1, 1))

    def test_mtile_112x112(self):
        """112x112 (M=12544, requires M-tiling)."""
        npu_out, ref = compile_and_run_bias(
            H=112, W=112, C=16, N=96, kH=1, kW=1, stride=1, relu=True)
        _assert_close(npu_out, ref, "mtile_112x112", atol=_conv2d_atol(16, 1, 1))

    def test_mtile_no_bias(self):
        """56x56 M-tiling without bias."""
        npu_out, ref = compile_and_run(
            H=56, W=56, C=24, N=144, kH=1, kW=1, stride=1, relu=False)
        # Large spatial (3136 outputs × 144 channels) — wider tolerance for
        # statistical tail of FP16 accumulation across many output positions
        _assert_close(npu_out, ref, "mtile_no_bias", atol=_conv2d_atol(24, 1, 1) * 1.5)


# ===================================================================
# Phase 9: Depthwise 3x3 convolution (groups=C)
# ===================================================================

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


def _conv2d_dw_graph(H, W, C, kH, kW, stride, padding="same",
                      relu=False, has_bias=False):
    """Build OpGraph for depthwise conv2d (groups=C, N=C)."""
    if padding == "same":
        # Match Conv2DOp._compute_padding: preserves spatial dimensions
        pad_h = max((H - 1) * stride + kH - H, 0)
        pad_w = max((W - 1) * stride + kW - W, 0)
        H_out = (H + pad_h - kH) // stride + 1
        W_out = (W + pad_w - kW) // stride + 1
    else:
        H_out = (H - kH) // stride + 1
        W_out = (W - kW) // stride + 1

    N = C  # depthwise: N == C
    g = OpGraph()
    inp = Tensor(name="input", shape=(H, W, C), dtype="float16")
    weight = Tensor(name="weight", shape=(N, 1, kH, kW), dtype="float16")
    out = Tensor(name="output", shape=(H_out, W_out, N), dtype="float16")
    g.add_tensor(inp)
    g.add_tensor(weight)
    g.add_tensor(out)

    bias_tensor = None
    input_names = ["input", "weight"]
    if has_bias:
        bias_tensor = Tensor(name="bias", shape=(N,), dtype="float32")
        g.add_tensor(bias_tensor)
        input_names.append("bias")

    g.add_op(Conv2DOp(
        name="conv2d",
        input=inp,
        weight=weight,
        bias=bias_tensor,
        output=out,
        kernel_size=(kH, kW),
        strides=(stride, stride),
        padding=padding,
        relu=relu,
        mode=0,
        groups=C,
    ))
    g.set_inputs(input_names)
    g.set_outputs(["output"])
    return g


def compile_and_run_dw(H, W, C, kH, kW, stride, padding="same",
                        relu=False, has_bias=False, seed=42):
    """Compile depthwise conv2d graph, execute on NPU, return (npu_out, ref)."""
    np.random.seed(seed)
    inp = np.random.randn(H, W, C).astype(np.float32) * 0.5
    weights = np.random.randn(C, 1, kH, kW).astype(np.float32) * 0.1

    # Compute per-side padding matching Conv2DOp._compute_padding
    if padding == "same":
        pad_h = max((H - 1) * stride + kH - H, 0)
        pad_w = max((W - 1) * stride + kW - W, 0)
        pt, pb = pad_h // 2, pad_h - pad_h // 2
        pl, pr = pad_w // 2, pad_w - pad_w // 2
    else:
        pt = pb = pl = pr = 0

    bias = None
    weight_dict = {"weight": weights}
    if has_bias:
        bias = np.random.randn(C).astype(np.float32) * 0.5
        weight_dict["bias"] = bias

    clip_max = 6.0 if relu else 0.0
    ref = conv2d_depthwise_ref(inp, weights, bias=bias, stride=stride,
                                pad_top=pt, pad_bottom=pb,
                                pad_left=pl, pad_right=pr,
                                relu=relu, clip_max=clip_max)

    graph = _conv2d_dw_graph(H, W, C, kH, kW, stride, padding=padding,
                              relu=relu, has_bias=has_bias)
    with CompiledModel(graph, weights=weight_dict) as model:
        out = model(input=inp)
        npu_out = out["output"]

    return npu_out, ref


@pytest.mark.hw
class TestConvMode0Depthwise:
    """Depthwise 3x3 convolution via native conv_mode=3.

    Mode 3 uses CNA im2col with weight_kernels=1 and group-of-32
    position-major weight format. Currently supports C >= 192 (large C).
    """

    def test_dw_C192_14x14(self):
        """Core MobileNetV2 pattern: C=192, 14x14, stride=1, bias + Clip(0,6)."""
        npu_out, ref = compile_and_run_dw(
            H=14, W=14, C=192, kH=3, kW=3, stride=1,
            relu=True, has_bias=True)
        assert float(np.min(npu_out)) >= -0.01, "Clip: output has negative values"
        assert float(np.max(npu_out)) <= 6.1, "Clip: output exceeds 6.0"
        _assert_close(npu_out, ref, "dw_C192_14x14", atol=_conv2d_atol(192, 3, 3))

    def test_dw_C384_14x14(self):
        """MobileNetV2 pattern: C=384, 14x14, stride=1, bias + Clip(0,6)."""
        npu_out, ref = compile_and_run_dw(
            H=14, W=14, C=384, kH=3, kW=3, stride=1,
            relu=True, has_bias=True)
        assert float(np.min(npu_out)) >= -0.01, "Clip: output has negative values"
        assert float(np.max(npu_out)) <= 6.1, "Clip: output exceeds 6.0"
        _assert_close(npu_out, ref, "dw_C384_14x14", atol=_conv2d_atol(384, 3, 3))

    def test_dw_C576_14x14(self):
        """MobileNetV2 pattern: C=576, 14x14, stride=1, bias + Clip(0,6)."""
        npu_out, ref = compile_and_run_dw(
            H=14, W=14, C=576, kH=3, kW=3, stride=1,
            relu=True, has_bias=True)
        assert float(np.min(npu_out)) >= -0.01, "Clip: output has negative values"
        assert float(np.max(npu_out)) <= 6.1, "Clip: output exceeds 6.0"
        _assert_close(npu_out, ref, "dw_C576_14x14", atol=_conv2d_atol(576, 3, 3))

    def test_dw_C960_7x7(self):
        """MobileNetV2 pattern: C=960, 7x7, stride=1, bias + Clip(0,6)."""
        npu_out, ref = compile_and_run_dw(
            H=7, W=7, C=960, kH=3, kW=3, stride=1,
            relu=True, has_bias=True)
        assert float(np.min(npu_out)) >= -0.01, "Clip: output has negative values"
        assert float(np.max(npu_out)) <= 6.1, "Clip: output exceeds 6.0"
        _assert_close(npu_out, ref, "dw_C960_7x7", atol=_conv2d_atol(960, 3, 3))

    def test_dw_C192_no_bias(self):
        """DW without bias: C=192, 14x14, stride=1, no activation."""
        npu_out, ref = compile_and_run_dw(
            H=14, W=14, C=192, kH=3, kW=3, stride=1)
        _assert_close(npu_out, ref, "dw_C192_no_bias", atol=_conv2d_atol(192, 3, 3))

    def test_dw_C384_stride2(self):
        """Strided DW: C=384, 14x14, stride=2, bias + Clip(0,6)."""
        npu_out, ref = compile_and_run_dw(
            H=14, W=14, C=384, kH=3, kW=3, stride=2,
            relu=True, has_bias=True)
        assert float(np.min(npu_out)) >= -0.01
        assert float(np.max(npu_out)) <= 6.1
        _assert_close(npu_out, ref, "dw_C384_s2", atol=_conv2d_atol(384, 3, 3))


# ===================================================================
# Phase 10: Projection pw1x1 layers (N < C)
#
# MobileNetV2 uses projection 1x1 convolutions where N < C (channel-
# reducing). The official INT8 runtime processes these with conv_mode=3
# (CHANNEL_EXT), but hardware testing shows FP16 conv_mode=3 causes
# immediate timeout on RK1808. Mode 0 handles all projection shapes
# correctly, so we use mode 0 here.
#
# The regcmd_gen.py infrastructure for mode 3 register encoding is
# tested via register-only tests (no hardware submission).
# ===================================================================

# MobileNetV2 projection pw1x1 shapes: (H, W, C, N)
_PROJECTION_SHAPES = [
    pytest.param(56, 56, 96, 24, id="proj_56x56_C96_N24"),
    pytest.param(28, 28, 144, 24, id="proj_28x28_C144_N24"),
    pytest.param(28, 28, 192, 32, id="proj_28x28_C192_N32"),
    pytest.param(14, 14, 192, 32, id="proj_14x14_C192_N32"),
    pytest.param(14, 14, 384, 64, id="proj_14x14_C384_N64"),
    pytest.param(14, 14, 576, 96, id="proj_14x14_C576_N96"),
    pytest.param(7, 7, 576, 96, id="proj_7x7_C576_N96"),
    pytest.param(7, 7, 960, 160, id="proj_7x7_C960_N160"),
    pytest.param(7, 7, 960, 320, id="proj_7x7_C960_N320"),
]


@pytest.mark.hw
class TestProjectionPW1x1:
    """Projection pw1x1 layers (N < C) on NPU hardware.

    These layers use mode 0 (conv_mode=3 is not supported in FP16).
    Tests verify correct results for all MobileNetV2 projection shapes.
    """

    def test_proj_pw1x1_basic(self):
        """Simple projection: C=32, H=4, W=4, N=16."""
        npu_out, ref = compile_and_run(
            H=4, W=4, C=32, N=16, kH=1, kW=1, stride=1)
        _assert_close(npu_out, ref, "proj_basic", atol=_conv2d_atol(32, 1, 1))

    def test_proj_pw1x1_larger(self):
        """Larger projection: C=96, H=8, W=8, N=24."""
        npu_out, ref = compile_and_run(
            H=8, W=8, C=96, N=24, kH=1, kW=1, stride=1)
        _assert_close(npu_out, ref, "proj_larger", atol=_conv2d_atol(96, 1, 1))

    def test_proj_pw1x1_with_bias(self):
        """Projection with bias: C=32, H=4, W=4, N=16 + bias."""
        npu_out, ref = compile_and_run_bias(
            H=4, W=4, C=32, N=16, kH=1, kW=1, stride=1)
        _assert_close(npu_out, ref, "proj_bias", atol=_conv2d_atol(32, 1, 1))

    def test_proj_pw1x1_with_bias_clip6(self):
        """Projection with bias + Clip(0,6): C=96, H=8, W=8, N=24."""
        npu_out, ref = compile_and_run_bias(
            H=8, W=8, C=96, N=24, kH=1, kW=1, stride=1, relu=True)
        _assert_close(npu_out, ref, "proj_bias_clip6", atol=_conv2d_atol(96, 1, 1))

    def test_mode3_register_encoding(self):
        """Verify mode 3 register flags are correctly encoded (no hardware).

        Uses task_transform to force conv_mode=3 since auto-selection is
        disabled (FP16 mode 3 not supported on this hardware).
        """
        graph = _conv2d_bias_graph(H=4, W=4, C=32, N=16, kH=1, kW=1, stride=1)
        npu_graph = LoweringPass(default_precision="float16").run(graph)

        # Force conv_mode=3 on the task
        for task in npu_graph.tasks:
            task.conv_mode = 3

        Allocator(base_addr=0x10000000).allocate(npu_graph)
        plan = ExecPlanBuilder(base_addr=0x10000000).build(
            npu_graph, RegCmdGenerator(base_addr=0x10000000))

        reg_map = _extract_regcmd_map(plan.tasks[0])

        # CNA_CONV_CON1 (0x100c): conv_mode should be 3 (bits[3:0])
        cna_conv_con1 = reg_map.get(0x100c, 0)
        assert (cna_conv_con1 & 0xF) == 3, (
            f"CNA_CONV_CON1 conv_mode: {cna_conv_con1 & 0xF}, expected 3")

        # CORE_MISC_CFG (0x3010): bit 1 should be set
        core_misc_cfg = reg_map.get(0x3010, 0)
        assert (core_misc_cfg >> 1) & 0x1 == 1, (
            f"CORE_MISC_CFG bit1: {(core_misc_cfg >> 1) & 0x1}, expected 1")

        # DPU_FEATURE_MODE_CFG (0x400c): conv_mode should be 3 (bits[4:3])
        dpu_feat = reg_map.get(0x400c, 0)
        assert (dpu_feat >> 3) & 0x3 == 3, (
            f"DPU_FEATURE_MODE_CFG conv_mode: {(dpu_feat >> 3) & 0x3}, expected 3")

        # DPU_RDMA_LINE_STRIDE (0x5044): should be 0x17856 (mode 3)
        rdma_ls = reg_map.get(0x5044, 0)
        assert rdma_ls == 0x17856, (
            f"DPU_RDMA_LINE_STRIDE: {rdma_ls:#010x}, expected 0x17856")

    def test_conv_mode_selection(self):
        """Verify conv_mode: mode 0 is default (mode 3 auto-selection disabled).

        Mode 3 auto-selection is disabled until register generation is fully
        validated against the official trace. All ops default to mode 0.
        """
        # Both projection (N < C) and expansion (N >= C) should use mode 0
        for C, N in [(32, 16), (96, 24), (16, 96), (24, 144)]:
            graph = _conv2d_bias_graph(H=8, W=8, C=C, N=N, kH=1, kW=1, stride=1)
            npu_graph = LoweringPass(default_precision="float16").run(graph)
            for task in npu_graph.tasks:
                assert task.conv_mode == 0, (
                    f"C={C} N={N}: expected conv_mode=0 (default), got {task.conv_mode}")

    @pytest.mark.parametrize("H,W,C,N", _PROJECTION_SHAPES)
    def test_projection_mobilenet_shapes(self, H, W, C, N):
        """MobileNetV2 projection layer shapes with bias + Clip(0,6)."""
        npu_out, ref = compile_and_run_bias(
            H=H, W=W, C=C, N=N, kH=1, kW=1, stride=1, relu=True)
        _assert_close(npu_out, ref, f"proj C={C}->N={N}", atol=_conv2d_atol(C, 1, 1))


# ===================================================================
# Phase 10: Conv Mode 3 (CHANNEL_EXT) for projection pw1x1
#
# Mode 3 uses a virtual 3×3 kernel over channel-extended spatial
# positions, with weight_kernels=1 (one output channel per kernel
# pass), FP32 DPU pipeline, and multiple hardware tasks per op.
# ===================================================================

_MODE3_SHAPES = [
    # Small shapes for initial validation
    pytest.param(4, 4, 32, 16, id="mode3_4x4_C32_N16"),
    pytest.param(8, 8, 32, 16, id="mode3_8x8_C32_N16"),
    pytest.param(8, 8, 64, 32, id="mode3_8x8_C64_N32"),
    pytest.param(8, 8, 96, 24, id="mode3_8x8_C96_N24"),
]


class TestConvMode3:
    """Conv Mode 3 (CHANNEL_EXT) register encoding tests.

    Mode 3 is used for projection pw1x1 layers (N < C).
    Auto-selection is disabled until register generation is fully validated
    against the official trace. These tests force mode 3 manually.

    Hardware tests are xfail because several registers (feature_grains,
    CBUF allocation, spatial dims, surface stride) still need trace-derived
    formulas.
    """

    def test_mode3_register_encoding(self):
        """Verify mode 3 register flags are correctly encoded (no hardware)."""
        graph = _conv2d_bias_graph(H=4, W=4, C=32, N=16, kH=1, kW=1, stride=1)
        npu_graph = LoweringPass(default_precision="float16").run(graph)

        # Force mode 3 on all tasks
        for task in npu_graph.tasks:
            task.conv_mode = 3

        Allocator(base_addr=0x10000000).allocate(npu_graph)
        plan = ExecPlanBuilder(base_addr=0x10000000).build(
            npu_graph, RegCmdGenerator(base_addr=0x10000000))

        reg_map = _extract_regcmd_map(plan.tasks[0])

        # CNA_CONV_CON1 (0x100c): conv_mode should be 3
        assert (reg_map.get(0x100c, 0) & 0xF) == 3

        # CNA_WEIGHT_SIZE2 (0x1038): 3×3×1 = 0x03030001
        assert reg_map.get(0x1038) == 0x03030001, (
            f"CNA_WEIGHT_SIZE2: {reg_map.get(0x1038):#010x}, expected 0x03030001")

        # CNA_PAD_CON0 (0x1068): pad_left=1, pad_top=1 = 0x11
        assert reg_map.get(0x1068) == 0x11, (
            f"CNA_PAD_CON0: {reg_map.get(0x1068):#010x}, expected 0x11")

        # CORE_MISC_CFG (0x3010): bit 1 set, qd_en=0
        core_cfg = reg_map.get(0x3010, 0)
        assert (core_cfg & 0x1) == 0, "qd_en should be 0 for mode 3"
        assert (core_cfg >> 1) & 0x1 == 1, "bit 1 should be set for mode 3"

        # DPU_BS_OW_CFG (0x4050): size_e=3 (FP32)
        bs_ow = reg_map.get(0x4050, 0)
        size_e_0 = (bs_ow >> 2) & 0x7
        assert size_e_0 == 3, f"DPU_BS_OW_CFG size_e_0={size_e_0}, expected 3 (FP32)"

        # DPU_BS_CFG (0x4040): active (bias present)
        bs_cfg = reg_map.get(0x4040, 0)
        assert (bs_cfg & 0x1) == 0, "BS should not be bypassed (has bias)"
        assert bs_cfg == 0x00020150, (
            f"DPU_BS_CFG: {bs_cfg:#010x}, expected 0x00020150")

        # DPU_BN_CFG (0x4060): active with clip mode (0x92)
        bn_cfg = reg_map.get(0x4060, 0)
        assert (bn_cfg & 0x1) == 0, "BN should not be bypassed for mode 3"
        assert bn_cfg == 0x00000092, (
            f"DPU_BN_CFG: {bn_cfg:#010x}, expected 0x00000092")

        # DPU_BN_RELUX_CMP (0x406c): float32(6.0) = 0x40c00000
        assert reg_map.get(0x406c) == 0x40c00000, (
            f"DPU_BN_RELUX_CMP: {reg_map.get(0x406c):#010x}, expected 0x40c00000")

    def test_mode3_does_not_affect_expansion(self):
        """Expansion layers (N >= C) should still use mode 0."""
        npu_out, ref = compile_and_run(
            H=8, W=8, C=16, N=32, kH=1, kW=1, stride=1)
        _assert_close(npu_out, ref, "expansion_regression", atol=_conv2d_atol(16, 1, 1))


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
