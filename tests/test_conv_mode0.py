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
import pytest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from npu.runtime import CompiledModel
from tests.conftest import (
    conv2d_ref, conv2d_graph, conv2d_atol, assert_close,
    compile_and_run, compile_and_execute, lower_graph, build_plan,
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
    # Phase 3D: larger spatial, boundary channels
    pytest.param(28, 28, 32, 32, id="pw_28x28_C32_N32"),
    pytest.param(14, 14, 64, 64, id="pw_14x14_C64_N64"),
    pytest.param(8, 8, 3, 32, id="pw_8x8_C3_N32"),
    pytest.param(8, 8, 160, 32, id="pw_8x8_C160_N32"),
    pytest.param(8, 16, 32, 32, id="pw_8x16_C32_N32"),
]


@pytest.mark.hw
class TestConvMode0PW:
    """Phase 1: 1x1 Pointwise convolution via Mode 0."""

    @pytest.mark.parametrize("H,W,C,N", _PW_SHAPES)
    def test_pw_1x1_basic(self, H, W, C, N):
        """1x1 PW conv with various channel sizes."""
        npu_out, ref = compile_and_run(H, W, C, N, kH=1, kW=1, stride=1)
        assert_close(npu_out, ref, f"pw C={C} N={N}", atol=conv2d_atol(C, 1, 1))

    def test_pw_1x1_matches_matmul_output(self):
        """1x1 PW conv should produce same result as equivalent matmul."""
        # Conv2D(C=16, H=8, W=8, N=32, k=1, s=1) is essentially
        # matmul(M=64, K=16, N=32) with spatial scatter/gather
        np.random.seed(42)
        C, H, W, N = 16, 8, 8, 32
        inp = np.random.randn(H, W, C).astype(np.float32) * 0.5
        weights = np.random.randn(N, C, 1, 1).astype(np.float32) * 0.1

        ref = conv2d_ref(inp, weights, H, W, C, N, 1, 1, 1)
        graph = conv2d_graph(H, W, C, N, 1, 1, 1, mode=0)
        with CompiledModel(graph, weights={"weight": weights}) as model:
            out = model(input=inp)
            npu_out = out["output"]

        assert_close(npu_out, ref, "pw_vs_matmul", atol=conv2d_atol(C, 1, 1))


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
        assert_close(npu_out, ref, f"pw_relu C={C} N={N}", atol=conv2d_atol(C, 1, 1))


# ===================================================================
# Phase 3: 3x3 Spatial convolution
# ===================================================================

_SPATIAL_SHAPES = [
    # (H, W, C, N, kH, kW, stride, padding)
    pytest.param(8, 8, 16, 32, 3, 3, 1, "valid", id="3x3_s1_nopad"),
    pytest.param(10, 10, 16, 32, 3, 3, 1, "same", id="3x3_s1_same"),
    pytest.param(8, 8, 16, 32, 3, 3, 2, "valid", id="3x3_s2_nopad"),
    pytest.param(10, 10, 16, 32, 3, 3, 2, "same", id="3x3_s2_same"),
    # Phase 3E: larger spatial, 5x5 kernel, more channels
    pytest.param(16, 16, 16, 32, 3, 3, 1, "valid", id="3x3_s1_16x16"),
    pytest.param(8, 8, 32, 16, 3, 3, 1, "valid", id="3x3_s1_C32"),
    pytest.param(14, 14, 16, 32, 3, 3, 1, "same", id="3x3_s1_same_14x14"),
    pytest.param(8, 8, 16, 32, 5, 5, 1, "valid", id="5x5_s1_nopad"),
]


@pytest.mark.hw
class TestConvMode0Spatial:
    """Phase 3: 3x3 spatial convolution."""

    @pytest.mark.parametrize("H,W,C,N,kH,kW,stride,padding", _SPATIAL_SHAPES)
    def test_3x3_spatial(self, H, W, C, N, kH, kW, stride, padding):
        """3×3 conv with various stride and padding configurations."""
        npu_out, ref = compile_and_run(H, W, C, N, kH, kW, stride,
                                       padding=padding)
        assert_close(npu_out, ref, f"3x3 s{stride} {padding}",
                      atol=conv2d_atol(C, kH, kW))


# ===================================================================
# Phase 5: Per-channel bias via DPU BS pipeline
# ===================================================================

_BIAS_SHAPES = [
    pytest.param(8, 8, 16, 32, 1, 1, 1, "valid", id="bias_8x8_C16_N32"),
    pytest.param(8, 8, 32, 32, 1, 1, 1, "valid", id="bias_8x8_C32_N32"),
    pytest.param(8, 8, 64, 32, 1, 1, 1, "valid", id="bias_8x8_C64_N32"),
    pytest.param(4, 4, 32, 16, 1, 1, 1, "valid", id="bias_4x4_C32_N16"),
    # formerly individual tests:
    pytest.param(8, 8, 32, 16, 1, 1, 1, "valid", id="bias_1x1_C32_N16"),
    pytest.param(8, 8, 3, 16, 3, 3, 1, "valid", id="bias_3x3_C3_N16"),
    pytest.param(10, 10, 16, 32, 3, 3, 1, "same", id="bias_3x3_same_C16_N32"),
]


@pytest.mark.hw
class TestConvMode0Bias:
    """Phase 5: Per-channel bias addition via DPU BS pipeline."""

    @pytest.mark.parametrize("H,W,C,N,kH,kW,stride,padding", _BIAS_SHAPES)
    def test_bias_shapes(self, H, W, C, N, kH, kW, stride, padding):
        """Conv + per-channel bias across various shapes."""
        npu_out, ref = compile_and_run(H, W, C, N, kH, kW, stride,
                                             padding=padding, has_bias=True)
        assert_close(npu_out, ref, f"bias C={C} N={N} k{kH}x{kW}",
                      atol=conv2d_atol(C, kH, kW))

    def test_1x1_bias_clip6(self):
        """1x1 PW conv + bias + Clip(0,6)."""
        npu_out, ref = compile_and_run(
            H=8, W=8, C=32, N=16, kH=1, kW=1, stride=1, relu=True, has_bias=True)
        assert float(np.min(npu_out)) >= -0.01, "Clip: output has negative values"
        assert float(np.max(npu_out)) <= 6.1, "Clip: output exceeds 6.0"
        assert_close(npu_out, ref, "1x1_bias_clip6", atol=conv2d_atol(32, 1, 1))

    def test_bias_does_not_regress_nobias(self):
        """Verify no-bias path still produces correct results."""
        npu_out, ref = compile_and_run(
            H=8, W=8, C=32, N=16, kH=1, kW=1, stride=1)
        assert_close(npu_out, ref, "nobias_regression", atol=conv2d_atol(32, 1, 1))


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

        graph = conv2d_graph(H, W, C, N, 1, 1, 1, mode=0)
        ok, out, err = compile_and_execute(graph, {"input": inp, "weight": weights})
        assert ok, f"Executor failed: {err}"
        assert_close(out["output"], ref, "pw_executor", atol=conv2d_atol(C, 1, 1))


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
# NOTE: The official MobileNetV2 trace uses FP16 mode (do_quantization=False).
# Rockchip performs cross-op activation fusion: Clip(0,6) from expansion ops
# is fused into the preceding projection op's BN writeback. We compare only
# the BS pipeline, DPU_RDMA, and EW registers which are unaffected by this
# fusion and by the Mode 0 vs Mode 3 choice.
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
        npu_out, ref = compile_and_run(
            H=H, W=W, C=C, N=N, kH=1, kW=1, stride=1, relu=True, has_bias=True)
        # Clip(0,6): verify range
        assert float(np.min(npu_out)) >= -0.01, (
            f"{onnx_name}: output has negative values (min={float(np.min(npu_out)):.4f})")
        assert float(np.max(npu_out)) <= 6.1, (
            f"{onnx_name}: output exceeds 6.0 (max={float(np.max(npu_out)):.4f})")
        assert_close(npu_out, ref, f"{onnx_name} (L{layer_idx})", atol=conv2d_atol(C, 1, 1))

    @pytest.mark.parametrize("layer_idx,onnx_name,H,W,C,N,num_tasks", _MOBILENET_LAYERS)
    def test_task_structure(self, layer_idx, onnx_name, H, W, C, N, num_tasks):
        """Verify task structure: all tasks use 130-regcmd bias template."""
        graph = conv2d_graph(H, W, C, N, kH=1, kW=1, stride=1, relu=True, bias=True)
        npu_graph = lower_graph(graph)
        plan = build_plan(npu_graph)

        assert len(plan.tasks) >= 1, f"{onnx_name}: no tasks generated"
        for i, task in enumerate(plan.tasks):
            # 3-task pipeline: ping=130, pong=126, PPU=30
            assert len(task.regcmds) in (130, 126, 30), (
                f"{onnx_name} task[{i}]: expected 130/126/30 regcmds, got {len(task.regcmds)}")
            # CNA+DPU tasks use 0x001D, PPU tasks use 0x0060
            assert task.enable_mask in (0x001D, 0x0060), (
                f"{onnx_name} task[{i}]: enable_mask={task.enable_mask:#06x}, expected 0x001D or 0x0060")

    @pytest.mark.parametrize("layer_idx,onnx_name,H,W,C,N,num_tasks", _MOBILENET_LAYERS)
    def test_bias_registers_match_trace(self, layer_idx, onnx_name, H, W, C, N, num_tasks):
        """BS pipeline and DPU_RDMA register values match official MobileNetV2 trace.

        These registers control bias addition via the BS ALU and DPU_RDMA data
        fetch. They should be identical between our FP16 implementation and the
        official INT8 trace because the bias mechanism is data-format agnostic.
        """
        graph = conv2d_graph(H, W, C, N, kH=1, kW=1, stride=1, relu=True, bias=True)
        npu_graph = lower_graph(graph)
        plan = build_plan(npu_graph)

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
# Input-channel alignment: C_wt aligned and not aligned to 32
# ===================================================================

# _cna_regcfg.fill_conv_mode0_descriptors computes
#     C_wt = align_up(C, 8) if 0 < C % 32 <= 8 else align_up(C, 16)
# and uses it for weight_bytes_per_kernel and data_entries; the weight packer
# must use the same channel count per tap (weight_pack._pack_mode0_weights).
# Both groups must be exact.
_C_WT_ALIGNED = [20, 24, 28, 32, 64, 96, 128]     # C_wt % 32 == 0
_C_WT_UNALIGNED = [4, 8, 12, 16, 40, 48]          # C_wt % 32 != 0


@pytest.mark.hw
class TestConvMode0Alignment:
    """Mode-0 1x1 conv accuracy as a function of the input channel count."""

    @pytest.mark.parametrize("C", _C_WT_ALIGNED)
    def test_c_wt_32_aligned_is_exact(self, C):
        """C values whose CNA channel count is 32-aligned must be exact."""
        npu_out, ref = compile_and_run(8, 8, C, 32, kH=1, kW=1, stride=1)
        assert_close(npu_out, ref, f"conv 1x1 C={C}", atol=conv2d_atol(C, 1, 1))

    @pytest.mark.parametrize("C", _C_WT_UNALIGNED)
    def test_c_wt_unaligned_is_exact(self, C):
        """C with 0 < C % 32 <= 16 (C_wt not 32-aligned) is exact too.

        The weights must be packed with C_wt-channel kernels to match the
        descriptor; see weight_pack._pack_mode0_weights.
        """
        npu_out, ref = compile_and_run(8, 8, C, 32, kH=1, kW=1, stride=1)
        assert_close(npu_out, ref, f"conv 1x1 C={C}", atol=conv2d_atol(C, 1, 1))

    @pytest.mark.parametrize("C", [3, 16, 48, 64, 96])
    def test_spatial_3x3_any_c(self, C):
        """3x3 conv across aligned and unaligned C (block order per tap)."""
        npu_out, ref = compile_and_run(8, 8, C, 24, kH=3, kW=3, stride=1)
        assert_close(npu_out, ref, f"conv 3x3 C={C}", atol=conv2d_atol(C, 3, 3))


# ===================================================================
# Phase 7: Fused residual addition via DPU EW pipeline
# ===================================================================


_RESIDUAL_SHAPES = [
    pytest.param(8, 8, 32, 16, False, False, id="res_nobias_norelu"),
    pytest.param(8, 8, 32, 16, True, False, id="res_bias_norelu"),
    pytest.param(8, 8, 32, 16, True, True, id="res_bias_clip6"),
    # original entries:
    pytest.param(8, 8, 16, 32, True, True, id="res_8x8_C16_N32"),
    pytest.param(8, 8, 32, 32, True, True, id="res_8x8_C32_N32"),
    pytest.param(8, 8, 64, 32, True, True, id="res_8x8_C64_N32"),
    pytest.param(4, 4, 32, 16, True, True, id="res_4x4_C32_N16"),
    pytest.param(14, 14, 64, 64, True, True, id="res_14x14_C64_N64"),
]


@pytest.mark.hw
class TestConvMode0Residual:
    """Phase 7: Fused residual addition via DPU EW pipeline."""

    @pytest.mark.parametrize("H,W,C,N,has_bias,relu", _RESIDUAL_SHAPES)
    def test_residual_shapes(self, H, W, C, N, has_bias, relu):
        """Fused residual across various (H, W, C, N) shapes and options."""
        npu_out, ref = compile_and_run(
            H, W, C, N, kH=1, kW=1, stride=1,
            has_bias=has_bias, has_residual=True, relu=relu)
        # Extra tolerance for residual: FP16 add + EW counter noise across tests
        atol = conv2d_atol(C, 1, 1) + 1.0
        assert_close(npu_out, ref, f"residual C={C} N={N}", atol=atol)

    def test_residual_is_separate_ew_task(self):
        """A conv residual is lowered to conv + standalone EW Add.

        The DPU's fused residual reader (ERDMA) reads its operand as
        16-channel atoms, while conv outputs are 8-channel surfaces, so the
        fused path read residuals from earlier layers with the wrong layout.
        """
        graph = conv2d_graph(
            H=8, W=8, C=32, N=16, kH=1, kW=1, stride=1, bias=True, residual=True, relu=True)
        npu_graph = lower_graph(graph)
        kinds = [type(t).__name__ for t in npu_graph.tasks]
        assert kinds == ['AbstractConv2DTask', 'AbstractElementwiseTask'], kinds
        assert not npu_graph.tasks[0].has_residual
        plan = build_plan(npu_graph)
        reg_map = _extract_regcmd_map(plan.tasks[0])
        assert reg_map.get(0x5034) == 0x01, "conv task must not enable ERDMA"

    def test_residual_does_not_regress_bias(self):
        """Verify bias-only path still produces correct results."""
        npu_out, ref = compile_and_run(
            H=8, W=8, C=32, N=16, kH=1, kW=1, stride=1, has_bias=True)
        assert_close(npu_out, ref, "bias_regression", atol=conv2d_atol(32, 1, 1))


# ===================================================================
# Phase 8: M-tiling (spatial tiling along H)
# ===================================================================

_MTILE_SHAPES = [
    pytest.param(28, 28, 32, 192, id="mtile_28x28_C32_N192"),
    pytest.param(56, 56, 24, 144, id="mtile_56x56_C24_N144"),
    pytest.param(112, 112, 16, 96, id="mtile_112x112_C16_N96"),
]


@pytest.mark.hw
class TestConvMode0MTiling:
    """M-tiling tests for large spatial dimensions."""

    @pytest.mark.parametrize("H,W,C,N", _MTILE_SHAPES)
    def test_mtile_bias_clip(self, H, W, C, N):
        """M-tiling with bias + Clip(0,6)."""
        npu_out, ref = compile_and_run(
            H=H, W=W, C=C, N=N, kH=1, kW=1, stride=1, relu=True, has_bias=True)
        assert_close(npu_out, ref, f"mtile_{H}x{W}", atol=conv2d_atol(C, 1, 1))

    def test_mtile_no_bias(self):
        """56x56 M-tiling without bias."""
        npu_out, ref = compile_and_run(
            H=56, W=56, C=24, N=144, kH=1, kW=1, stride=1, relu=False)
        # Large spatial (3136 outputs x 144 channels) — wider tolerance for
        # statistical tail of FP16 accumulation across many output positions
        assert_close(npu_out, ref, "mtile_no_bias", atol=conv2d_atol(24, 1, 1) * 1.5)


# ===================================================================
# Phase 9: Depthwise 3x3 convolution (groups=C)
# ===================================================================

_DW_SHAPES = [
    pytest.param(14, 14, 192, 1, id="dw_C192_14x14"),
    pytest.param(14, 14, 384, 1, id="dw_C384_14x14"),
    pytest.param(14, 14, 576, 1, id="dw_C576_14x14"),
    pytest.param(7, 7, 960, 1, id="dw_C960_7x7"),
    pytest.param(14, 14, 384, 2, id="dw_C384_14x14_s2"),
]


@pytest.mark.hw
class TestConvMode0Depthwise:
    """Depthwise 3x3 convolution via native conv_mode=3.

    Mode 3 uses CNA im2col with weight_kernels=1 and group-of-32
    position-major weight format. Currently supports C >= 192 (large C).
    """

    @pytest.mark.parametrize("H,W,C,stride", _DW_SHAPES)
    def test_dw_bias_clip(self, H, W, C, stride):
        """DW conv + bias + Clip(0,6) across MobileNetV2 shapes."""
        npu_out, ref = compile_and_run(
            H=H, W=W, C=C, N=C, kH=3, kW=3, stride=stride,
            padding="same", relu=True, has_bias=True, groups=C)
        assert float(np.min(npu_out)) >= -0.01, "Clip: output has negative values"
        assert float(np.max(npu_out)) <= 6.1, "Clip: output exceeds 6.0"
        assert_close(npu_out, ref, f"dw_C{C}_{H}x{W}_s{stride}",
                      atol=conv2d_atol(C, 3, 3))

    def test_dw_C192_no_bias(self):
        """DW without bias: C=192, 14x14, stride=1, no activation."""
        npu_out, ref = compile_and_run(
            H=14, W=14, C=192, N=192, kH=3, kW=3, stride=1,
            padding="same", groups=192)
        assert_close(npu_out, ref, "dw_C192_no_bias", atol=conv2d_atol(192, 3, 3))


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

# MobileNetV2 projection pw1x1 shapes: (H, W, C, N, has_bias, relu)
_PROJECTION_SHAPES = [
    pytest.param(4, 4, 32, 16, False, False, id="proj_basic"),
    pytest.param(8, 8, 96, 24, False, False, id="proj_larger"),
    pytest.param(4, 4, 32, 16, True, False, id="proj_bias"),
    pytest.param(8, 8, 96, 24, True, True, id="proj_bias_clip6"),
    # original MobileNetV2 entries (all bias + clip6):
    pytest.param(56, 56, 96, 24, True, True, id="proj_56x56_C96_N24"),
    pytest.param(28, 28, 144, 24, True, True, id="proj_28x28_C144_N24"),
    pytest.param(28, 28, 192, 32, True, True, id="proj_28x28_C192_N32"),
    pytest.param(14, 14, 192, 32, True, True, id="proj_14x14_C192_N32"),
    pytest.param(14, 14, 384, 64, True, True, id="proj_14x14_C384_N64"),
    pytest.param(14, 14, 576, 96, True, True, id="proj_14x14_C576_N96"),
    pytest.param(7, 7, 576, 96, True, True, id="proj_7x7_C576_N96"),
    pytest.param(7, 7, 960, 160, True, True, id="proj_7x7_C960_N160"),
    pytest.param(7, 7, 960, 320, True, True, id="proj_7x7_C960_N320"),
]


@pytest.mark.hw
class TestProjectionPW1x1:
    """Projection pw1x1 layers (N < C) on NPU hardware.

    These layers use mode 0 (conv_mode=3 is not supported in FP16).
    Tests verify correct results for all MobileNetV2 projection shapes.
    """

    @pytest.mark.parametrize("H,W,C,N,has_bias,relu", _PROJECTION_SHAPES)
    def test_projection_shapes(self, H, W, C, N, has_bias, relu):
        """Projection pw1x1 across various shapes and pipeline variants."""
        npu_out, ref = compile_and_run(
            H=H, W=W, C=C, N=N, kH=1, kW=1, stride=1,
            relu=relu, has_bias=has_bias)
        assert_close(npu_out, ref, f"proj C={C}->N={N}",
                      atol=conv2d_atol(C, 1, 1))

    def test_conv_mode_selection(self):
        """Verify conv_mode: mode 0 is default (mode 3 auto-selection disabled).

        Mode 3 auto-selection is disabled until register generation is fully
        validated against the official trace. All ops default to mode 0.
        """
        # Both projection (N < C) and expansion (N >= C) should use mode 0
        for C, N in [(32, 16), (96, 24), (16, 96), (24, 144)]:
            graph = conv2d_graph(H=8, W=8, C=C, N=N, kH=1, kW=1, stride=1, bias=True)
            npu_graph = lower_graph(graph)
            for task in npu_graph.tasks:
                assert task.conv_mode == 0, (
                    f"C={C} N={N}: expected conv_mode=0 (default), got {task.conv_mode}")



# ===================================================================
# Phase 10: Conv Mode 3 (CHANNEL_EXT) for projection pw1x1
#
# Mode 3 uses a virtual 3×3 kernel over channel-extended spatial
# positions, with weight_kernels=1 (one output channel per kernel
# pass), FP32 DPU pipeline, and multiple hardware tasks per op.
# ===================================================================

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
        graph = conv2d_graph(H=4, W=4, C=32, N=16, kH=1, kW=1, stride=1, bias=True)
        npu_graph = lower_graph(graph)

        # Force mode 3 on all tasks
        for task in npu_graph.tasks:
            task.conv_mode = 3

        plan = build_plan(npu_graph)

        reg_map = _extract_regcmd_map(plan.tasks[0])

        # CNA_CONV_CON1 (0x100c): conv_mode should be 3
        assert (reg_map.get(0x100c, 0) & 0xF) == 3

        # DPU_FEATURE_MODE_CFG (0x400c): conv_mode should be 3 (bits[4:3])
        dpu_feat = reg_map.get(0x400c, 0)
        assert (dpu_feat >> 3) & 0x3 == 3, (
            f"DPU_FEATURE_MODE_CFG conv_mode: {(dpu_feat >> 3) & 0x3}, expected 3")

        # DPU_RDMA_LINE_STRIDE (0x5044): should be 0x17856 (mode 3)
        rdma_ls = reg_map.get(0x5044, 0)
        assert rdma_ls == 0x17856, (
            f"DPU_RDMA_LINE_STRIDE: {rdma_ls:#010x}, expected 0x17856")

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
        assert_close(npu_out, ref, "expansion_regression", atol=conv2d_atol(16, 1, 1))


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
