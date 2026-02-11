#!/usr/bin/env python3
"""Conv2D Mode 6 tests through the compiler stack.

Tests start with exact RKNN trace dimensions and expand one axis at a time.
Mode 6 register formulas were decoded from 5 RKNN traces with C=3, H=W=32.
Hardcoded constants assume C_aligned=32 (i.e. C <= 32).

Usage:
    pytest tests/test_conv2d.py -v          # full sweep
    pytest tests/test_conv2d.py -k trace    # trace-matching dims only
"""

import os
import sys
import pytest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from npu.runtime import CompiledModel
from tests.conftest import conv2d_ref, conv2d_graph, conv2d_atol, compile_and_execute


# ---------------------------------------------------------------------------
# Helpers (local)
# ---------------------------------------------------------------------------

def _assert_conv2d(npu_out, ref, label, atol=0.5):
    """Assert conv2d output matches reference within atol."""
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


def compile_and_execute_conv2d(H, W, C, N, kH, kW, stride, relu=False, seed=42):
    """Compile conv2d graph, execute on NPU, compare against CPU reference."""
    np.random.seed(seed)
    inp = (np.random.randn(H, W, C).astype(np.float32) * 0.5)
    weights = (np.random.randn(N, C, kH, kW).astype(np.float32) * 0.1)

    ref = conv2d_ref(inp, weights, H, W, C, N, kH, kW, stride, relu=relu)
    graph = conv2d_graph(H, W, C, N, kH, kW, stride, relu=relu, mode=6)

    ok, out, err = compile_and_execute(graph,
                                        {"input": inp, "weight": weights})
    if not ok:
        return False, None, ref, err
    return True, out.get("output"), ref, None


# ===================================================================
# Conv2D Mode 6 tests — Executor path
# ===================================================================

# Exact trace dimensions: C=3, H=W=32, various kernel/stride/N
_TRACE_EXACT = [
    pytest.param(32, 32, 3, N, kH, kW, s, id=f"trace_k{kH}x{kW}_s{s}_N{N}")
    for kH, kW, s in [(1, 1, 1), (3, 3, 1), (5, 5, 1), (3, 3, 2)]
    for N in [16, 32]
]

# Vary N
_VARY_N = [
    pytest.param(32, 32, 3, N, 3, 3, 1, id=f"varyN_N{N}")
    for N in [1, 4, 8, 16, 32, 48]
]

# Vary spatial
# Note: Mode 6 register formulas were decoded from square H=W=32 traces.
# Non-square inputs (H != W) may not work correctly due to undecoded
# register fields in data_size0 / cbuf_con1.
_VARY_SPATIAL = []
for H, W in [(8, 8), (16, 16), (16, 8), (24, 24), (32, 32)]:
    p = pytest.param(H, W, 3, 16, 3, 3, 1, id=f"varySpatial_{H}x{W}")
    if H != W:
        p = pytest.param(H, W, 3, 16, 3, 3, 1, id=f"varySpatial_{H}x{W}",
                         marks=pytest.mark.xfail(reason="Non-square spatial dims not yet decoded"))
    _VARY_SPATIAL.append(p)

# Vary C (must stay <= 32)
_VARY_C = [
    pytest.param(32, 32, C, 16, 3, 3, 1, id=f"varyC_C{C}")
    for C in [1, 3, 8, 16, 32]
]

# Kernel x stride cross-product
_KERNEL_STRIDE = [
    pytest.param(32, 32, 3, 16, kH, kW, s, id=f"ks_k{kH}x{kW}_s{s}")
    for kH, kW in [(1, 1), (3, 3), (5, 5), (7, 7)]
    for s in [1, 2]
    if not (s > 1 and kH == 1)  # skip 1x1 stride 2
]


@pytest.mark.hw
class TestConv2DMode6:
    """Conv2D Mode 6 tests through the compiler stack."""

    @pytest.mark.parametrize("H,W,C,N,kH,kW,stride", _TRACE_EXACT)
    def test_trace_exact(self, H, W, C, N, kH, kW, stride):
        """Exact RKNN trace dims: C=3, H=W=32."""
        ok, out, ref, err = compile_and_execute_conv2d(H, W, C, N, kH, kW, stride)
        assert ok, err
        _assert_conv2d(out, ref, f"trace k{kH}x{kW} s{stride} N{N}",
                       atol=conv2d_atol(C, kH, kW))

    @pytest.mark.parametrize("H,W,C,N,kH,kW,stride", _VARY_N)
    def test_vary_N(self, H, W, C, N, kH, kW, stride):
        """Vary output channels."""
        ok, out, ref, err = compile_and_execute_conv2d(H, W, C, N, kH, kW, stride)
        assert ok, err
        _assert_conv2d(out, ref, f"varyN N={N}",
                       atol=conv2d_atol(C, kH, kW))

    @pytest.mark.parametrize("H,W,C,N,kH,kW,stride", _VARY_SPATIAL)
    def test_vary_spatial(self, H, W, C, N, kH, kW, stride):
        """Vary H, W with trace C and kernel."""
        ok, out, ref, err = compile_and_execute_conv2d(H, W, C, N, kH, kW, stride)
        assert ok, err
        _assert_conv2d(out, ref, f"varySpatial {H}x{W}",
                       atol=conv2d_atol(C, kH, kW))

    @pytest.mark.parametrize("H,W,C,N,kH,kW,stride", _VARY_C)
    def test_vary_C(self, H, W, C, N, kH, kW, stride):
        """Vary C (must stay <= 32)."""
        ok, out, ref, err = compile_and_execute_conv2d(H, W, C, N, kH, kW, stride)
        assert ok, err
        _assert_conv2d(out, ref, f"varyC C={C}",
                       atol=conv2d_atol(C, kH, kW))

    @pytest.mark.parametrize("H,W,C,N,kH,kW,stride", _KERNEL_STRIDE)
    def test_kernel_stride_cross(self, H, W, C, N, kH, kW, stride):
        """Kernel x stride cross-product."""
        ok, out, ref, err = compile_and_execute_conv2d(H, W, C, N, kH, kW, stride)
        assert ok, err
        _assert_conv2d(out, ref, f"ks k{kH}x{kW} s{stride}",
                       atol=conv2d_atol(C, kH, kW))


# ===================================================================
# Conv2D Mode 6 tests — CompiledModel path
# ===================================================================

_COMPILED_CONV2D = [
    pytest.param(32, 32, 3, 16, 3, 3, 1, False, id="cm_3x3_s1_N16"),
    pytest.param(32, 32, 3, 32, 3, 3, 1, False, id="cm_3x3_s1_N32"),
    pytest.param(32, 32, 3, 16, 1, 1, 1, False, id="cm_1x1_s1_N16"),
    pytest.param(32, 32, 3, 16, 3, 3, 2, False, id="cm_3x3_s2_N16"),
    pytest.param(32, 32, 3, 16, 3, 3, 1, True, id="cm_3x3_s1_N16_relu"),
]


@pytest.mark.hw
class TestConv2DCompiledModel:
    """Conv2D Mode 6 via CompiledModel."""

    @pytest.mark.parametrize("H,W,C,N,kH,kW,stride,relu", _COMPILED_CONV2D)
    def test_conv2d(self, H, W, C, N, kH, kW, stride, relu):
        np.random.seed(42)
        inp = (np.random.randn(H, W, C).astype(np.float32) * 0.5)
        weights = (np.random.randn(N, C, kH, kW).astype(np.float32) * 0.1)
        ref = conv2d_ref(inp, weights, H, W, C, N, kH, kW, stride, relu=relu)

        graph = conv2d_graph(H, W, C, N, kH, kW, stride, relu=relu, mode=6)
        with CompiledModel(graph, weights={"weight": weights}) as model:
            out = model(input=inp)
            _assert_conv2d(out["output"], ref, f"cm k{kH}x{kW} s{stride} N{N}",
                           atol=conv2d_atol(C, kH, kW))


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
