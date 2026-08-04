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

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from tests.conftest import conv2d_atol, assert_close, compile_and_run


# ===================================================================
# Conv2D Mode 6 tests — Executor path
# ===================================================================

# Mode 6 shape lists, concatenated into _MODE6_SHAPES below.

# Exact trace dimensions: C=3, H=W=32, various kernel/stride/N
_MODE6_SHAPES = [
    pytest.param(32, 32, 3, N, kH, kW, s, id=f"trace_k{kH}x{kW}_s{s}_N{N}")
    for kH, kW, s in [(1, 1, 1), (3, 3, 1), (5, 5, 1), (3, 3, 2)]
    for N in [16, 32]
] + [
    # Vary N
    pytest.param(32, 32, 3, N, 3, 3, 1, id=f"varyN_N{N}")
    for N in [1, 4, 8, 16, 32, 48]
] + [
    # Vary spatial (non-square xfail: register formulas decoded from square traces)
    pytest.param(H, W, 3, 16, 3, 3, 1, id=f"varySpatial_{H}x{W}",
                 **({} if H == W else
                    {"marks": pytest.mark.xfail(reason="Non-square spatial dims not yet decoded")}))
    for H, W in [(8, 8), (16, 16), (16, 8), (24, 24), (32, 32)]
] + [
    # Vary C (must stay <= 32)
    pytest.param(32, 32, C, 16, 3, 3, 1, id=f"varyC_C{C}")
    for C in [1, 3, 8, 16, 32]
] + [
    # Kernel x stride cross-product
    pytest.param(32, 32, 3, 16, kH, kW, s, id=f"ks_k{kH}x{kW}_s{s}")
    for kH, kW in [(1, 1), (3, 3), (5, 5), (7, 7)]
    for s in [1, 2]
    if not (s > 1 and kH == 1)  # skip 1x1 stride 2
]


@pytest.mark.hw
@pytest.mark.xfail(
    strict=True,
    reason="mode 6 (the direct-conv layout RKNN uses) has never produced "
           "correct output, here or in rknpu-py. Mode 0 handles every shape, "
           "and Conv2DOp and the ONNX importer default to it.")
class TestConv2DMode6:
    """Conv2D Mode 6 tests through the compiler stack (known broken)."""

    @pytest.mark.parametrize("H,W,C,N,kH,kW,stride", _MODE6_SHAPES)
    def test_mode6(self, H, W, C, N, kH, kW, stride):
        npu_out, ref = compile_and_run(H, W, C, N, kH, kW, stride, mode=6)
        assert_close(npu_out, ref,
                     f"mode6 {H}x{W} C{C} N{N} k{kH}x{kW} s{stride}",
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
    """Conv2D (mode 0) via CompiledModel."""

    @pytest.mark.parametrize("H,W,C,N,kH,kW,stride,relu", _COMPILED_CONV2D)
    def test_conv2d(self, H, W, C, N, kH, kW, stride, relu):
        npu_out, ref = compile_and_run(H, W, C, N, kH, kW, stride, relu=relu, mode=0)
        assert_close(npu_out, ref, f"cm k{kH}x{kW} s{stride} N{N}",
                     atol=conv2d_atol(C, kH, kW))


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
