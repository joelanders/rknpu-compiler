#!/usr/bin/env python3
"""End-to-end hardware sweep tests for all NPU operations.

Every test compiles an operation, executes it on the real NPU, and validates
the output against a numpy reference.  Tests are auto-skipped when no NPU
hardware is detected (see conftest.py).

Usage:
    pytest tests/test_unified_sweep.py -v          # full sweep
    pytest tests/test_unified_sweep.py -k matmul   # matmul only
    pytest tests/test_unified_sweep.py -k ew        # elementwise only
"""

import os
import sys
import pytest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from npu.ir import Tensor, MatmulOp, ElementwiseOp, Conv2DOp, OpGraph, Precision
from npu.runtime import CompiledModel
from tests.conftest import (
    randn_fp16, assert_close, compile_and_execute, matmul_graph, mlp_graph,
    conv2d_graph, conv2d_ref,
)


# ---------------------------------------------------------------------------
# Graph builders (local — not shared)
# ---------------------------------------------------------------------------

def _ew_graph(H, C, op_type):
    g = OpGraph()
    A = Tensor(name="A", shape=(H, C), dtype="float16")
    B = Tensor(name="B", shape=(H, C), dtype="float16")
    Out = Tensor(name="C", shape=(H, C), dtype="float16")
    g.add_tensor(A); g.add_tensor(B); g.add_tensor(Out)
    g.add_op(ElementwiseOp(name="ew", op_type=op_type,
                            inputs=[A, B], output=Out))
    g.set_inputs(["A", "B"]); g.set_outputs(["C"])
    return g


# ===================================================================
# Matmul tests
# ===================================================================

# Core cross-product: M x K x N x relu
# 3 x 3 x 3 x 2 = 54 combinations
_MATMUL_CORE = [
    pytest.param(M, K, N, relu, id=f"M{M}_K{K}_N{N}_relu{int(relu)}")
    for M in [1, 4, 16]
    for K in [32, 64, 128]
    for N in [16, 32, 64]
    for relu in [False, True]
]

# M boundary sweep (pad_m logic: M>1 rounds up to x4)
_MATMUL_M_BOUNDARY = [
    pytest.param(M, 64, 32, False, id=f"Mbnd_M{M}")
    for M in [1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 32, 64]
]

# Large-K (CBUF pressure): each K occupies K_aligned/32 banks
_MATMUL_LARGE_K = [
    pytest.param(1, K, 16, False, id=f"largeK_K{K}")
    for K in [256, 512, 1024, 2048]
]

# Large-N sweep (still <=8192, single submit)
_MATMUL_LARGE_N = [
    pytest.param(1, 32, N, False, id=f"largeN_N{N}")
    for N in [128, 256, 512, 1024, 4096, 8192]
]

# N-tiling: N > 8192 requires multiple submissions
_MATMUL_NTILING = [
    pytest.param(1, 64, N, False, id=f"ntile_N{N}")
    for N in [8193, 16384]
]

# ReLU with larger shapes (complements the core cross-product)
_MATMUL_RELU_EXTRA = [
    pytest.param(M, K, N, True, id=f"relu_M{M}_K{K}_N{N}")
    for M, K, N in [(1, 256, 64), (8, 128, 128), (32, 64, 256)]
]


@pytest.mark.hw
class TestMatmul:
    """Matmul hardware sweep: compile, execute on NPU, validate vs numpy."""

    @pytest.mark.parametrize("M,K,N,relu", _MATMUL_CORE)
    def test_matmul(self, M, K, N, relu):
        seed = M + K + N
        A = randn_fp16((M, K), seed)
        B = randn_fp16((K, N), seed + 1)
        ref = (A @ B).astype(np.float32)
        if relu:
            ref = np.maximum(ref, 0)
        ok, out, err = compile_and_execute(matmul_graph(M, K, N, relu),
                                           {"A": A, "B": B})
        assert ok, err
        assert_close(out["C"], ref, f"M{M}_K{K}_N{N}_relu{int(relu)}")

    @pytest.mark.parametrize("M,K,N,relu", _MATMUL_M_BOUNDARY)
    def test_matmul_m_boundary(self, M, K, N, relu):
        A = randn_fp16((M, K), M)
        B = randn_fp16((K, N), M + 1)
        ref = (A @ B).astype(np.float32)
        ok, out, err = compile_and_execute(matmul_graph(M, K, N), {"A": A, "B": B})
        assert ok, err
        assert_close(out["C"], ref, f"Mbnd_M{M}")

    @pytest.mark.parametrize("M,K,N,relu", _MATMUL_LARGE_K)
    def test_matmul_large_k(self, M, K, N, relu):
        A = randn_fp16((M, K), K)
        B = randn_fp16((K, N), K + 1)
        ref = (A @ B).astype(np.float32)
        ok, out, err = compile_and_execute(matmul_graph(M, K, N), {"A": A, "B": B})
        assert ok, err
        assert_close(out["C"], ref, f"largeK_K{K}")

    @pytest.mark.parametrize("M,K,N,relu", _MATMUL_LARGE_N)
    def test_matmul_large_n(self, M, K, N, relu):
        A = randn_fp16((M, K), N)
        B = randn_fp16((K, N), N + 1)
        ref = (A @ B).astype(np.float32)
        ok, out, err = compile_and_execute(matmul_graph(M, K, N), {"A": A, "B": B})
        assert ok, err
        assert_close(out["C"], ref, f"largeN_N{N}")

    @pytest.mark.parametrize("M,K,N,relu", _MATMUL_NTILING)
    def test_matmul_ntiling(self, M, K, N, relu):
        A = randn_fp16((M, K), N)
        B = randn_fp16((K, N), N + 1)
        ref = (A @ B).astype(np.float32)
        ok, out, err = compile_and_execute(matmul_graph(M, K, N), {"A": A, "B": B})
        assert ok, err
        assert_close(out["C"], ref, f"ntile_N{N}")

    @pytest.mark.parametrize("M,K,N,relu", _MATMUL_RELU_EXTRA)
    def test_matmul_relu_large(self, M, K, N, relu):
        A = randn_fp16((M, K), M + K + N)
        B = randn_fp16((K, N), M + K + N + 1)
        ref = np.maximum((A @ B).astype(np.float32), 0)
        ok, out, err = compile_and_execute(matmul_graph(M, K, N, relu=True),
                                           {"A": A, "B": B})
        assert ok, err
        assert_close(out["C"], ref, f"relu_M{M}_K{K}_N{N}")


# ===================================================================
# Elementwise tests
# ===================================================================

# Core cross-product: H x C x op
_EW_CORE = [
    pytest.param(H, C, op, id=f"ew_{op}_H{H}_C{C}")
    for H in [8, 16, 32, 64]
    for C in [8, 32, 64, 128]
    for op in ["Add", "Mul"]
]

# H boundary sweep (alignment to 8)
_EW_H_BOUNDARY = [
    pytest.param(H, 64, "Add", id=f"ew_Hbnd_H{H}")
    for H in [9, 15, 17, 24, 33]
]

# C boundary sweep
_EW_C_BOUNDARY = [
    pytest.param(32, C, "Add", id=f"ew_Cbnd_C{C}")
    for C in [16, 256]
]


@pytest.mark.hw
class TestElementwise:
    """Elementwise hardware sweep: compile, execute on NPU, validate vs numpy."""

    @pytest.mark.parametrize("H,C,op_type", _EW_CORE)
    def test_elementwise(self, H, C, op_type):
        seed = H + C
        A = randn_fp16((H, C), seed)
        B = randn_fp16((H, C), seed + 1)
        if op_type == "Add":
            ref = (A.astype(np.float16) + B.astype(np.float16)).astype(np.float32)
        elif op_type == "Sub":
            ref = (A.astype(np.float16) - B.astype(np.float16)).astype(np.float32)
        else:
            ref = (A.astype(np.float16) * B.astype(np.float16)).astype(np.float32)
        ok, out, err = compile_and_execute(_ew_graph(H, C, op_type),
                                           {"A": A, "B": B})
        assert ok, err
        assert_close(out["C"], ref, f"ew_{op_type}_H{H}_C{C}")

    @pytest.mark.parametrize("H,C,op_type", _EW_H_BOUNDARY)
    def test_elementwise_h_boundary(self, H, C, op_type):
        A = randn_fp16((H, C), H)
        B = randn_fp16((H, C), H + 1)
        ref = (A.astype(np.float16) + B.astype(np.float16)).astype(np.float32)
        ok, out, err = compile_and_execute(_ew_graph(H, C, op_type),
                                           {"A": A, "B": B})
        assert ok, err
        assert_close(out["C"], ref, f"ew_Hbnd_H{H}")

    @pytest.mark.parametrize("H,C,op_type", _EW_C_BOUNDARY)
    def test_elementwise_c_boundary(self, H, C, op_type):
        A = randn_fp16((H, C), C)
        B = randn_fp16((H, C), C + 1)
        ref = (A.astype(np.float16) + B.astype(np.float16)).astype(np.float32)
        ok, out, err = compile_and_execute(_ew_graph(H, C, op_type),
                                           {"A": A, "B": B})
        assert ok, err
        assert_close(out["C"], ref, f"ew_Cbnd_C{C}")


# ===================================================================
# Combined / multi-op tests
# ===================================================================

@pytest.mark.hw
class TestCombined:
    """Multi-operation graphs on real hardware."""

    def test_mlp_2layer(self):
        """matmul+relu -> matmul"""
        M, K1, K2, N = 4, 64, 128, 32
        A  = randn_fp16((M, K1), 1)
        W1 = randn_fp16((K1, K2), 2)
        W2 = randn_fp16((K2, N), 3)

        hidden = np.maximum((A @ W1).astype(np.float32), 0)
        ref = (hidden @ W2).astype(np.float32)

        g = mlp_graph(M, K1, K2, N)

        ok, out, err = compile_and_execute(g, {"input": A, "W1": W1, "W2": W2})
        assert ok, err
        assert_close(out["output"], ref, "mlp_2layer")


# ===================================================================
# CompiledModel sweep (subset via persistent-buffer path)
# ===================================================================

# Representative matmul subset: 3 M values x 2 K x 2 N x relu toggle = 24 tests
_COMPILED_MATMUL = [
    pytest.param(M, K, N, relu, id=f"cm_M{M}_K{K}_N{N}_relu{int(relu)}")
    for M in [1, 4, 16]
    for K in [32, 128]
    for N in [16, 64]
    for relu in [False, True]
]


@pytest.mark.hw
class TestCompiledModel:
    """Run a representative sweep through CompiledModel instead of raw Executor."""

    @pytest.mark.parametrize("M,K,N,relu", _COMPILED_MATMUL)
    def test_matmul(self, M, K, N, relu):
        A = randn_fp16((M, K), M + K + N)
        B = randn_fp16((K, N), M + K + N + 1)
        ref = (A @ B).astype(np.float32)
        if relu:
            ref = np.maximum(ref, 0)

        graph = matmul_graph(M, K, N, relu)
        with CompiledModel(graph, weights={"B": B}) as model:
            out = model(A=A)
            assert_close(out["C"], ref, f"cm_M{M}_K{K}_N{N}_relu{int(relu)}")

    def test_mlp_2layer(self):
        """MLP via CompiledModel: matmul+relu -> matmul"""
        M, K1, K2, N = 4, 64, 128, 32
        A  = randn_fp16((M, K1), 1)
        W1 = randn_fp16((K1, K2), 2)
        W2 = randn_fp16((K2, N), 3)

        hidden = np.maximum((A @ W1).astype(np.float32), 0)
        ref = (hidden @ W2).astype(np.float32)

        g = mlp_graph(M, K1, K2, N)

        with CompiledModel(g, weights={"W1": W1, "W2": W2}) as model:
            out = model(input=A)
            assert_close(out["output"], ref, "cm_mlp_2layer")

    def test_repeated_inference(self):
        """Run same CompiledModel 5x with different inputs."""
        M, K, N = 4, 64, 32
        B = randn_fp16((K, N), 200)
        graph = matmul_graph(M, K, N)

        with CompiledModel(graph, weights={"B": B}) as model:
            for i in range(5):
                A = randn_fp16((M, K), 300 + i)
                ref = (A @ B).astype(np.float32)
                out = model(A=A)
                assert_close(out["C"], ref, f"cm_repeat_{i}")


# ===================================================================
# Conv2D tests
# ===================================================================

# Representative conv2d shapes for unified sweep
_CONV2D_CORE = [
    pytest.param(32, 32, 3, 16, 3, 3, 1, False, id="conv_3x3_s1_N16"),
    pytest.param(32, 32, 3, 32, 3, 3, 1, False, id="conv_3x3_s1_N32"),
    pytest.param(32, 32, 3, 16, 1, 1, 1, False, id="conv_1x1_s1_N16"),
    pytest.param(32, 32, 3, 16, 3, 3, 2, False, id="conv_3x3_s2_N16"),
    pytest.param(32, 32, 3, 16, 5, 5, 1, False, id="conv_5x5_s1_N16"),
    pytest.param(16, 16, 3, 16, 3, 3, 1, False, id="conv_3x3_s1_N16_16x16"),
    pytest.param(32, 32, 3, 16, 3, 3, 1, True, id="conv_3x3_s1_N16_relu"),
    # Phase 3G: additional realistic channel counts
    pytest.param(32, 32, 16, 16, 3, 3, 1, False, id="conv_3x3_C16_N16"),
    pytest.param(32, 32, 32, 16, 3, 3, 1, False, id="conv_3x3_C32_N16"),
    pytest.param(16, 16, 16, 32, 1, 1, 1, False, id="conv_1x1_C16_N32"),
]


@pytest.mark.hw
class TestConv2D:
    """Conv2D Mode 6 hardware sweep."""

    @pytest.mark.parametrize("H,W,C,N,kH,kW,stride,relu", _CONV2D_CORE)
    def test_conv2d(self, H, W, C, N, kH, kW, stride, relu):
        import math
        seed = H + W + C + N
        np.random.seed(seed)
        inp = (np.random.randn(H, W, C).astype(np.float32) * 0.5)
        weights = (np.random.randn(N, C, kH, kW).astype(np.float32) * 0.1)
        ref = conv2d_ref(inp, weights, H, W, C, N, kH, kW, stride, relu=relu)
        graph = conv2d_graph(H, W, C, N, kH, kW, stride, relu=relu, mode=6)
        ok, out, err = compile_and_execute(graph,
                                            {"input": inp, "weight": weights})
        assert ok, err
        npu_out = out["output"]
        assert npu_out is not None, "no output"
        diff = np.abs(npu_out - ref)
        max_diff = float(np.max(diff))
        atol = max(1.0, 0.4 * math.sqrt(C * kH * kW))
        assert max_diff < atol, (
            f"max_diff={max_diff:.4f} (atol={atol:.2f}), "
            f"ref=[{ref.min():.4f},{ref.max():.4f}], "
            f"out=[{npu_out.min():.4f},{npu_out.max():.4f}]"
        )


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
