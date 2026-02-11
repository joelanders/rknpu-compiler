#!/usr/bin/env python3
"""Tests for CompiledModel — persistent buffers + single DMA allocation.

Covers:
  1. Single matmul — compile, run, verify
  2. MLP 2-layer — compile with weights, run, verify
  3. Repeated inference — run same model 10x, verify all correct
  4. Different activations — run with different inputs, verify each
"""

import os
import sys
import pytest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from npu.runtime import CompiledModel
from tests.conftest import randn_fp16, assert_close, matmul_graph, mlp_graph


# ===================================================================
# Tests
# ===================================================================

_CM_BASIC = [
    pytest.param(4, 64, 32, False, id="cm_basic"),
    pytest.param(4, 64, 32, True, id="cm_relu"),
    pytest.param(1, 32, 16, False, id="cm_m1"),
]


@pytest.mark.hw
class TestCompiledModelBasic:
    """Basic CompiledModel correctness tests."""

    @pytest.mark.parametrize("M,K,N,relu", _CM_BASIC)
    def test_matmul_basic(self, M, K, N, relu):
        """Compile a matmul (with/without ReLU), run once, verify."""
        A = randn_fp16((M, K), M + K + N)
        B = randn_fp16((K, N), M + K + N + 1)
        ref = (A @ B).astype(np.float32)
        if relu:
            ref = np.maximum(ref, 0)

        graph = matmul_graph(M, K, N, relu=relu)
        with CompiledModel(graph, weights={"B": B}) as model:
            out = model(A=A)
            assert_close(out["C"], ref, f"cm_M{M}_K{K}_N{N}_relu{int(relu)}")

    def test_mlp_2layer(self):
        """MLP: matmul+relu -> matmul with pre-packed weights."""
        M, K1, K2, N = 4, 64, 128, 32
        A  = randn_fp16((M, K1), 1)
        W1 = randn_fp16((K1, K2), 2)
        W2 = randn_fp16((K2, N), 3)

        hidden = np.maximum((A @ W1).astype(np.float32), 0)
        ref = (hidden @ W2).astype(np.float32)

        graph = mlp_graph(M, K1, K2, N)
        with CompiledModel(graph, weights={"W1": W1, "W2": W2}) as model:
            out = model(input=A)
            assert_close(out["output"], ref, "mlp_2layer")


@pytest.mark.hw
class TestCompiledModelReuse:
    """Test that repeated inference reuses buffers correctly."""

    def test_repeated_inference(self):
        """Run same model 10x with same inputs — all should match."""
        M, K, N = 4, 64, 32
        A = randn_fp16((M, K), 100)
        B = randn_fp16((K, N), 101)
        ref = (A @ B).astype(np.float32)

        graph = matmul_graph(M, K, N)
        with CompiledModel(graph, weights={"B": B}) as model:
            for i in range(10):
                out = model(A=A)
                assert_close(out["C"], ref, f"repeat_{i}")

    def test_different_activations(self):
        """Run with different inputs each time — verify each."""
        M, K, N = 4, 64, 32
        B = randn_fp16((K, N), 200)

        graph = matmul_graph(M, K, N)
        with CompiledModel(graph, weights={"B": B}) as model:
            for i in range(5):
                A = randn_fp16((M, K), 300 + i)
                ref = (A @ B).astype(np.float32)
                out = model(A=A)
                assert_close(out["C"], ref, f"diff_act_{i}")

    def test_mlp_different_inputs(self):
        """MLP with different inputs each time."""
        M, K1, K2, N = 4, 64, 128, 32
        W1 = randn_fp16((K1, K2), 2)
        W2 = randn_fp16((K2, N), 3)

        graph = mlp_graph(M, K1, K2, N)
        with CompiledModel(graph, weights={"W1": W1, "W2": W2}) as model:
            for i in range(5):
                A = randn_fp16((M, K1), 400 + i)
                hidden = np.maximum((A @ W1).astype(np.float32), 0)
                ref = (hidden @ W2).astype(np.float32)
                out = model(input=A)
                assert_close(out["output"], ref, f"mlp_diff_{i}")


@pytest.mark.hw
class TestCompiledModelSizes:
    """Test various matrix sizes through CompiledModel."""

    @pytest.mark.parametrize("M,K,N", [
        (1, 32, 16), (1, 64, 32), (1, 128, 64),
        (4, 32, 16), (4, 64, 32), (4, 128, 64),
        (16, 32, 16), (16, 64, 32), (16, 128, 64),
    ], ids=lambda v: f"{v}" if isinstance(v, tuple) else str(v))
    def test_matmul_sizes(self, M, K, N):
        A = randn_fp16((M, K), M + K + N)
        B = randn_fp16((K, N), M + K + N + 1)
        ref = (A @ B).astype(np.float32)

        graph = matmul_graph(M, K, N)
        with CompiledModel(graph, weights={"B": B}) as model:
            out = model(A=A)
            assert_close(out["C"], ref, f"M{M}_K{K}_N{N}")


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
