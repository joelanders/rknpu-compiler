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

from npu.ir import Tensor, MatmulOp, ElementwiseOp, OpGraph, Precision
from npu.runtime import CompiledModel

# ---------------------------------------------------------------------------
# Tolerances
# ---------------------------------------------------------------------------
ATOL = 1e-2  # FP16 accumulation


def _randn_fp16(shape, seed):
    """Small-magnitude FP16-rounded random data (returns float32 array)."""
    rng = np.random.RandomState(seed)
    return (rng.randn(*shape).astype(np.float32) * 0.5).astype(np.float16).astype(np.float32)


def _assert_close(output, reference, label):
    """Assert output matches reference within ATOL."""
    assert output is not None, f"{label}: no output"
    if output.shape != reference.shape:
        assert output.shape[0] >= reference.shape[0]
        output = output[:reference.shape[0], :reference.shape[1]]
    diff = np.abs(output - reference)
    max_diff = float(np.max(diff))
    assert max_diff < ATOL, (
        f"{label}: max_diff={max_diff:.6f} (ATOL={ATOL}), "
        f"ref range=[{reference.min():.4f},{reference.max():.4f}], "
        f"out range=[{output.min():.4f},{output.max():.4f}]"
    )


# ---------------------------------------------------------------------------
# Graph builders
# ---------------------------------------------------------------------------

def _matmul_graph(M, K, N, relu=False):
    g = OpGraph()
    A = Tensor(name="A", shape=(M, K), dtype="float16")
    B = Tensor(name="B", shape=(K, N), dtype="float16")
    C = Tensor(name="C", shape=(M, N), dtype="float16")
    g.add_tensor(A); g.add_tensor(B); g.add_tensor(C)
    g.add_op(MatmulOp(name="matmul", A=A, B=B, C=C,
                       precision=Precision.FP16, relu=relu))
    g.set_inputs(["A", "B"]); g.set_outputs(["C"])
    return g


def _mlp_graph(M, K1, K2, N):
    """matmul+relu → matmul"""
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


# ===================================================================
# Tests
# ===================================================================

@pytest.mark.hw
class TestCompiledModelBasic:
    """Basic CompiledModel correctness tests."""

    def test_single_matmul(self):
        """Compile a single matmul, run once, verify."""
        M, K, N = 4, 64, 32
        A = _randn_fp16((M, K), 42)
        B = _randn_fp16((K, N), 43)
        ref = (A @ B).astype(np.float32)

        graph = _matmul_graph(M, K, N)
        with CompiledModel(graph, weights={"B": B}) as model:
            out = model(A=A)
            _assert_close(out["C"], ref, "single_matmul")

    def test_single_matmul_relu(self):
        """Compile a matmul with ReLU, run once, verify."""
        M, K, N = 4, 64, 32
        A = _randn_fp16((M, K), 44)
        B = _randn_fp16((K, N), 45)
        ref = np.maximum((A @ B).astype(np.float32), 0)

        graph = _matmul_graph(M, K, N, relu=True)
        with CompiledModel(graph, weights={"B": B}) as model:
            out = model(A=A)
            _assert_close(out["C"], ref, "single_matmul_relu")

    def test_matmul_m1(self):
        """M=1 edge case (no padding)."""
        M, K, N = 1, 32, 16
        A = _randn_fp16((M, K), 50)
        B = _randn_fp16((K, N), 51)
        ref = (A @ B).astype(np.float32)

        graph = _matmul_graph(M, K, N)
        with CompiledModel(graph, weights={"B": B}) as model:
            out = model(A=A)
            _assert_close(out["C"], ref, "matmul_m1")

    def test_mlp_2layer(self):
        """MLP: matmul+relu → matmul with pre-packed weights."""
        M, K1, K2, N = 4, 64, 128, 32
        A  = _randn_fp16((M, K1), 1)
        W1 = _randn_fp16((K1, K2), 2)
        W2 = _randn_fp16((K2, N), 3)

        hidden = np.maximum((A @ W1).astype(np.float32), 0)
        ref = (hidden @ W2).astype(np.float32)

        graph = _mlp_graph(M, K1, K2, N)
        with CompiledModel(graph, weights={"W1": W1, "W2": W2}) as model:
            out = model(input=A)
            _assert_close(out["output"], ref, "mlp_2layer")


@pytest.mark.hw
class TestCompiledModelReuse:
    """Test that repeated inference reuses buffers correctly."""

    def test_repeated_inference(self):
        """Run same model 10x with same inputs — all should match."""
        M, K, N = 4, 64, 32
        A = _randn_fp16((M, K), 100)
        B = _randn_fp16((K, N), 101)
        ref = (A @ B).astype(np.float32)

        graph = _matmul_graph(M, K, N)
        with CompiledModel(graph, weights={"B": B}) as model:
            for i in range(10):
                out = model(A=A)
                _assert_close(out["C"], ref, f"repeat_{i}")

    def test_different_activations(self):
        """Run with different inputs each time — verify each."""
        M, K, N = 4, 64, 32
        B = _randn_fp16((K, N), 200)

        graph = _matmul_graph(M, K, N)
        with CompiledModel(graph, weights={"B": B}) as model:
            for i in range(5):
                A = _randn_fp16((M, K), 300 + i)
                ref = (A @ B).astype(np.float32)
                out = model(A=A)
                _assert_close(out["C"], ref, f"diff_act_{i}")

    def test_mlp_different_inputs(self):
        """MLP with different inputs each time."""
        M, K1, K2, N = 4, 64, 128, 32
        W1 = _randn_fp16((K1, K2), 2)
        W2 = _randn_fp16((K2, N), 3)

        graph = _mlp_graph(M, K1, K2, N)
        with CompiledModel(graph, weights={"W1": W1, "W2": W2}) as model:
            for i in range(5):
                A = _randn_fp16((M, K1), 400 + i)
                hidden = np.maximum((A @ W1).astype(np.float32), 0)
                ref = (hidden @ W2).astype(np.float32)
                out = model(input=A)
                _assert_close(out["output"], ref, f"mlp_diff_{i}")


@pytest.mark.hw
class TestCompiledModelSizes:
    """Test various matrix sizes through CompiledModel."""

    @pytest.mark.parametrize("M,K,N", [
        (1, 32, 16), (1, 64, 32), (1, 128, 64),
        (4, 32, 16), (4, 64, 32), (4, 128, 64),
        (16, 32, 16), (16, 64, 32), (16, 128, 64),
    ], ids=lambda v: f"{v}" if isinstance(v, tuple) else str(v))
    def test_matmul_sizes(self, M, K, N):
        A = _randn_fp16((M, K), M + K + N)
        B = _randn_fp16((K, N), M + K + N + 1)
        ref = (A @ B).astype(np.float32)

        graph = _matmul_graph(M, K, N)
        with CompiledModel(graph, weights={"B": B}) as model:
            out = model(A=A)
            _assert_close(out["C"], ref, f"M{M}_K{K}_N{N}")


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
