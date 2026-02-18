#!/usr/bin/env python3
"""Probe 3: Validate MatMul for ReduceMean.

Test that MatMul with N=16, constant weights = 1/K computes row means.
  - Create: A[64, 128], W[128, 16] with W[:,:]=1/128
  - Run MatMul on NPU
  - Verify all 16 output columns ≈ np.mean(A, axis=1)

This validates the ReduceMean-via-MatMul approach and FP16 precision.

Usage:
    python3 tests/hardware/test_matmul_reduce.py
"""
import os
import sys
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

from npu.ir.tensors import Tensor
from npu.ir.ops import MatmulOp
from npu.ir.graph import OpGraph
from npu.runtime.compiled import CompiledModel


def test_matmul_reduce(M=64, K=128, N=16):
    """Test MatMul-based ReduceMean."""
    print(f"=== Probe 3: MatMul ReduceMean (M={M}, K={K}, N={N}) ===")

    # Build graph: output = input @ W_mean
    inp = Tensor(name="input", shape=(M, K), dtype="float16")
    w_mean = Tensor(name="w_mean", shape=(K, N), dtype="float16")
    out = Tensor(name="output", shape=(M, N), dtype="float16")
    op = MatmulOp(name="reduce_mean", A=inp, B=w_mean, C=out)

    graph = OpGraph()
    graph.add_tensor(inp)
    graph.add_tensor(w_mean)
    graph.add_op(op)
    graph.set_inputs(["input", "w_mean"])
    graph.set_outputs(["output"])

    # W_mean: constant [K, 16] with all entries = 1/K
    w_data = np.full((K, N), 1.0 / K, dtype=np.float16)

    # Test input
    np.random.seed(42)
    test_input = np.random.randn(M, K).astype(np.float16)

    # Expected: each output column should be the row mean
    expected_mean = np.mean(test_input.astype(np.float32), axis=1)

    print(f"  W_mean: all entries = {1.0/K:.6f} (FP16: {np.float16(1.0/K):.6f})")
    print(f"  Input range: [{test_input.min():.3f}, {test_input.max():.3f}]")

    # Compile and run
    with CompiledModel(graph, weights={"w_mean": w_data}) as model:
        result = model(input=test_input)

    output = result["output"]
    print(f"  Output shape: {output.shape}")
    print(f"  Output dtype: {output.dtype}")

    # All 16 output columns should approximately equal the row mean.
    # Use mean across columns for best accuracy (averages out FP16 rounding).
    mean_col = output.mean(axis=1)

    # Check individual column variation
    col_spread = output.max(axis=1) - output.min(axis=1)
    print(f"  Column spread: max={col_spread.max():.6f}, mean={col_spread.mean():.6f}")

    # Compare against NumPy reference
    abs_err = np.abs(mean_col - expected_mean)
    max_err = abs_err.max()
    mean_err = abs_err.mean()

    # Relative error (avoid div by zero)
    rel_err = abs_err / (np.abs(expected_mean) + 1e-6)
    max_rel_err = rel_err.max()

    print(f"  Max absolute error: {max_err:.6f}")
    print(f"  Mean absolute error: {mean_err:.6f}")
    print(f"  Max relative error: {max_rel_err:.4%}")
    print(f"  Sample expected means: {expected_mean[:5]}")
    print(f"  Sample NPU means:     {mean_col[:5]}")

    # FP16 has ~0.1% relative precision for this operation
    if max_rel_err < 0.02:  # 2% tolerance for FP16 accumulation
        print("  PASS: MatMul ReduceMean works within FP16 tolerance")
        return True
    else:
        print(f"  FAIL: Relative error {max_rel_err:.4%} exceeds 2% tolerance")
        return False


def test_matmul_reduce_large(M=128, K=768):
    """Test at SmolVLM K dimension (K=768) with M that fits in CBUF.

    NOTE: M=1024 with K=768 triggers M-tiling which has a pre-existing
    output DMA offset bug. For LayerNorm, M-tiling support will be added
    separately. Here we validate the precision of the matmul reduction
    at K=768 scale without M-tiling.
    """
    print(f"\n=== Probe 3b: MatMul ReduceMean at K=768 scale (M={M}, K={K}) ===")
    return test_matmul_reduce(M=M, K=K, N=16)


if __name__ == "__main__":
    ok1 = test_matmul_reduce()
    ok2 = test_matmul_reduce_large()

    print("\n" + "=" * 60)
    if ok1 and ok2:
        print("ALL PROBES PASSED: MatMul ReduceMean is viable for LayerNorm")
    else:
        print("SOME PROBES FAILED — check FP16 precision")
    sys.exit(0 if (ok1 and ok2) else 1)
