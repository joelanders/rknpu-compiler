#!/usr/bin/env python3
"""Test standalone NPU exp() LUT against numpy reference.

Validates that the DPU piecewise-linear exp() lookup (LUT upload + execute)
produces results matching np.exp() within FP16 tolerance, isolated from SDPA.

Tests:
  1. (1, 32)  — single row, small channel count
  2. (4, 64)  — multi-row
  3. (8, 128) — larger

Usage:
    python3 tests/hardware/test_exp_lut_npu.py
"""
import sys
import numpy as np
import pytest

from npu.ir.tensors import Tensor
from npu.ir.ops import SoftmaxOp
from npu.ir.graph import OpGraph
from npu.runtime.compiled import CompiledModel


MAX_ERR_TOL = 0.1
MEAN_ERR_TOL = 0.02

EXP_LUT_CASES = [
    (1, 32, "small"),
    (4, 64, "medium"),
    (8, 128, "larger"),
]


def _run_exp_lut_test(M, N, label=""):
    """Run NPU exp() LUT and compare against np.exp() reference."""
    print(f"\n=== Exp LUT Test: {label} (M={M}, N={N}) ===")

    inp = Tensor(name="input", shape=(M, N), dtype="float16")
    out = Tensor(name="output", shape=(M, N), dtype="float16")

    graph = OpGraph()
    graph.add_tensor(inp)
    graph.add_op(SoftmaxOp(name="exp_lut", input=inp, output=out))
    graph.set_inputs(["input"])
    graph.set_outputs(["output"])

    # Negative-only inputs: exp() LUT domain is [-8, 0] for SDPA use case
    # (scores - max_score are always <= 0)
    np.random.seed(42)
    test_input = -(np.random.rand(M, N) * 7.0).astype(np.float16)

    # Reference: np.exp in FP16
    expected = np.exp(test_input.astype(np.float32)).astype(np.float16)

    print("  Compiling...")
    model = CompiledModel(
        graph,
        weights={},
        config={'enable_softmax_hw': True},
        trace=True,
    )

    n_tasks = model._num_tasks
    print(f"  {n_tasks} HW tasks")

    print("  Running inference...")
    result = model(input=test_input)
    output = result["output"]

    model.close()

    # Compare (reshape output to match expected — runtime may add extra dim)
    out_f32 = output.reshape(M, N).astype(np.float32)
    exp_f32 = expected.astype(np.float32)
    abs_err = np.abs(out_f32 - exp_f32)
    max_err = abs_err.max()
    mean_err = abs_err.mean()

    print(f"  Max absolute error:  {max_err:.6f}")
    print(f"  Mean absolute error: {mean_err:.6f}")
    print(f"  Output range: [{output.min():.4f}, {output.max():.4f}]")
    print(f"  Expected range: [{expected.min():.4f}, {expected.max():.4f}]")

    ok = max_err < MAX_ERR_TOL and mean_err < MEAN_ERR_TOL
    print(f"  Result: {'PASS' if ok else 'FAIL'}")
    return max_err, mean_err


@pytest.mark.hw
@pytest.mark.parametrize("M,N,label", EXP_LUT_CASES)
def test_exp_lut_npu(M, N, label):
    """The DPU piecewise-linear exp() LUT must match np.exp()."""
    max_err, mean_err = _run_exp_lut_test(M, N, label=label)
    assert max_err < MAX_ERR_TOL, (
        f"exp LUT [{M},{N}] ({label}): max abs error {max_err:.6f} exceeds "
        f"{MAX_ERR_TOL}")
    assert mean_err < MEAN_ERR_TOL, (
        f"exp LUT [{M},{N}] ({label}): mean abs error {mean_err:.6f} exceeds "
        f"{MEAN_ERR_TOL}")


if __name__ == "__main__":
    results = []

    for M, N, label in EXP_LUT_CASES:
        max_err, mean_err = _run_exp_lut_test(M, N, label=label)
        results.append((label, max_err < MAX_ERR_TOL and mean_err < MEAN_ERR_TOL))

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    all_ok = True
    for label, ok in results:
        status = "PASS" if ok else "FAIL"
        print(f"  {status}: {label}")
        if not ok:
            all_ok = False

    if all_ok:
        print("\nALL TESTS PASSED: NPU exp() LUT works")
    else:
        print("\nSOME TESTS FAILED")
    sys.exit(0 if all_ok else 1)
