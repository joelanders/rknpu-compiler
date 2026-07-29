#!/usr/bin/env python3
"""Probe 2: Test LUT submit group behavior.

Tests how many submit groups the current architecture uses for LUT tasks
(sigmoid via DPU LUT upload + execute). Documents whether LUT tasks can
be chained with preceding/following tasks.

Approach:
  - Build: MatMul → Sigmoid(LUT upload + execute)
  - Count submit groups in CompiledModel
  - Verify correctness against CPU reference

Usage:
    python3 tests/hardware/test_lut_pc_chain.py
"""
import sys
import numpy as np
import pytest

from conftest import as_2d

from npu.ir.tensors import Tensor
from npu.ir.ops import MatmulOp, SigmoidOp
from npu.ir.graph import OpGraph
from npu.runtime.compiled import CompiledModel


MAX_ERR_TOL = 0.05  # Sigmoid precision in FP16


def _run_lut_submit_groups():
    """Run the MatMul → Sigmoid pattern and count submit groups.

    SigmoidOp handles 2D [M,N] inputs by treating as H=M, W=1, C=N.
    This generates: 1 matmul task + 1 LUT upload + 1 LUT execute = 3 HW tasks.
    """
    M, K, N = 64, 128, 64
    print(f"=== Probe 2: LUT Submit Group Test (M={M}, K={K}, N={N}) ===")

    # Build graph: sigmoid(input @ W)
    inp = Tensor(name="input", shape=(M, K), dtype="float16")
    w = Tensor(name="weight", shape=(K, N), dtype="float16")
    matmul_out = Tensor(name="matmul_out", shape=(M, N), dtype="float16")
    sig_out = Tensor(name="output", shape=(M, N), dtype="float16")

    graph = OpGraph()
    graph.add_tensor(inp)
    graph.add_tensor(w)
    graph.add_op(MatmulOp(name="fc", A=inp, B=w, C=matmul_out))
    graph.add_op(SigmoidOp(name="sigmoid", input=matmul_out, output=sig_out))
    graph.set_inputs(["input", "weight"])
    graph.set_outputs(["output"])

    # Test data
    np.random.seed(42)
    test_input = np.random.randn(M, K).astype(np.float16)
    test_weight = np.random.randn(K, N).astype(np.float16)

    # CPU reference
    mm = test_input.astype(np.float32) @ test_weight.astype(np.float32)
    expected = 1.0 / (1.0 + np.exp(-mm))

    # Compile
    print("  Compiling...")
    model = CompiledModel(graph, weights={"weight": test_weight}, trace=False)

    n_tasks = model._num_tasks
    n_groups = len(model._submit_groups)
    print(f"  {n_tasks} HW tasks, {n_groups} submit groups")
    for i, (gs, gc, gm) in enumerate(model._submit_groups):
        meta = model._plan.metadata.get(f'task_{gs}', {})
        name = meta.get('name', '') if isinstance(meta, dict) else str(meta)
        print(f"    Group {i}: start={gs}, count={gc}, core_mask=0x{gm:x} [{name}]")

    # Run inference
    print("  Running inference...")
    result = model(input=test_input)
    output = as_2d(result["output"], M, N)

    # Compare
    abs_err = np.abs(output - expected)
    max_err = abs_err.max()
    mean_err = abs_err.mean()

    print(f"  Max absolute error: {max_err:.6f}")
    print(f"  Mean absolute error: {mean_err:.6f}")

    model.close()

    correct = max_err < MAX_ERR_TOL

    print(f"\n  Results:")
    print(f"    HW tasks: {n_tasks} (expected: 3 = matmul + LUT upload + LUT execute)")
    print(f"    Submit groups: {n_groups}")
    print(f"    Correctness: {'PASS' if correct else 'FAIL'} (max_err={max_err:.6f})")

    # Analysis: with current architecture, expected groups = 3
    # (matmul group, LUT upload group, LUT execute group)
    # If we could chain LUT upload with matmul: 2 groups
    # If we could also chain LUT execute with following tasks: 1-2 groups
    if n_groups <= 2:
        print("    -> LUT tasks can be chained! Phase 5 optimization viable.")
    else:
        print(f"    -> LUT tasks need {n_groups - 1} separate groups (baseline)")
        print("    -> Phase 5: consider keeping current behavior")

    return max_err, n_tasks, n_groups


@pytest.mark.hw
def test_lut_pc_chain_sigmoid():
    """Sigmoid via DPU LUT (upload + execute) must match the CPU reference."""
    max_err, n_tasks, n_groups = _run_lut_submit_groups()
    assert n_tasks == 3, (
        f"expected 3 HW tasks (matmul + LUT upload + LUT execute), "
        f"got {n_tasks}")
    assert max_err < MAX_ERR_TOL, (
        f"Sigmoid-LUT max abs error {max_err:.6f} exceeds {MAX_ERR_TOL}")


if __name__ == "__main__":
    max_err, n_tasks, n_groups = _run_lut_submit_groups()
    ok = max_err < MAX_ERR_TOL

    print("\n" + "=" * 60)
    if ok:
        print(f"PROBE 2 PASSED: Sigmoid via LUT works, {n_groups} submit groups")
        if n_groups >= 3:
            print("  LUT tasks require separate submit groups (baseline behavior)")
            print("  Phase 5 will keep current submit group logic for LUT tasks")
    else:
        print("PROBE 2 FAILED: incorrect sigmoid output")
    sys.exit(0 if ok else 1)
