#!/usr/bin/env python3
"""Test NPU LayerNorm decomposition.

Validates that the 9-task NPU LayerNorm decomposition produces results
matching the CPU reference (numpy LayerNorm) within FP16 tolerance.

Tests:
  1. Small: [64, 128] — fits in CBUF, no M-tiling
  2. Medium: [128, 768] — SmolVLM hidden dimension
  3. Probe: inspect task count, submit groups, segmented execution

Usage:
    python3 tests/hardware/test_layernorm_npu.py
"""
import sys
import numpy as np
import pytest

from conftest import as_2d

from npu.ir.tensors import Tensor
from npu.ir.ops import LayerNormOp
from npu.ir.graph import OpGraph
from npu.runtime.compiled import CompiledModel


def cpu_layernorm(x, weight, bias, eps=1e-5):
    """Reference LayerNorm in float32."""
    x32 = x.astype(np.float32)
    w32 = weight.astype(np.float32)
    b32 = bias.astype(np.float32)
    mean = x32.mean(axis=-1, keepdims=True)
    var = ((x32 - mean) ** 2).mean(axis=-1, keepdims=True)
    normed = (x32 - mean) / np.sqrt(var + eps)
    return (normed * w32 + b32).astype(np.float32)


MAX_ERR_TOL = 0.02
MEAN_ERR_TOL = 0.005

LAYERNORM_CASES = [
    (64, 128, "Small"),
    (128, 768, "Medium (SmolVLM)"),
    (212, 768, "Max CBUF (K=768)"),
    (512, 128, "Large M, small K"),
    (1024, 768, "M-tiled (SmolVLM full)"),
]


def _run_layernorm(M, K, eps=1e-5, label=""):
    """Run NPU LayerNorm against the CPU reference.

    Returns (max_err, mean_err, n_tasks, n_groups).
    """
    print(f"\n=== LayerNorm NPU Test: {label} (M={M}, K={K}) ===")

    # Build graph
    inp = Tensor(name="input", shape=(M, K), dtype="float16")
    weight_t = Tensor(name="ln_weight", shape=(K,), dtype="float16")
    bias_t = Tensor(name="ln_bias", shape=(K,), dtype="float16")
    out = Tensor(name="output", shape=(M, K), dtype="float16")

    graph = OpGraph()
    graph.add_tensor(inp)
    graph.add_tensor(weight_t)
    graph.add_tensor(bias_t)
    graph.add_op(LayerNormOp(
        name="ln",
        input=inp,
        output=out,
        normalized_shape=(K,),
        weight=weight_t,
        bias=bias_t,
        eps=eps,
    ))
    graph.set_inputs(["input", "ln_weight", "ln_bias"])
    graph.set_outputs(["output"])

    # Test data
    np.random.seed(42)
    test_input = np.random.randn(M, K).astype(np.float16)
    test_weight = np.random.randn(K).astype(np.float16) * 0.1 + 1.0  # ~N(1, 0.1)
    test_bias = np.random.randn(K).astype(np.float16) * 0.01  # ~N(0, 0.01)

    # CPU reference
    expected = cpu_layernorm(test_input, test_weight, test_bias, eps)

    # Compile and run
    print("  Compiling...")
    model = CompiledModel(
        graph,
        weights={"ln_weight": test_weight, "ln_bias": test_bias},
        trace=True,
    )

    n_tasks = model._num_tasks
    n_groups = len(model._submit_groups)
    has_cpu = model._has_cpu_tasks
    n_segments = len(model._exec_segments) if has_cpu else 0

    print(f"  {n_tasks} HW tasks, {n_groups} submit groups, "
          f"{'segmented' if has_cpu else 'fast'} path "
          f"({n_segments} segments)")

    for i, (gs, gc, gm) in enumerate(model._submit_groups):
        meta = model._plan.metadata.get(f'task_{gs}', {})
        name = meta.get('name', '') if isinstance(meta, dict) else str(meta)
        print(f"    Group {i}: start={gs}, count={gc}, core_mask=0x{gm:x} [{name}]")

    print("  Running inference...")
    result = model(input=test_input)
    output = as_2d(result["output"], M, K)

    model.close()

    # Compare
    abs_err = np.abs(output - expected)
    max_err = abs_err.max()
    mean_err = abs_err.mean()

    # Relative error
    ref_abs = np.abs(expected) + 1e-6
    rel_err = (abs_err / ref_abs)
    max_rel = rel_err.max()
    mean_rel = rel_err.mean()

    print(f"  Max absolute error:  {max_err:.6f}")
    print(f"  Mean absolute error: {mean_err:.6f}")
    print(f"  Max relative error:  {max_rel:.4%}")
    print(f"  Mean relative error: {mean_rel:.4%}")
    print(f"  Output range: [{output.min():.4f}, {output.max():.4f}]")
    print(f"  Expected range: [{expected.min():.4f}, {expected.max():.4f}]")

    # Tolerance: FP16 LayerNorm with multiple intermediate steps.
    # Use absolute error as primary metric — relative error inflates
    # at near-zero values which are common in normalized outputs.
    ok = max_err < MAX_ERR_TOL and mean_err < MEAN_ERR_TOL
    print(f"  Result: {'PASS' if ok else 'FAIL'}")

    return max_err, mean_err, n_tasks, n_groups


@pytest.mark.hw
@pytest.mark.parametrize("M,K,label", LAYERNORM_CASES)
def test_layernorm_npu(M, K, label):
    """The 9-task NPU LayerNorm decomposition must match the CPU reference."""
    max_err, mean_err, _, _ = _run_layernorm(M, K, label=label)
    assert max_err < MAX_ERR_TOL, (
        f"LayerNorm [{M},{K}] ({label}): max abs error {max_err:.6f} exceeds "
        f"{MAX_ERR_TOL}")
    assert mean_err < MEAN_ERR_TOL, (
        f"LayerNorm [{M},{K}] ({label}): mean abs error {mean_err:.6f} "
        f"exceeds {MEAN_ERR_TOL}")


if __name__ == "__main__":
    results = []
    for M, K, label in LAYERNORM_CASES:
        max_err, mean_err, nt, ng = _run_layernorm(M, K, label=label)
        ok = max_err < MAX_ERR_TOL and mean_err < MEAN_ERR_TOL
        results.append((f"{label} [{M},{K}]", ok, nt, ng))

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    all_ok = True
    for label, ok, nt, ng in results:
        status = "PASS" if ok else "FAIL"
        print(f"  {status}: {label} — {nt} HW tasks, {ng} submit groups")
        if not ok:
            all_ok = False

    if all_ok:
        print("\nALL TESTS PASSED: NPU LayerNorm decomposition works")
    else:
        print("\nSOME TESTS FAILED")
    sys.exit(0 if all_ok else 1)
