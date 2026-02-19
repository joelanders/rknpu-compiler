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
import os
import sys
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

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


def test_layernorm(M, K, eps=1e-5, label=""):
    """Test NPU LayerNorm decomposition against CPU reference."""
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

    for i, (gs, gc) in enumerate(model._submit_groups):
        meta = model._plan.metadata.get(f'task_{gs}', {})
        name = meta.get('name', '') if isinstance(meta, dict) else str(meta)
        print(f"    Group {i}: start={gs}, count={gc} [{name}]")

    print("  Running inference...")
    result = model(input=test_input)
    output = result["output"]

    model.close()

    # Compare
    abs_err = np.abs(output.astype(np.float32) - expected)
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
    ok = max_err < 0.02 and mean_err < 0.005
    print(f"  Result: {'PASS' if ok else 'FAIL'}")

    return ok, n_tasks, n_groups


if __name__ == "__main__":
    results = []

    # Test 1: Small dims
    ok1, nt1, ng1 = test_layernorm(64, 128, label="Small")
    results.append(("Small [64,128]", ok1, nt1, ng1))

    # Test 2: SmolVLM hidden dim
    ok2, nt2, ng2 = test_layernorm(128, 768, label="Medium (SmolVLM)")
    results.append(("Medium [128,768]", ok2, nt2, ng2))

    # Test 3: Max M that fits in CBUF for K=768 (212 rows, no M-tiling)
    ok3, nt3, ng3 = test_layernorm(212, 768, label="Max CBUF (K=768)")
    results.append(("Max CBUF [212,768]", ok3, nt3, ng3))

    # Test 4: Large M with small K (no M-tiling needed)
    ok4, nt4, ng4 = test_layernorm(512, 128, label="Large M, small K")
    results.append(("Large [512,128]", ok4, nt4, ng4))

    # Test 5: M=1024 K=768 — requires M-tiling for K=768 matmuls
    ok5, nt5, ng5 = test_layernorm(1024, 768, label="M-tiled (SmolVLM full)")
    results.append(("M-tiled [1024,768]", ok5, nt5, ng5))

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
