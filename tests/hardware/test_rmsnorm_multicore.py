#!/usr/bin/env python3
"""Test RMSNorm works with core_mask=0x7 after the auto-fallback fix."""
import sys
import numpy as np

from conftest import cpu_rmsnorm

from npu.ir.tensors import Tensor
from npu.ir.ops import RMSNormOp
from npu.ir.graph import OpGraph
from npu.runtime.compiled import CompiledModel


def test_rmsnorm(M, K, core_mask, label=""):
    print(f"\n=== RMSNorm (M={M}, K={K}) core_mask=0x{core_mask:x} {label} ===")

    inp = Tensor(name="input", shape=(M, K), dtype="float16")
    weight_t = Tensor(name="rms_weight", shape=(K,), dtype="float16")
    out = Tensor(name="output", shape=(M, K), dtype="float16")

    graph = OpGraph()
    graph.add_tensor(inp)
    graph.add_tensor(weight_t)
    graph.add_op(RMSNormOp(name="rms", input=inp, weight=weight_t, output=out))
    graph.set_inputs(["input", "rms_weight"])
    graph.set_outputs(["output"])

    np.random.seed(42)
    test_input = np.random.randn(M, K).astype(np.float16)
    test_weight = np.random.randn(K).astype(np.float16) * 0.1 + 1.0
    expected = cpu_rmsnorm(test_input, test_weight)

    model = CompiledModel(graph, weights={"rms_weight": test_weight},
                          core_mask=core_mask)
    print(f"  submit_core_mask=0x{model._submit_core_mask:x} "
          f"(auto-fallback: {'yes' if model._submit_core_mask != core_mask else 'no'})")
    result = model(input=test_input)
    output = result["output"]
    model.close()

    abs_err = np.abs(output.astype(np.float32) - expected)
    nonzero = np.count_nonzero(output)
    print(f"  Nonzero: {nonzero}/{output.size}")
    print(f"  Output range: [{output.min():.4f}, {output.max():.4f}]")
    print(f"  Max error: {abs_err.max():.6f}, Mean error: {abs_err.mean():.6f}")

    ok = abs_err.max() < 0.02 and abs_err.mean() < 0.005
    print(f"  Result: {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    results = []
    results.append(("0x1 single core", test_rmsnorm(1, 2048, 0x1, "single core")))
    results.append(("0x7 all cores (auto-fallback)", test_rmsnorm(1, 2048, 0x7, "all cores")))
    results.append(("0x3 dual core (auto-fallback)", test_rmsnorm(1, 2048, 0x3, "dual core")))

    print("\n" + "=" * 50)
    for label, ok in results:
        print(f"  {label}: {'PASS' if ok else 'FAIL'}")

    sys.exit(0 if all(ok for _, ok in results) else 1)
