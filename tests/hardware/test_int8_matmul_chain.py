#!/usr/bin/env python3
"""Test: INT8 matmul → EW Mul chained in a single NPU graph.

Proves that INT8 matmul with output_fp16=True can feed directly into
another NPU op (element-wise multiply) without any CPU round-trip.

This is the critical test for enabling fused INT8 graphs:
  INT8 matmul → FP16 intermediate → EW Mul (dequant scale) → FP16 output

Usage:
    timeout 30 python tests/hardware/test_int8_matmul_chain.py
"""
import os
import sys
import time
import signal

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import pytest

from npu.ir.tensors import Tensor
from npu.ir.graph import OpGraph
from npu.ir.ops import MatmulOp, ElementwiseOp
from npu.runtime.device import Device
from npu.runtime.compiled import CompiledModel

TIMEOUT_SEC = 15


def _alarm(signum, frame):
    print(f"\n*** TIMEOUT after {TIMEOUT_SEC}s — NPU hung ***")
    sys.exit(2)


signal.signal(signal.SIGALRM, _alarm)


def build_chain_graph(M, K, N):
    """Build: C_fp16 = (A_int8 @ B_int8) * scale_fp16

    All in one graph — matmul and EW mul are separate ops that the compiler
    chains via shared intermediate tensor in DMA memory.
    """
    # Inputs
    t_a = Tensor('A', (M, K), 'int8')       # activation (INT8)
    t_b = Tensor('B', (K, N), 'int8')       # weight (INT8)
    t_scale = Tensor('scale', (M, N), 'float16')  # dequant scale

    # Intermediate: matmul output (FP16 thanks to output_fp16=True)
    t_mm = Tensor('mm_out', (M, N), 'float16')

    # Final output
    t_out = Tensor('output', (M, N), 'float16')

    g = OpGraph()
    g.add_tensor(t_a)
    g.add_tensor(t_b)
    g.add_tensor(t_scale)
    g.add_tensor(t_mm)
    g.add_tensor(t_out)

    g.add_op(MatmulOp(name='int8_mm', A=t_a, B=t_b, C=t_mm, precision='int8'))
    g.add_op(ElementwiseOp(name='ew_mul', op_type='Mul',
                           inputs=[t_mm, t_scale], output=t_out))

    g.set_inputs(['A', 'B', 'scale'])
    g.set_outputs(['output'])
    return g


RTOL = 0.02

# (M, K, N, label)
CHAIN_CASES = [
    (1, 64, 32, "tiny"),
    (1, 128, 64, "K=128 N=64"),
    (4, 64, 32, "M=4 batch"),
    (1, 256, 128, "K=256 N=128"),
    (1, 512, 256, "medium"),
    (1, 1024, 512, "LLM-like"),
    (1, 2048, 512, "large: K=2048"),
]


def run_test(M, K, N, label=""):
    """Run INT8 matmul → EW Mul chain; return (out_f32, ref)."""
    print(f"\n  [{label}] A({M},{K}) @ B({K},{N}) * scale({M},{N})")

    # Small deterministic values (avoid FP16 overflow)
    a_val, w_val, s_val = 3, 2, 0.5
    expected = float(a_val * w_val * K) * s_val

    a = np.full((M, K), a_val, dtype=np.int8)
    w = np.full((K, N), w_val, dtype=np.int8)
    scale = np.full((M, N), s_val, dtype=np.float16)

    # CPU reference
    ref = (a.astype(np.float32) @ w.astype(np.float32)) * scale.astype(np.float32)

    # Build and compile chained graph
    g = build_chain_graph(M, K, N)
    dev = Device()
    cm = CompiledModel(g, weights={'B': w, 'scale': scale},
                       core_mask=0x1, device=dev, precision='int8')

    # Execute
    signal.alarm(TIMEOUT_SEC)
    t0 = time.time()
    result = cm(A=a)
    signal.alarm(0)
    dt = (time.time() - t0) * 1000

    out = result['output']
    out_f32 = out.astype(np.float32)

    # Check correctness
    ok = np.allclose(out_f32.flat[:8], ref.flat[:8], rtol=RTOL)
    status = "PASS" if ok else "FAIL"

    print(f"    NPU output[:4]: {out_f32.flat[:4]}")
    print(f"    CPU ref[:4]:    {ref.flat[:4]}")
    print(f"    Expected elem:  {expected}")
    print(f"    Time: {dt:.1f} ms  [{status}]")

    cm.close()
    dev.close()
    return out_f32, ref


def run_standalone_matmul(M, K, N, label="standalone"):
    """Standalone INT8 matmul (no chain) for comparison."""
    print(f"\n  [{label}] Standalone INT8 matmul A({M},{K}) @ B({K},{N})")

    a_val, w_val = 3, 2
    a = np.full((M, K), a_val, dtype=np.int8)
    w = np.full((K, N), w_val, dtype=np.int8)

    t_a = Tensor('A', (M, K), 'int8')
    t_b = Tensor('B', (K, N), 'int8')
    t_c = Tensor('C', (M, N), 'float16')
    g = OpGraph()
    g.add_tensor(t_a)
    g.add_tensor(t_b)
    g.add_tensor(t_c)
    g.add_op(MatmulOp(name='mm', A=t_a, B=t_b, C=t_c, precision='int8'))
    g.set_inputs(['A', 'B'])
    g.set_outputs(['C'])

    dev = Device()
    cm = CompiledModel(g, weights={'B': w}, core_mask=0x1, device=dev,
                       precision='int8')

    signal.alarm(TIMEOUT_SEC)
    t0 = time.time()
    result = cm(A=a)
    signal.alarm(0)
    dt = (time.time() - t0) * 1000

    out = result['C'].astype(np.float32)
    expected = float(a_val * w_val * K)
    ok = np.allclose(out.flat[:4], expected, rtol=RTOL)
    status = "PASS" if ok else "FAIL"

    print(f"    Output[:4]: {out.flat[:4]}  expected={expected}  [{status}]")
    print(f"    Time: {dt:.1f} ms")

    cm.close()
    dev.close()
    return out, expected


@pytest.mark.hw
def test_int8_standalone_matmul():
    """A standalone INT8 matmul with FP16 output must be numerically right."""
    out, expected = run_standalone_matmul(1, 64, 32)
    np.testing.assert_allclose(
        out.flat[:4], expected, rtol=RTOL,
        err_msg="standalone INT8 matmul output differs from reference")


@pytest.mark.hw
@pytest.mark.parametrize("M,K,N,label", CHAIN_CASES)
def test_int8_matmul_ew_chain(M, K, N, label):
    """INT8 matmul FP16 output must feed an EW Mul in the same graph."""
    out_f32, ref = run_test(M, K, N, label)
    np.testing.assert_allclose(
        out_f32.flat[:8], ref.flat[:8], rtol=RTOL,
        err_msg=f"INT8 matmul -> EW Mul chain ({label}) differs from reference")


def main():
    print("=" * 60)
    print("  INT8 Matmul → EW Mul Chained NPU Graph Test")
    print("=" * 60)
    print(f"  Timeout: {TIMEOUT_SEC}s per test")
    print()
    print("  This proves INT8 matmul FP16 output feeds directly into")
    print("  another NPU op in a single fused graph submission.")

    # Sanity: standalone INT8 matmul works
    print()
    print("-" * 60)
    print("  Sanity check: standalone INT8 matmul")
    print("-" * 60)
    _out0, _exp0 = run_standalone_matmul(1, 64, 32)
    ok0 = bool(np.allclose(_out0.flat[:4], _exp0, rtol=RTOL))

    # Chained tests
    print()
    print("-" * 60)
    print("  Chained: INT8 matmul → EW Mul (dequant scale)")
    print("-" * 60)

    results = []
    for M, K, N, label in CHAIN_CASES:
        try:
            out_f32, ref = run_test(M, K, N, label)
            ok = bool(np.allclose(out_f32.flat[:8], ref.flat[:8], rtol=RTOL))
            results.append((label, ok))
        except Exception as e:
            print(f"    EXCEPTION: {e}")
            import traceback
            traceback.print_exc()
            results.append((label, False))

    # Summary
    print()
    print("=" * 60)
    print("  RESULTS")
    print("=" * 60)
    print(f"  Standalone INT8 matmul: {'PASS' if ok0 else 'FAIL'}")
    for label, ok in results:
        print(f"  Chain [{label}]: {'PASS' if ok else 'FAIL'}")

    all_pass = ok0 and all(ok for _, ok in results)
    print()
    if all_pass:
        print("  ALL TESTS PASS — INT8 matmul → EW Mul chain works on NPU!")
        print("  INT8 matmul FP16 output can feed directly into other NPU ops.")
    else:
        failures = [l for l, ok in [(f"standalone", ok0)] + results if not ok]
        print(f"  FAILURES: {failures}")

    print()
    return 0 if all_pass else 1


if __name__ == '__main__':
    sys.exit(main())
