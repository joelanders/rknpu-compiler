#!/usr/bin/env python3
"""Test: Does INT8 matmul with output_fp16=True work on the NPU hardware?

The current code (ops.py line 155) assumes:
    "INT8 matmul output is always INT32 -- hardware does not support
     INT32->FP16 DPU conversion (causes NPU timeout)."

This test verifies that claim by running a tiny INT8 matmul with and without
the output_fp16 flag, comparing results.

Usage:
    timeout 15 python tests/hardware/test_int8_output_fp16.py
"""
import os
import sys
import time
import signal
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

import numpy as np

# ── Timeout guard ────────────────────────────────────────────────────────────
TIMEOUT_SEC = 10

def _alarm_handler(signum, frame):
    print(f"\n*** TIMEOUT after {TIMEOUT_SEC}s — NPU hung (confirms hardware limitation) ***")
    sys.exit(2)

signal.signal(signal.SIGALRM, _alarm_handler)

# ── Imports ──────────────────────────────────────────────────────────────────
from npu.ir.tensors import Tensor
from npu.ir.graph import OpGraph
from npu.ir.ops import MatmulOp
from npu.runtime.device import Device
from npu.runtime.compiled import CompiledModel
from npu.backend.abstract import AbstractMatmulTask


def build_int8_matmul_graph():
    """Build a tiny INT8 matmul graph: C(1,32) = A(1,64) @ B(64,32)."""
    t_a = Tensor('A', (1, 64), 'int8')
    t_b = Tensor('B', (64, 32), 'int8')
    # Output dtype in the IR doesn't matter much — it's the NPU layout that counts.
    # For INT8 matmul with output_fp16=False, the NPU writes INT32.
    # For INT8 matmul with output_fp16=True (if it works), the NPU writes FP16.
    t_c = Tensor('C', (1, 32), 'int32')
    g = OpGraph()
    g.add_tensor(t_a)
    g.add_tensor(t_b)
    g.add_op(MatmulOp(name='mm', A=t_a, B=t_b, C=t_c, precision='int8'))
    g.set_inputs(['A', 'B'])
    g.set_outputs(['C'])
    return g


def run_baseline():
    """Run INT8 matmul with output_fp16=False (the normal/safe path)."""
    print("=" * 60)
    print("TEST 1: INT8 matmul with output_fp16=False (baseline)")
    print("=" * 60)

    g = build_int8_matmul_graph()
    dev = Device()

    # Small deterministic weights
    w = np.ones((64, 32), dtype=np.int8) * 2

    cm = CompiledModel(g, weights={'B': w}, core_mask=0x1, device=dev,
                       precision='int8')

    # Inspect what output_fp16 was set to
    print(f"  _int8_matmul_inputs: {cm._int8_matmul_inputs}")
    print(f"  _gather_meta for C: {cm._gather_meta.get('C')}")

    a = np.ones((1, 64), dtype=np.int8) * 3

    t0 = time.time()
    signal.alarm(TIMEOUT_SEC)  # Start timeout
    result = cm(A=a)
    signal.alarm(0)  # Cancel timeout
    dt = (time.time() - t0) * 1000

    out = result['C']
    print(f"  Result shape: {out.shape}, dtype: {out.dtype}")
    print(f"  First 8 values: {out.flat[:8]}")
    print(f"  Expected: each element = 3 * 2 * 64 = {3 * 2 * 64}")
    print(f"  Time: {dt:.1f} ms")

    cm.close()
    dev.close()
    return out


def run_forced_fp16():
    """Run INT8 matmul with output_fp16=True (the experimental path)."""
    print()
    print("=" * 60)
    print("TEST 2: INT8 matmul with output_fp16=True (EXPERIMENTAL)")
    print("=" * 60)
    print("  If this hangs, it confirms the hardware limitation.")
    print()

    g = build_int8_matmul_graph()
    dev = Device()

    w = np.ones((64, 32), dtype=np.int8) * 2

    transform_log = []

    def force_fp16_output(task):
        """Transform callback: force output_fp16=True on INT8 matmul tasks."""
        if isinstance(task, AbstractMatmulTask) and task.precision == "int8":
            old_val = task.output_fp16
            task.output_fp16 = True
            # Re-run fix_tensor_sizes since it was called during lowering
            # with output_fp16=False, and now we changed it.
            task.fix_tensor_sizes()
            transform_log.append(f"  Forced {task.op_name}: output_fp16 {old_val} -> True")

    cm = CompiledModel(g, weights={'B': w}, core_mask=0x1, device=dev,
                       precision='int8', task_transform=force_fp16_output)

    for msg in transform_log:
        print(msg)

    print(f"  _int8_matmul_inputs: {cm._int8_matmul_inputs}")
    print(f"  _gather_meta for C: {cm._gather_meta.get('C')}")

    a = np.ones((1, 64), dtype=np.int8) * 3

    print(f"  Submitting to NPU ... (timeout in {TIMEOUT_SEC}s)")
    sys.stdout.flush()

    t0 = time.time()
    signal.alarm(TIMEOUT_SEC)  # Start timeout
    try:
        result = cm(A=a)
        signal.alarm(0)  # Cancel timeout
        dt = (time.time() - t0) * 1000

        out = result['C']
        print(f"  *** SUCCESS — output_fp16=True WORKS for INT8 matmul! ***")
        print(f"  Result shape: {out.shape}, dtype: {out.dtype}")
        print(f"  First 8 values: {out.flat[:8]}")
        print(f"  Expected: each element = {3 * 2 * 64} (as float16: {np.float16(3 * 2 * 64)})")
        print(f"  Time: {dt:.1f} ms")
        cm.close()
        dev.close()
        return out
    except Exception as e:
        signal.alarm(0)
        dt = (time.time() - t0) * 1000
        print(f"  *** FAILED with exception after {dt:.1f} ms ***")
        print(f"  Error: {type(e).__name__}: {e}")
        traceback.print_exc()
        try:
            cm.close()
        except Exception:
            pass
        try:
            dev.close()
        except Exception:
            pass
        return None


def run_sweep(M, K, N, a_val=3, w_val=2, label=""):
    """Run both baseline and fp16 for arbitrary dimensions, compare results."""
    expected = float(a_val * w_val * K)
    print(f"\n  [{label}] A({M},{K}) @ B({K},{N})  a_val={a_val} w_val={w_val}  expected={expected}")

    # Build graph
    t_a = Tensor('A', (M, K), 'int8')
    t_b = Tensor('B', (K, N), 'int8')
    t_c = Tensor('C', (M, N), 'int32')
    g1 = OpGraph()
    g1.add_tensor(t_a); g1.add_tensor(t_b)
    g1.add_op(MatmulOp(name='mm', A=t_a, B=t_b, C=t_c, precision='int8'))
    g1.set_inputs(['A', 'B']); g1.set_outputs(['C'])

    w = np.full((K, N), w_val, dtype=np.int8)
    a = np.full((M, K), a_val, dtype=np.int8)

    # Baseline
    dev1 = Device()
    cm1 = CompiledModel(g1, weights={'B': w}, core_mask=0x1, device=dev1, precision='int8')
    signal.alarm(TIMEOUT_SEC)
    r1 = cm1(A=a)
    signal.alarm(0)
    out1 = r1['C'].astype(np.float32)
    cm1.close(); dev1.close()

    # output_fp16=True
    t_a2 = Tensor('A', (M, K), 'int8')
    t_b2 = Tensor('B', (K, N), 'int8')
    t_c2 = Tensor('C', (M, N), 'int32')
    g2 = OpGraph()
    g2.add_tensor(t_a2); g2.add_tensor(t_b2)
    g2.add_op(MatmulOp(name='mm', A=t_a2, B=t_b2, C=t_c2, precision='int8'))
    g2.set_inputs(['A', 'B']); g2.set_outputs(['C'])

    def force_fp16(task):
        if isinstance(task, AbstractMatmulTask) and task.precision == "int8":
            task.output_fp16 = True
            task.fix_tensor_sizes()

    dev2 = Device()
    cm2 = CompiledModel(g2, weights={'B': w}, core_mask=0x1, device=dev2,
                        precision='int8', task_transform=force_fp16)
    signal.alarm(TIMEOUT_SEC)
    r2 = cm2(A=a)
    signal.alarm(0)
    out2 = r2['C'].astype(np.float32)
    cm2.close(); dev2.close()

    # Compare
    match = np.allclose(out1.flat[:8], out2.flat[:8], rtol=0.01)
    correct1 = np.allclose(out1.flat[:8], expected, rtol=0.01)
    correct2 = np.allclose(out2.flat[:8], expected, rtol=0.01)
    status = "PASS" if (match and correct2) else "MISMATCH"
    print(f"    Baseline:  {out1.flat[:4]}  correct={correct1}")
    print(f"    FP16 out:  {out2.flat[:4]}  correct={correct2}  match={match}  [{status}]")
    return status == "PASS"


def main():
    print("INT8 Matmul output_fp16 Hardware Test")
    print(f"Timeout: {TIMEOUT_SEC}s per test")
    print()

    # Test 1: Baseline (should always work)
    try:
        baseline = run_baseline()
    except Exception as e:
        print(f"  Baseline FAILED: {e}")
        traceback.print_exc()
        baseline = None

    # Test 2: Forced output_fp16=True
    try:
        experimental = run_forced_fp16()
    except Exception as e:
        print(f"  Experimental FAILED: {e}")
        traceback.print_exc()
        experimental = None

    # Summary
    print()
    print("=" * 60)
    print("SUMMARY (initial test)")
    print("=" * 60)
    if baseline is not None:
        print(f"  Baseline (output_fp16=False): PASS  values={baseline.flat[:4]}")
    else:
        print(f"  Baseline (output_fp16=False): FAIL")

    if experimental is not None:
        print(f"  Experimental (output_fp16=True): PASS  values={experimental.flat[:4]}")
        if baseline is not None:
            base_f32 = baseline.astype(np.float32).flat[:8]
            exp_f32 = experimental.astype(np.float32).flat[:8]
            print(f"  Baseline (as f32):     {base_f32}")
            print(f"  Experimental (as f32): {exp_f32}")
            if np.allclose(base_f32, exp_f32, rtol=0.01):
                print(f"  VALUES MATCH!")
            else:
                print(f"  VALUES DIFFER!")
    else:
        print(f"  Experimental (output_fp16=True): FAIL/TIMEOUT")
        print(f"  CONCLUSION: Hardware DOES NOT support INT32->FP16 DPU conversion")
        return

    # Extended sweep: various dimensions
    print()
    print("=" * 60)
    print("EXTENDED SWEEP: various M, K, N sizes")
    print("=" * 60)

    test_cases = [
        # (M, K, N, a_val, w_val, label)
        (1, 64, 32, 3, 2, "tiny"),
        (1, 128, 64, 1, 1, "K=128 N=64"),
        (4, 64, 32, 2, 3, "M=4"),
        (8, 128, 64, 1, 2, "M=8 K=128"),
        (1, 256, 128, 1, 1, "K=256 N=128"),
        (16, 64, 32, 1, 1, "M=16"),
        (1, 512, 256, 1, 1, "K=512 N=256"),
        (1, 1024, 512, 1, 1, "LLM-like: K=1024"),
        # Large values that could overflow FP16 (max ~65504)
        # INT8 range: -128..127, so max dot product = 127*127*K
        # For K=64: 127*127*64 = 1,032,256 -- overflows FP16 (max 65504)!
        # This is expected: DPU FP32->FP16 conversion saturates to inf.
        # Same would happen with any FP16 output that exceeds 65504.
        # NOT a hardware limitation -- just FP16 dynamic range.
        (1, 64, 32, 127, 127, "overflow: 127*127*64=1032256 > FP16 max"),
        # Value just under FP16 max: 4*4*64 = 1024 (safe)
        (1, 64, 32, 4, 4, "safe range: 4*4*64=1024"),
    ]

    results = []
    for M, K, N, a_val, w_val, label in test_cases:
        try:
            ok = run_sweep(M, K, N, a_val, w_val, label)
            results.append((label, ok))
        except Exception as e:
            print(f"    EXCEPTION: {e}")
            traceback.print_exc()
            results.append((label, False))

    print()
    print("=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    all_pass = True
    for label, ok in results:
        status = "PASS" if ok else "FAIL"
        if not ok:
            all_pass = False
        print(f"  {label}: {status}")

    # Separate "real" failures from expected FP16 overflow
    real_failures = [label for label, ok in results if not ok and "overflow" not in label]

    print()
    if not real_failures:
        print("  CONCLUSION: output_fp16=True WORKS for INT8 matmul on this hardware!")
        print("  The comment in ops.py line 153-154 is WRONG.")
        print("  We can enable output_fp16=True for INT8 to save memory and bandwidth.")
        overflow_fails = [label for label, ok in results if not ok and "overflow" in label]
        if overflow_fails:
            print(f"  (The overflow case is expected -- FP16 max is 65504, not a HW bug)")
    else:
        print("  CONCLUSION: output_fp16=True has real issues for some configurations.")
        for label in real_failures:
            print(f"    REAL FAILURE: {label}")

    print()


if __name__ == '__main__':
    main()
