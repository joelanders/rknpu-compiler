#!/usr/bin/env python3
"""Real hardware test: Simple matmul using rknpu-py.

This test:
1. Generates a simple matmul (M=1, K=128, N=256)
2. Executes on real RK3588 hardware via rknpu-py's matmul_f32
3. Compares output with numpy reference
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.expanduser('~/code/rknpu-py'))

from rknpu import Device
from rknpu.compute import matmul_f32, prepare_weights_fp16

def main():
    print("=" * 70)
    print("REAL HARDWARE TEST: Simple MatMul (1x128x256)")
    print("=" * 70)
    print()

    # Step 1: Create reference data
    print("Step 1: Create reference data (numpy)")
    M, K, N = 1, 128, 256

    np.random.seed(42)
    A_f32 = np.random.randn(M, K).astype(np.float32)
    W_f32 = np.random.randn(K, N).astype(np.float32)
    C_reference = A_f32 @ W_f32

    print(f"  Input A:  shape={A_f32.shape} range=[{A_f32.min():.3f}, {A_f32.max():.3f}]")
    print(f"  Weight W: shape={W_f32.shape} range=[{W_f32.min():.3f}, {W_f32.max():.3f}]")
    print(f"  Output C: shape={C_reference.shape} range=[{C_reference.min():.3f}, {C_reference.max():.3f}]")
    print()

    # Step 2: Open NPU device
    print("Step 2: Open NPU device")
    try:
        dev = Device()
        print(f"  ✓ Opened device (fd={dev.fd})")
        print()
    except Exception as e:
        print(f"  ✗ Failed to open device: {e}")
        return 1

    try:
        # Step 3: Prepare weights
        print("Step 3: Prepare weights")
        weight_buf = prepare_weights_fp16(dev, W_f32, K, N)
        print(f"  ✓ Prepared weight buffer")
        print(f"    dma_addr=0x{weight_buf.dma_addr:x} size={weight_buf.size}")
        print()

        # Step 4: Run matmul on NPU
        print("Step 4: Execute matmul on NPU")
        print(f"  Calling matmul_f32...")
        C_npu = matmul_f32(dev, A_f32, weight_buf, N, core_mask=0x1)
        print(f"  ✓ MatMul completed")
        print(f"    shape={C_npu.shape}")
        print(f"    range=[{C_npu.min():.3f}, {C_npu.max():.3f}]")
        print()

        # Step 5: Compare with reference
        print("Step 5: Compare with numpy reference")
        diff = np.abs(C_npu - C_reference)
        max_diff = diff.max()
        mean_diff = diff.mean()
        ref_max = np.abs(C_reference).max()
        rel_diff = max_diff / (ref_max + 1e-9)

        print(f"  Max absolute difference:  {max_diff:.6f}")
        print(f"  Mean absolute difference: {mean_diff:.6f}")
        print(f"  Relative difference:      {rel_diff:.6f}")
        print(f"  Reference max value:      {ref_max:.6f}")

        # Check if results match (FP16 has limited precision)
        # FP16 precision is about 3-4 decimal digits, so relative error < 1e-3 is good
        tolerance = 1e-3
        if rel_diff < tolerance:
            print(f"  ✓ RESULTS MATCH! (rel_diff < {tolerance})")
            print()
            print("=" * 70)
            print("SUCCESS: MatMul executed correctly on real RK3588 hardware!")
            print("=" * 70)
            ret = 0
        else:
            print(f"  ✗ RESULTS DIFFER! (rel_diff >= {tolerance})")
            print()
            print("=" * 70)
            print("FAILURE: Results don't match reference")
            print("=" * 70)
            ret = 1

        # Cleanup
        dev.free(weight_buf)

        return ret

    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1
    finally:
        dev.close()


if __name__ == "__main__":
    sys.exit(main())
