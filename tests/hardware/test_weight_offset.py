#!/usr/bin/env python3
"""Create minimal test case to understand N-tiling weight offset."""

import numpy as np

def weight_index_fp16(C, k, c):
    """Return flat element index for kernel *k*, channel *c* in FP16 weight layout.

    Tiles of 16 kernels x 32 channels.  *k* and *c* are 1-based.
    *C* is the total (aligned) channel count.
    """
    kpg = (k - 1) // 16
    cpg = (c - 1) // 32
    base = (cpg * 32) * 16 + kpg * 16 * C
    return base + (c - 1) % 32 + ((k - 1) % 16) * 32


def test_weight_index_calculation():
    """Test weight_index calculation for different scenarios."""

    print("=== Weight Index Calculation Tests ===\n")

    # Test Case 1: K=64, N=8193 (2 tiles: 8192 + 1)
    K = 64
    N = 8193
    K_aligned = 64
    N_aligned = 8208  # align_up(8193, 16)

    print(f"Test 1: K={K}, N={N}")
    print(f"  K_aligned={K_aligned}, N_aligned={N_aligned}")
    print()

    # First weight needed for tile 0: [0, 0]
    idx_0_0 = weight_index_fp16(K_aligned, 0 + 1, 0 + 1)
    print(f"  Weight [0, 0] -> index={idx_0_0}")

    # First weight needed for tile 1: [0, 8192]
    idx_0_8192 = weight_index_fp16(K_aligned, 8192 + 1, 0 + 1)
    print(f"  Weight [0, 8192] -> index={idx_0_8192}")
    print(f"  Offset in bytes: {(idx_0_8192 - idx_0_0) * 2}")
    print()

    # Verify against expected
    # Tile 0 size = K * 8192 = 64 * 8192 = 524288 elements
    expected_offset_elements = 64 * 8192
    expected_offset_bytes = expected_offset_elements * 2
    actual_offset_bytes = (idx_0_8192 - idx_0_0) * 2

    print(f"  Expected offset: {expected_offset_bytes} bytes")
    print(f"  Actual offset:   {actual_offset_bytes} bytes")
    print(f"  Match: {expected_offset_bytes == actual_offset_bytes}")
    print()

    # Test Case 2: K=64, N=16384 (2 tiles: 8192 + 8192)
    N = 16384
    N_aligned = 16384  # Already aligned

    print(f"Test 2: K={K}, N={N}")
    print(f"  K_aligned={K_aligned}, N_aligned={N_aligned}")
    print()

    # First weight needed for tile 1: [0, 8192]
    idx_0_8192 = weight_index_fp16(K_aligned, 8192 + 1, 0 + 1)
    print(f"  Weight [0, 8192] -> index={idx_0_8192}")
    print(f"  Offset in bytes: {idx_0_8192 * 2}")
    print()

    # Check consistency
    expected = 64 * 8192 * 2  # K * n_offset * sizeof(FP16)
    print(f"  Expected (K * n_offset * 2): {expected} bytes")
    print(f"  From weight_index: {idx_0_8192 * 2} bytes")
    print(f"  Match: {expected == idx_0_8192 * 2}")

    print("\n" + "="*70)
    print("PRACTICAL TEST")
    print("="*70)
    print("\nSimulating weight packing to verify offsets:\n")

    # Create small test: K=32, N=33 (2 tiles: 32 + 1)
    K_small = 32
    N_small = 33
    K_aligned_small = 32
    N_aligned_small = 48  # align_up(33, 16)

    print(f"Small test: K={K_small}, N={N_small}")
    print(f"  K_aligned={K_aligned_small}, N_aligned={N_aligned_small}")
    print()

    # Simulate packed weight buffer
    packed = np.zeros(K_aligned_small * N_aligned_small, dtype=np.float16)

    # Pack weights where weight[k,n] = k*1000 + n (identifiable)
    for k in range(K_small):
        for n in range(N_small):
            packed_idx = weight_index_fp16(K_aligned_small, n + 1, k + 1)
            packed[packed_idx] = k * 1000 + n

    # Now verify: what's at index 0? What's at index for [0, 32]?
    idx_0_0 = weight_index_fp16(K_aligned_small, 0 + 1, 0 + 1)
    idx_0_32 = weight_index_fp16(K_aligned_small, 32 + 1, 0 + 1)

    print(f"  Packed[0] (weight [0,0]): {packed[0]}")
    print(f"  Packed[{idx_0_0}] (should be same): {packed[idx_0_0]}")
    print()
    print(f"  Packed[{idx_0_32}] (weight [0,32]): {packed[idx_0_32]}")
    print(f"  Expected: {0 * 1000 + 32} = 32")
    print()

    # Verify tile boundary
    tile0_size = K_small * 32  # 32 * 32 = 1024
    print(f"  Tile 0 size (K * 32): {tile0_size} elements")
    print(f"  Tile 0 starts at index: 0")
    print(f"  Tile 1 should start at index: {tile0_size}")
    print(f"  Tile 1 actual index: {idx_0_32}")
    print(f"  Match: {tile0_size == idx_0_32}")


if __name__ == '__main__':
    test_weight_index_calculation()
