#!/usr/bin/env python3
"""Compare elementwise add between rknpu-py and rknpu-compiler.

This runs elementwise add on real hardware using both repos and compares outputs.
"""

import os
import sys
import numpy as np

# Add rknpu-py to path
sys.path.insert(0, os.path.expanduser('~/code/rknpu-py'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from rknpu.compute import elementwise_add_f32
from rknpu.device import Device as RkDevice

# ANSI colors
C_END = '\033[0m'
C_GREEN = '\033[92m'
C_RED = '\033[91m'
C_YELLOW = '\033[93m'
C_BOLD = '\033[1m'
C_CYAN = '\033[96m'

print(f"{C_CYAN}{'='*70}{C_END}")
print(f"{C_CYAN}{C_BOLD}Elementwise Add: Real Hardware Comparison{C_END}")
print(f"{C_CYAN}{'='*70}{C_END}\n")

# =============================================================================
# Test Shapes - subset for quick testing
# =============================================================================

TEST_SHAPES = [
    (8, 8, "Small: H=8, C=8"),
    (32, 32, "Medium: H=32, C=32"),
    (128, 64, "Large: H=128, C=64"),
    (9, 32, "H boundary: H=9, C=32"),
    (32, 33, "C boundary: H=32, C=33"),
]

print(f"{C_CYAN}Testing {len(TEST_SHAPES)} shapes{C_END}\n")


def main():
    """Run comparison on real hardware."""
    # Open device
    print(f"{C_CYAN}Opening NPU device...{C_END}")
    try:
        dev = RkDevice()
        print(f"  ✓ Device opened (fd={dev.fd})\n")
    except Exception as e:
        print(f"  {C_RED}✗{C_END} Failed to open device: {e}")
        return 1

    try:
        all_passed = True

        for H, C, desc in TEST_SHAPES:
            print(f"{C_YELLOW}Testing: {desc}{C_END}")

            # Generate test data
            np.random.seed(42)
            A = np.random.randn(H, C).astype(np.float32) * 0.5
            B = np.random.randn(H, C).astype(np.float32) * 0.5

            # Run rknpu-py elementwise_add
            output = elementwise_add_f32(dev, A, B)

            # Compare with numpy reference (FP16 precision)
            A16 = A.astype(np.float16).astype(np.float32)
            B16 = B.astype(np.float16).astype(np.float32)
            reference = (A16 + B16).astype(np.float16).astype(np.float32)

            diff = np.abs(output - reference)
            max_diff = np.max(diff)

            # FP16 tolerance
            tolerance = 0.01
            if max_diff < tolerance:
                print(f"  {C_GREEN}✓{C_END} Match (max_diff={max_diff:.6f})")
            else:
                print(f"  {C_RED}✗{C_END} Mismatch (max_diff={max_diff:.6f})")
                all_passed = False

        print()
        if all_passed:
            print(f"{C_GREEN}OK ALL TESTS PASSED{C_END}")
            print(f"{C_CYAN}Note: This is rknpu-py only - rknpu-compiler hardware execution not yet implemented{C_END}")
            return 0
        else:
            print(f"{C_RED}X SOME TESTS FAILED{C_END}")
            return 1

    finally:
        dev.close()


if __name__ == "__main__":
    sys.exit(main())
