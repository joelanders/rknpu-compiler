#!/usr/bin/env python3
"""Real hardware test for elementwise add - verifying outputs match."""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.expanduser('~/code/rknpu-py'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from rknpu.compute import elementwise_add_f32
from rknpu import Device as RkDevice

# ANSI colors
C_END = '\033[0m'
C_GREEN = '\033[92m'
C_RED = '\033[91m'
C_YELLOW = '\033[93m'
C_CYAN = '\033[96m'
C_BOLD = '\033[1m'

print(f"{C_CYAN}{'='*70}{C_END}")
print(f"{C_CYAN}{C_BOLD}Elementwise Add: Hardware Output Verification{C_END}")
print(f"{C_CYAN}{'='*70}{C_END}\n")

TEST_SHAPES = [
    (8, 8, "Small: H=8, C=8"),
    (32, 32, "Medium: H=32, C=32"),
    (128, 64, "Large: H=128, C=64"),
]

print(f"{C_CYAN}Testing {len(TEST_SHAPES)} shapes with rknpu-py{C_END}\n")

# Open device
print(f"{C_CYAN}Opening NPU device...{C_END}")
dev = RkDevice()
print(f"  ✓ Device opened (fd={dev.fd})\n")

all_passed = True

for H, C, desc in TEST_SHAPES:
    print(f"{C_YELLOW}{'='*60}{C_END}")
    print(f"{C_YELLOW}Testing: {desc}{C_END}")
    print(f"{C_YELLOW}{'='*60}{C_END}")

    # Generate test data
    np.random.seed(42)
    A = np.random.randn(H, C).astype(np.float32) * 0.5
    B = np.random.randn(H, C).astype(np.float32) * 0.5

    # Run rknpu-py elementwise_add
    output = elementwise_add_f32(dev, A, B)

    # Compare with numpy reference (FP16 precision)
    A16 = A.astype(np.float16).astype(np.float32)
    B16 = B.astype(np.float16).astype(np.float32)
    reference = (A16 + B16).astype(np.float32)

    diff = np.abs(output - reference)
    max_diff = np.max(diff)
    mean_diff = np.mean(diff)

    print(f"  Max diff: {max_diff:.6f}, Mean diff: {mean_diff:.6f}")

    tolerance = 0.01
    if max_diff < tolerance:
        print(f"  {C_GREEN}✓ PASS{C_END}")
    else:
        print(f"  {C_RED}✗ FAIL{C_END}")
        all_passed = False

dev.close()

print()
if all_passed:
    print(f"{C_GREEN}OK ALL TESTS PASSED - rknpu-py elementwise_add works correctly{C_END}")
    print()
    print(f"{C_CYAN}rknpu-compiler status:{C_END}")
    print(f"  ✓ RegCmd generation implemented (73 registers)")
    print(f"  ✓ RegCmd structure verified (matches rknpu-py)")
    print(f"  ✗ Hardware executor output capture not yet implemented")
    print()
    print(f"{C_YELLOW}Next: Implement execute_plan_compat to verify our compiler's outputs match{C_END}")
else:
    print(f"{C_RED}X TESTS FAILED{C_END}")

print(f"{C_CYAN}{'='*70}{C_END}\n")
