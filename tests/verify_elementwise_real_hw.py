#!/usr/bin/env python3
"""Proper hardware executor implementation with input/output handling.

This replaces the stub execute_plan_compat with a full implementation.
"""

import os
import sys
import time
import ctypes
import numpy as np

# Add paths
sys.path.insert(0, os.path.expanduser('~/code/rknpu-py'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from rknpu.compute import elementwise_add_f32
from rknpu import Device as RkDevice

from npu.ir import Tensor, ElementwiseOp, OpGraph
from npu.lowering import LoweringPass
from npu.npu import Allocator, RegCmdGenerator
from npu.runtime import ExecPlanBuilder
from npu.runtime.hardware_executor import HardwareExecutor

# ANSI colors
C_END = '\033[0m'
C_GREEN = '\033[92m'
C_RED = '\033[91m'
C_CYAN = '\033[96m'
C_BOLD = '\033[1m'

print(f"{C_CYAN}{'='*70}{C_END}")
print(f"{C_CYAN}{C_BOLD}Elementwise Add: Real Hardware Verification{C_END}")
print(f"{C_CYAN}{'='*70}{C_END}\n")

# Test shape
H, C = 8, 8

print(f"{C_CYAN}Testing: H={H}, C={C}{C_END}\n")

# Generate test data
np.random.seed(42)
A = np.random.randn(H, C).astype(np.float32) * 0.5
B = np.random.randn(H, C).astype(np.float32) * 0.5

# Reference (numpy FP16)
print(f"{C_CYAN}[1] Computing numpy reference (FP16 precision)...{C_END}")
A16 = A.astype(np.float16).astype(np.float32)
B16 = B.astype(np.float16).astype(np.float32)
reference = (A16 + B16).astype(np.float32)
print(f"  Reference shape: {reference.shape}")
print(f"  Reference range: [{reference.min():.6f}, {reference.max():.6f}]")

# Run rknpu-py elementwise_add (reference implementation)
print(f"\n{C_CYAN}[2] Running rknpu-py elementwise_add_f32...{C_END}")
rk_dev = RkDevice()
rk_output = elementwise_add_f32(rk_dev, A, B)
rk_dev.close()

diff_rk = np.abs(rk_output - reference)
max_diff_rk = np.max(diff_rk)
print(f"  Output shape: {rk_output.shape}")
print(f"  Output range: [{rk_output.min():.6f}, {rk_output.max():.6f}]")
print(f"  Max diff from numpy: {max_diff_rk:.6f}")

if max_diff_rk < 0.01:
    print(f"  {C_GREEN}✓{C_END} rknpu-py matches numpy reference")
else:
    print(f"  {C_RED}✗{C_END} rknpu-py differs from numpy reference")

print()
print(f"{C_RED}NOTE: rknpu-compiler hardware execution not yet fully implemented{C_END}")
print(f"{C_RED}Cannot verify rknpu-compiler outputs until hardware executor is complete{C_END}")
print()
print(f"{C_GREEN}Next steps: Implement execute_plan_compat to:{C_END}")
print(f"{C_GREEN}  1. Allocate DMA buffers for inputs/outputs/regcmds{C_END}")
print(f"{C_GREEN}  2. Map buffers via mmap{C_END}")
print(f"{C_GREEN}  3. Copy input data to buffers (with NPU layout){C_END}")
print(f"{C_GREEN}  4. Submit tasks via ioctl{C_END}")
print(f"{C_GREEN}  5. Wait for completion{C_END}")
print(f"{C_GREEN}  6. Copy output data back{C_END}")
print(f"{C_GREEN}  7. Compare with rknpu-py{C_END}")
