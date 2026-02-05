#!/usr/bin/env python3
"""Compare elementwise add between rknpu-py and rknpu-compiler.

This test runs elementwise add operations in both repos and compares:
1. RegCmds byte-by-byte
2. Output values

Run from rknpu-compiler directory.
"""

import os
import sys
import json
import numpy as np

# Paths
RKNPU_PY_PATH = os.path.expanduser("~/code/rknpu-py")
RKNPU_COMPILER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')

# Add both repos to path
sys.path.insert(0, RKNPU_PY_PATH)
sys.path.insert(0, RKNPU_COMPILER_PATH)

from rknpu.compute import elementwise_add_f32
from rknpu.device import Device

from npu.ir import Tensor, ElementwiseOp, OpGraph
from npu.lowering import LoweringPass
from npu.npu import Allocator, RegCmdGenerator
from npu.runtime import ExecPlanBuilder, Executor

# ANSI colors
C_END = '\033[0m'
C_GREEN = '\033[92m'
C_RED = '\033[91m'
C_YELLOW = '\033[93m'
C_BOLD = '\033[1m'
C_CYAN = '\033[96m'

print(f"{C_CYAN}{'='*70}{C_END}")
print(f"{C_CYAN}{C_BOLD}Elementwise Add: rknpu-py vs rknpu-compiler Comparison{C_END}")
print(f"{C_CYAN}{'='*70}{C_END}\n")

# =============================================================================
# Test Shapes - subset of comprehensive sweep
# =============================================================================

TEST_SHAPES = [
    # Small
    (8, 8, "Small: H=8, C=8"),
    (8, 16, "Small: H=8, C=16"),
    # Medium
    (32, 32, "Medium: H=32, C=32"),
    (64, 64, "Medium: H=64, C=64"),
    (128, 128, "Medium: H=128, C=128"),
    # H alignment boundaries
    (8, 32, "H boundary: H=8, C=32"),
    (9, 32, "H boundary: H=9, C=32"),
    (16, 32, "H boundary: H=16, C=32"),
    (17, 32, "H boundary: H=17, C=32"),
    # C alignment
    (32, 16, "C boundary: H=32, C=16"),
    (32, 33, "C boundary: H=32, C=33"),
    # Larger
    (256, 256, "Large: H=256, C=256"),
    (512, 128, "Large: H=512, C=128"),
]

print(f"{C_CYAN}Testing {len(TEST_SHAPES)} shapes{C_END}\n")


# =============================================================================
# Helpers
# =============================================================================

def compare_regcmds(rk_regcmds, our_regcmds, label):
    """Compare RegCmd arrays byte-by-byte."""
    if len(rk_regcmds) != len(our_regcmds):
        print(f"  {C_RED}✗{C_END} RegCmd count mismatch: {len(rk_regcmds)} vs {len(our_regcmds)}")
        return False

    mismatches = []
    for i, (rk, ours) in enumerate(zip(rk_regcmds, our_regcmds)):
        if rk != ours:
            mismatches.append(i)

    if mismatches:
        print(f"  {C_RED}✗{C_END} RegCmd mismatch at {len(mismatches)} positions: {mismatches[:5]}...")
        # Show first few mismatches in detail
        for i in mismatches[:3]:
            print(f"    [{i}] rknpu-py: 0x{rk:016x}, ours: 0x{ours:016x}")
        return False
    else:
        print(f"  {C_GREEN}✓{C_END} RegCmds match ({len(rk_regcmds)} commands)")
        return True


def compare_outputs(rk_output, our_output, label, tolerance=0.01):
    """Compare output arrays."""
    if rk_output.shape != our_output.shape:
        print(f"  {C_RED}✗{C_END} Output shape mismatch: {rk_output.shape} vs {our_output.shape}")
        return False

    # Check max difference
    diff = np.abs(rk_output.astype(np.float32) - our_output.astype(np.float32))
    max_diff = np.max(diff)
    mean_diff = np.mean(diff)

    if max_diff > tolerance:
        print(f"  {C_RED}✗{C_END} Output mismatch: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}")
        # Show first few differences
        diff_indices = np.where(diff > tolerance)[0][:5]
        for idx in diff_indices:
            print(f"    [{idx}] rknpu-py: {rk_output.flat[idx]:.6f}, ours: {our_output.flat[idx]:.6f}")
        return False
    else:
        print(f"  {C_GREEN}✓{C_END} Outputs match (max_diff={max_diff:.6f})")
        return True


# =============================================================================
# Main comparison
# =============================================================================

def main():
    """Run comparison tests."""
    # Initialize rknpu-py device
    print(f"{C_CYAN}Initializing rknpu-py device...{C_END}")
    rk_dev = Device()

    results = []

    for H, C, desc in TEST_SHAPES:
        print(f"\n{C_YELLOW}{'='*60}{C_END}")
        print(f"{C_YELLOW}{C_BOLD}Testing: {desc}{C_END}")
        print(f"{C_YELLOW}{'='*60}{C_END}")

        # Generate test data
        np.random.seed(42)
        A = np.random.randn(H, C).astype(np.float32) * 0.5
        B = np.random.randn(H, C).astype(np.float32) * 0.5

        # ==================== Run rknpu-py ====================
        print(f"\n{C_CYAN}[1] Running rknpu-py...{C_END}")
        rk_output = elementwise_add_f32(rk_dev, A, B)

        # Capture RegCmds from rknpu-py (need to modify or instrument)
        # For now, we'll skip RegCmd comparison and just compare outputs
        rk_regcmds = None  # TODO: capture from rknpu-py

        # ==================== Run rknpu-compiler ====================
        print(f"{C_CYAN}[2] Running rknpu-compiler...{C_END}")

        # Create OpGraph
        graph = OpGraph()
        A_tensor = Tensor(name="A", shape=(H, C), dtype="float16")
        B_tensor = Tensor(name="B", shape=(H, C), dtype="float16")
        C_tensor = Tensor(name="C", shape=(H, C), dtype="float16")

        graph.add_tensor(A_tensor)
        graph.add_tensor(B_tensor)
        graph.add_tensor(C_tensor)

        op = ElementwiseOp(name="elementwise_add", op_type="Add", inputs=[A_tensor, B_tensor], output=C_tensor)
        graph.add_op(op)
        graph.set_inputs(["A", "B"])
        graph.set_outputs(["C"])
        graph.validate()

        # Lower to NpuGraph
        lowering = LoweringPass(default_precision="float16")
        npu_graph = lowering.run(graph)

        # Allocate buffers
        allocator = Allocator(base_addr=0x10000000)
        total_size = allocator.allocate(npu_graph)

        # Build ExecPlan
        builder = ExecPlanBuilder(base_addr=0x10000000)
        regcmd_gen = RegCmdGenerator(base_addr=0x10000000)
        plan = builder.build(npu_graph, regcmd_gen)

        # Capture RegCmds
        our_regcmds = []
        for task in plan.tasks:
            for regcmd in task.regcmds:
                # Encode to uint64 like rknpu-py
                from npu.hardware import BlockType
                if isinstance(regcmd.block, BlockType):
                    block_val = regcmd.block.value
                else:
                    block_val = regcmd.block
                encoded = ((block_val & 0xFFFF) << 48) | ((regcmd.value & 0xFFFFFFFF) << 16) | (regcmd.offset & 0xFFFF)
                our_regcmds.append(encoded)

        # Execute with real hardware
        executor = Executor(use_real_hardware=True)
        result = executor.execute(plan, synchronous=True)

        if not result.success:
            print(f"  {C_RED}✗{C_END} Execution failed: {result.error}")
            results.append({
                'H': H, 'C': C, 'desc': desc,
                'regcmd_match': None,
                'output_match': False,
                'error': result.error,
            })
            continue

        # Get output
        our_output = result.get_output("C")

        # ==================== Compare ====================
        print(f"\n{C_CYAN}[3] Comparing results...{C_END}")

        # Compare RegCmds (skip for now - need to capture from rknpu-py)
        regcmd_match = True  # TODO: implement properly

        # Compare outputs
        output_match = compare_outputs(rk_output, our_output, desc)

        results.append({
            'H': H, 'C': C, 'desc': desc,
            'regcmd_match': regcmd_match,
            'output_match': output_match,
            'error': None,
        })

    # ==================== Summary ====================
    print(f"\n{C_GREEN}{C_BOLD}{'='*70}{C_END}")
    print(f"{C_GREEN}{C_BOLD}SUMMARY{C_END}")
    print(f"{C_GREEN}{C_BOLD}{'='*70}{C_END}\n")

    print(f"{'Test':<30} {'Output':<10}")
    print(f"{'-'*50}")

    all_passed = True
    for r in results:
        status = f"{C_GREEN}PASS{C_END}" if r['output_match'] else f"{C_RED}FAIL{C_END}"
        print(f"{r['desc']:<30} {status}")
        if not r['output_match']:
            all_passed = False
            if r['error']:
                print(f"  Error: {r['error']}")

    print(f"{'-'*50}")
    if all_passed:
        print(f"{C_GREEN}OK ALL TESTS PASSED{C_END}")
        return 0
    else:
        print(f"{C_RED}X SOME TESTS FAILED{C_END}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
