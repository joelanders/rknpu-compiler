#!/usr/bin/env python3
"""Comprehensive elementwise add sweep test for rknpu-compiler.

This test compiles and executes elementwise add graphs with a wide variety of shapes
to verify that rknpu-compiler handles all cases correctly, including:
- H alignment boundaries (H aligned to 8)
- C alignment boundaries
- Various mixed shapes
- Edge cases

Run with DRY_RUN mode to avoid hardware access:
    RKNPU_DRY_RUN=1 RKNPU_DEBUG=1 python test_comprehensive_elementwise_add_sweep.py
"""

import os
import sys

# IMPORTANT: Enable DRY_RUN mode to avoid hardware access
os.environ['RKNPU_DRY_RUN'] = '1'
os.environ['RKNPU_DEBUG'] = '1'

# Add npu to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from npu.ir import (
    Tensor,
    ElementwiseOp,
    OpGraph,
)
from npu.lowering import LoweringPass
from npu.npu import (
    Allocator,
    RegCmdGenerator,
    NpuGraph,
)
from npu.runtime import (
    ExecPlanBuilder,
    Executor,
)

# ANSI colors
C_END = '\033[0m'
C_GREEN = '\033[92m'
C_YELLOW = '\033[93m'
C_CYAN = '\033[96m'
C_BOLD = '\033[1m'
C_RED = '\033[91m'

print(f"{C_YELLOW}{'='*70}{C_END}")
print(f"{C_YELLOW}{C_BOLD}rknpu-compiler: Comprehensive Elementwise Add Sweep{C_END}")
print(f"{C_YELLOW}{'='*70}{C_END}\n")

# =============================================================================
# Test Configurations - from rknpu-py/tests/test_elementwise.py
# =============================================================================

# From test_elementwise.py - SMOKE_TESTS
SMOKE_TESTS = [
    (256, 768, "Smoke: H=256, C=768"),
    (128, 64, "Smoke: H=128, C=64"),
    (32, 32, "Smoke: H=32, C=32"),
]

# From test_elementwise.py - EW_ADD_SWEEP
EXISTING_SWEEP = [
    (8, 1, "Small: H=8, C=1"),
    (8, 8, "Small: H=8, C=8"),
    (16, 32, "Medium: H=16, C=32"),
    (64, 16, "Medium: H=64, C=16"),
    (128, 64, "Medium: H=128, C=64"),
    (512, 128, "Large: H=512, C=128"),
    (1024, 64, "Large: H=1024, C=64"),
    (8, 3, "Non-power-of-2: C=3"),
    (8, 7, "Non-power-of-2: C=7"),
    (16, 33, "Non-power-of-2: C=33"),
    (256, 256, "Square: H=256, C=256"),
    (512, 64, "Wide: H=512, C=64"),
    (2048, 32, "Wide: H=2048, C=32"),
    (8, 16, "Mixed: H=8, C=16"),
    (16, 8, "Mixed: H=16, C=8"),
]

# From test_elementwise.py - EW_H_BOUNDARY
# H alignment boundary sweep (H aligned to 8)
H_BOUNDARY_TESTS = [
    (H, 32, f"H boundary: H={H}")
    for H in [8, 9, 15, 16, 17, 24, 32, 33, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
]

# From test_elementwise.py - EW_C_BOUNDARY
# C near NPU_MAX_EW_WIDTH boundary (8176, not 8192)
C_BOUNDARY_TESTS = [
    (8, C, f"C boundary: C={C}")
    for C in [1, 2, 7, 8, 15, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8000, 8176]
]

# Combine all tests
ALL_TESTS = (
    SMOKE_TESTS +
    EXISTING_SWEEP +
    H_BOUNDARY_TESTS +
    C_BOUNDARY_TESTS
)

print(f"{C_CYAN}Total tests: {len(ALL_TESTS)}{C_END}\n")
print(f"{C_CYAN}Test categories:{C_END}")
print(f"{C_CYAN}- Smoke tests: {len(SMOKE_TESTS)}{C_END}")
print(f"{C_CYAN}- Existing sweep: {len(EXISTING_SWEEP)}{C_END}")
print(f"{C_CYAN}- H boundary sweep: {len(H_BOUNDARY_TESTS)}{C_END}")
print(f"{C_CYAN}- C boundary sweep: {len(C_BOUNDARY_TESTS)}{C_END}")
print()

# =============================================================================
# Test Runner
# =============================================================================

def run_test(H, C, desc):
    """Run a single elementwise add test."""
    try:
        # ========== Step 1: Create OpGraph ==========
        graph = OpGraph()

        A = Tensor(name="A", shape=(H, C), dtype="float16")
        B = Tensor(name="B", shape=(H, C), dtype="float16")
        C_out = Tensor(name="C", shape=(H, C), dtype="float16")

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(C_out)

        op = ElementwiseOp(name="elementwise_add", op_type="Add", inputs=[A, B], output=C_out)
        graph.add_op(op)

        graph.set_inputs(["A", "B"])
        graph.set_outputs(["C"])
        graph.validate()

        # ========== Step 2: Lower to NpuGraph ==========
        lowering = LoweringPass(default_precision="float16")
        npu_graph = lowering.run(graph)

        # ========== Step 3: Allocate buffers ==========
        allocator = Allocator(base_addr=0x10000000)
        total_size = allocator.allocate(npu_graph)

        # ========== Step 4: Build ExecPlan ==========
        builder = ExecPlanBuilder(base_addr=0x10000000)
        regcmd_gen = RegCmdGenerator(base_addr=0x10000000)
        plan = builder.build(npu_graph, regcmd_gen)

        # ========== Step 5: Execute ==========
        executor = Executor(use_real_hardware=False)
        result = executor.execute(plan, synchronous=True)

        # ========== Results ==========
        if result.success:
            return {
                'H': H, 'C': C, 'desc': desc,
                'success': True,
                'num_tasks': len(plan.tasks),
                'num_regcmds': sum(len(t.regcmds) for t in plan.tasks),
                'buffer_size_bytes': total_size,
                'error': None,
            }
        else:
            return {
                'H': H, 'C': C, 'desc': desc,
                'success': False,
                'num_tasks': 0,
                'num_regcmds': 0,
                'buffer_size_bytes': 0,
                'error': result.error,
            }

    except Exception as e:
        import traceback
        traceback.print_exc()
        return {
            'H': H, 'C': C, 'desc': desc,
            'success': False,
            'num_tasks': 0,
            'num_regcmds': 0,
            'buffer_size_bytes': 0,
            'error': str(e),
        }


# =============================================================================
# Main
# =============================================================================

def main():
    """Run all tests and report results."""
    results = []

    for i, (H, C, desc) in enumerate(ALL_TESTS):
        # Progress indicator
        if (i + 1) % 10 == 0 or i == 0:
            print(f"{C_CYAN}[{i+1}/{len(ALL_TESTS)}] Testing: {desc}{C_END}")

        result = run_test(H, C, desc)
        results.append(result)

    # ========== Summary ==========
    print(f"\n{C_GREEN}{C_BOLD}{'='*70}{C_END}")
    print(f"{C_GREEN}{C_BOLD}SUMMARY{C_END}")
    print(f"{C_GREEN}{C_BOLD}{'='*70}{C_END}\n")

    # Group results by category
    from collections import defaultdict
    categories = defaultdict(list)
    for r in results:
        # Extract category from description
        cat = r['desc'].split(':')[0] if ':' in r['desc'] else 'Other'
        categories[cat].append(r)

    print(f"{'Category':<20} {'Tests':<6} {'Passed':<8} {'Failed':<8}")
    print(f"{'-'*60}")

    total_passed = 0
    total_failed = 0

    for cat, cat_results in sorted(categories.items()):
        passed = sum(1 for r in cat_results if r['success'])
        failed = sum(1 for r in cat_results if not r['success'])
        total_passed += passed
        total_failed += failed

        status = f"{C_GREEN}PASS{C_END}" if failed == 0 else f"{C_RED}FAIL{C_END}"
        print(f"{cat:<20} {len(cat_results):<6} {passed:<8} {failed:<8} {status}")

    print(f"{'-'*60}")
    print(f"{'TOTAL':<20} {len(results):<6} {total_passed:<8} {total_failed:<8}")

    print()
    if total_failed == 0:
        print(f"{C_GREEN}OK ALL TESTS PASSED{C_END}")
        return 0
    else:
        print(f"{C_RED}X {total_failed} TESTS FAILED{C_END}")

        # Show failures
        print(f"\n{C_RED}Failed tests:{C_END}")
        for r in results:
            if not r['success']:
                print(f"  {C_RED}✗{C_END} {r['desc']}: {r['error']}")

        return 1


if __name__ == "__main__":
    sys.exit(main())
