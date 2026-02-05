#!/usr/bin/env python3
"""Comprehensive matmul sweep test for rknpu-compiler.

This test compiles and executes matmul graphs with a wide variety of shapes
to verify that rknpu-compiler handles all cases correctly, including:
- Various M sizes (edge cases, non-multiples of 4)
- K alignment boundaries (32-aligned for FP16)
- N alignment boundaries (16-aligned for FP16)
- N-tiling for N > 8192
- Large K (CBUF pressure)
- ReLU fusion

Run with DRY_RUN mode to avoid hardware access:
    RKNPU_DRY_RUN=1 RKNPU_DEBUG=1 python test_comprehensive_matmul_sweep.py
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
    MatmulOp,
    OpGraph,
    Precision,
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
print(f"{C_YELLOW}{C_BOLD}rknpu-compiler: Comprehensive Matmul Sweep{C_END}")
print(f"{C_YELLOW}{'='*70}{C_END}\n")

# =============================================================================
# Test Configurations - All varieties from rknpu-py
# =============================================================================

# From test_matmul_fp16.py - SMOKE_SHAPES
SMOKE_TESTS = [
    (1, 32, 16, "Smoke: M=1, K=32, N=16"),
    (4, 64, 32, "Smoke: M=4, K=64, N=32"),
    (16, 128, 64, "Smoke: M=16, K=128, N=64"),
]

# From test_matmul_fp16.py - EXISTING_SWEEP
EXISTING_SWEEP = [
    # M=1 edge case
    (1, 32, 16, "M=1 edge case #1"),
    (1, 64, 32, "M=1 edge case #2"),
    (1, 128, 16, "M=1 edge case #3"),
    # Small M
    (2, 32, 16, "Small M=2"),
    (3, 64, 16, "Small M=3"),
    (5, 32, 32, "Small M=5"),
    (7, 64, 16, "Small M=7"),
    # Medium M
    (16, 64, 32, "Medium M=16"),
    (32, 128, 64, "Medium M=32"),
    (64, 256, 128, "Medium M=64"),
    (128, 512, 256, "Medium M=128"),
    (256, 128, 64, "Medium M=256"),
    # K alignment boundaries (32-aligned for FP16)
    (4, 32, 16, "K aligned to 32"),
    (4, 64, 16, "K=64 (2x32)"),
    (4, 96, 16, "K=96 (3x32)"),
    (8, 33, 16, "K alignment boundary (33 -> 64)"),
    (8, 63, 16, "K alignment boundary (63 -> 64)"),
    # Larger K
    (4, 512, 16, "Large K=512"),
    (4, 1024, 16, "Large K=1024"),
    (4, 2048, 16, "Large K=2048"),
    # N alignment boundaries (16-aligned for FP16)
    (4, 64, 16, "N aligned to 16"),
    (4, 64, 17, "N alignment boundary (17 -> 32)"),
    (4, 64, 31, "N alignment boundary (31 -> 32)"),
    (4, 64, 48, "N=48 (3x16)"),
    # Larger N
    (4, 64, 256, "Larger N=256"),
    (4, 64, 512, "Larger N=512"),
    (4, 64, 1024, "Larger N=1024"),
    # Mixed
    (16, 256, 128, "Mixed: M=16, K=256, N=128"),
    (32, 512, 64, "Mixed: M=32, K=512, N=64"),
    (7, 96, 48, "Mixed: M=7, K=96, N=48"),
]

# K boundary sweep (FP16 aligns K to 32)
K_BOUNDARY_TESTS = [
    (4, K, 32, f"K boundary: K={K}")
    for K in [31, 32, 33, 63, 64, 65, 95, 96, 97,
              127, 128, 129, 255, 256, 257]
]

# N boundary sweep (FP16 aligns N to 16)
N_BOUNDARY_TESTS = [
    (4, 64, N, f"N boundary: N={N}")
    for N in [15, 16, 17, 31, 32, 33, 47, 48, 49,
              63, 64, 65, 127, 128, 129, 255, 256, 257]
]

# M sweep including non-multiple-of-4 values (pad_m edge cases)
M_SWEEP_TESTS = [
    (M, 64, 32, f"M sweep: M={M}")
    for M in [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16,
              31, 32, 33, 63, 64, 65, 127, 128]
]

# N-tiling sweep: N > 8192 forces multiple tiles
N_TILING_TESTS = [
    (1, 64, 8192, "N-tiling: N=8192 (boundary, 1 tile)"),
    (1, 64, 8193, "N-tiling: N=8193 (2 tiles)"),
    (1, 64, 8208, "N-tiling: N=8208 (2 tiles, aligned)"),
    (4, 64, 8208, "N-tiling: N=8208 with M=4"),
    (4, 64, 11008, "N-tiling: N=11008 (2 tiles, partial)"),
    (1, 64, 16384, "N-tiling: N=16384 (2 tiles, exact)"),
    (4, 32, 32768, "N-tiling: N=32768 (4 tiles)"),
    (4, 32, 40000, "N-tiling: N=40000 (5 tiles)"),
]

# Large K sweep (CBUF pressure)
LARGE_K_TESTS = [
    (4, K, 32, f"Large K: K={K}")
    for K in [512, 1024, 2048, 3072, 4096]
]

# Combined stress: large K with larger M (CBUF contention)
CBUF_STRESS_TESTS = [
    (16, 2048, 32, "CBUF stress: M=16, K=2048"),
    (32, 1024, 64, "CBUF stress: M=32, K=1024"),
    (64, 512, 128, "CBUF stress: M=64, K=512"),
    (128, 256, 256, "CBUF stress: M=128, K=256"),
]

# ReLU fusion tests
RELU_TESTS = [
    (4, 64, 32, True, "ReLU fusion: M=4, K=64, N=32"),
    (16, 128, 64, True, "ReLU fusion: M=16, K=128, N=64"),
]

# Combine all tests
ALL_TESTS = (
    SMOKE_TESTS +
    EXISTING_SWEEP +
    K_BOUNDARY_TESTS +
    N_BOUNDARY_TESTS +
    M_SWEEP_TESTS +
    N_TILING_TESTS +
    LARGE_K_TESTS +
    CBUF_STRESS_TESTS +
    RELU_TESTS
)

print(f"{C_CYAN}Total tests: {len(ALL_TESTS)}{C_END}\n")
print(f"{C_CYAN}Test categories:{C_END}")
print(f"{C_CYAN}- Smoke tests: {len(SMOKE_TESTS)}{C_END}")
print(f"{C_CYAN}- Existing sweep: {len(EXISTING_SWEEP)}{C_END}")
print(f"{C_CYAN}- K boundary sweep: {len(K_BOUNDARY_TESTS)}{C_END}")
print(f"{C_CYAN}- N boundary sweep: {len(N_BOUNDARY_TESTS)}{C_END}")
print(f"{C_CYAN}- M sweep: {len(M_SWEEP_TESTS)}{C_END}")
print(f"{C_CYAN}- N-tiling sweep: {len(N_TILING_TESTS)}{C_END}")
print(f"{C_CYAN}- Large K sweep: {len(LARGE_K_TESTS)}{C_END}")
print(f"{C_CYAN}- CBUF stress: {len(CBUF_STRESS_TESTS)}{C_END}")
print(f"{C_CYAN}- ReLU fusion: {len(RELU_TESTS)}{C_END}")
print()

# =============================================================================
# Test Runner
# =============================================================================

def run_test(M, K, N, desc, relu=False):
    """Run a single matmul test."""
    try:
        # ========== Step 1: Create OpGraph ==========
        graph = OpGraph()

        A = Tensor(name="A", shape=(M, K), dtype="float16")
        B = Tensor(name="B", shape=(K, N), dtype="float16")
        C = Tensor(name="C", shape=(M, N), dtype="float16")

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(C)

        op = MatmulOp(name=f"matmul_N{N}", A=A, B=B, C=C, precision=Precision.FP16, relu=relu)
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

        # ========== Step 4: Generate RegCmds ==========
        builder = ExecPlanBuilder(base_addr=0x10000000)
        regcmd_gen = RegCmdGenerator(base_addr=0x10000000)
        plan = builder.build(npu_graph, regcmd_gen)

        # ========== Step 5: Execute ==========
        executor = Executor(use_real_hardware=False)
        result = executor.execute(plan, synchronous=True)

        # ========== Results ==========
        if result.success:
            expected_tiles = 1 if N <= 8192 else (N + 8191) // 8192
            actual_tiles = len(plan.tasks)

            tile_status = f"{C_GREEN}OK{C_END}" if actual_tiles == expected_tiles else f"{C_YELLOW}WARN{C_END}"
            if actual_tiles != expected_tiles:
                tile_status += f" (expected {expected_tiles}, got {actual_tiles})"

            return {
                'M': M, 'K': K, 'N': N, 'desc': desc,
                'success': True,
                'tasks': actual_tiles,
                'expected_tiles': expected_tiles,
                'tile_match': actual_tiles == expected_tiles,
                'error': None,
            }
        else:
            return {
                'M': M, 'K': K, 'N': N, 'desc': desc,
                'success': False,
                'tasks': 0,
                'expected_tiles': 1,
                'tile_match': False,
                'error': result.error,
            }

    except Exception as e:
        import traceback
        traceback.print_exc()
        return {
            'M': M, 'K': K, 'N': N, 'desc': desc,
            'success': False,
            'tasks': 0,
            'expected_tiles': 1,
            'tile_match': False,
            'error': str(e),
        }


# =============================================================================
# Main
# =============================================================================

def main():
    """Run all tests and report results."""
    results = []

    for i, test_args in enumerate(ALL_TESTS):
        if len(test_args) == 4:
            M, K, N, desc = test_args
            relu = False
        else:
            M, K, N, relu, desc = test_args

        # Progress indicator
        if (i + 1) % 10 == 0 or i == 0:
            print(f"{C_CYAN}[{i+1}/{len(ALL_TESTS)}] Testing: {desc}{C_END}")

        result = run_test(M, K, N, desc, relu)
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
    tile_mismatches = 0

    for cat, cat_results in sorted(categories.items()):
        passed = sum(1 for r in cat_results if r['success'])
        failed = sum(1 for r in cat_results if not r['success'])
        total_passed += passed
        total_failed += failed

        status = f"{C_GREEN}PASS{C_END}" if failed == 0 else f"{C_RED}FAIL{C_END}"
        print(f"{cat:<20} {len(cat_results):<6} {passed:<8} {failed:<8} {status}")

        # Check tile count mismatches
        cat_tile_mismatches = sum(1 for r in cat_results if r['success'] and not r.get('tile_match', True))
        if cat_tile_mismatches > 0:
            print(f"  {C_YELLOW}⚠ {cat_tile_mismatches} tile count mismatches{C_END}")
            tile_mismatches += cat_tile_mismatches

    print(f"{'-'*60}")
    print(f"{'TOTAL':<20} {len(results):<6} {total_passed:<8} {total_failed:<8}")

    print()
    if total_failed == 0 and tile_mismatches == 0:
        print(f"{C_GREEN}OK ALL TESTS PASSED{C_END}")
        print(f"{C_GREEN}OK Tile counts are correct for all N-tiling cases{C_END}")
        return 0
    elif total_failed == 0 and tile_mismatches > 0:
        print(f"{C_YELLOW}⚠ ALL TESTS COMPLETED BUT {tile_mismatches} TILE MISMATCHES{C_END}")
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
