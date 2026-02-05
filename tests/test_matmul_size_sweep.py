#!/usr/bin/env python3
"""Matmul size sweep test for rknpu-compiler.

This test compiles and executes matmul graphs with different N sizes
to verify tiling behavior matches rknpu-py.

Run with DRY_RUN mode to avoid hardware access:
    RKNPU_DRY_RUN=1 RKNPU_DEBUG=1 python test_matmul_size_sweep.py
"""

import os
import sys
import numpy as np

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
print(f"{C_YELLOW}{C_BOLD}rknpu-compiler: Matmul Size Sweep{C_END}")
print(f"{C_YELLOW}{'='*70}{C_END}\n")

# Test configurations: (M, K, N, description)
# Note: rknpu-py uses NPU_MAX_N_PER_SUBMIT=8192
TESTS = [
    (4, 32, 16, "Small N - No tiling (N=16 < 8192)"),
    (4, 32, 256, "Medium N - No tiling (N=256 < 8192)"),
    (4, 32, 1024, "Larger N - No tiling (N=1024 < 8192)"),
    (4, 32, 8192, "Max N - Boundary (N=8192 = MAX_N)"),
    (4, 32, 32768, "Large N - 4 tiles (N=32768 > MAX_N)"),
    (4, 32, 40000, "Larger N - 5 tiles (N=40000)"),
]

print(f"{C_CYAN}Expected behavior based on rknpu-py:{C_END}")
print(f"{C_CYAN}- N <= 8192: 1 RegCmd, 1 submit{C_END}")
print(f"{C_CYAN}- N = 32768: 4 RegCmds, 4 submits{C_END}")
print(f"{C_CYAN}- N = 40000: 5 RegCmds, 5 submits{C_END}\n")

# Test each configuration
results = []
for i, (M, K, N, desc) in enumerate(TESTS):
    print(f"\n{C_GREEN}{C_BOLD}{'='*70}{C_END}")
    print(f"{C_GREEN}{C_BOLD}TEST {i+1}/{len(TESTS)}: M={M}, K={K}, N={N}{C_END}")
    print(f"{C_GREEN}{desc}{C_END}")
    print(f"{C_GREEN}{C_BOLD}{'='*70}{C_END}\n")

    try:
        # ========== Step 1: Create OpGraph ==========
        print(f"{C_CYAN}[1/5] Creating OpGraph...{C_END}")
        graph = OpGraph()

        A = Tensor(name="A", shape=(M, K), dtype="float16")
        B = Tensor(name="B", shape=(K, N), dtype="float16")
        C = Tensor(name="C", shape=(M, N), dtype="float16")

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(C)

        op = MatmulOp(name=f"matmul_N{N}", A=A, B=B, C=C, precision=Precision.FP16)
        graph.add_op(op)

        graph.set_inputs(["A", "B"])
        graph.set_outputs(["C"])
        graph.validate()

        print(f"{C_CYAN}  Created graph: C[{M},{N}] = A[{M},{K}] @ B[{K},{N}]{C_END}")

        # ========== Step 2: Lower to NpuGraph ==========
        print(f"{C_CYAN}[2/5] Lowering to NpuGraph...{C_END}")
        lowering = LoweringPass(default_precision="float16")
        npu_graph = lowering.run(graph)

        print(f"{C_CYAN}  Lowered to {len(npu_graph.tasks)} task(s){C_END}")

        # ========== Step 3: Allocate buffers ==========
        print(f"{C_CYAN}[3/5] Allocating buffers...{C_END}")
        allocator = Allocator(base_addr=0x10000000)
        total_size = allocator.allocate(npu_graph)

        print(f"{C_CYAN}  Total DMA size: {total_size:,} bytes{C_END}")
        for name, handle in npu_graph.tensors.items():
            print(f"{C_CYAN}    {name}: dma_addr=0x{handle.dma_addr:08x}, size={handle.size_bytes}{C_END}")

        # ========== Step 4: Generate RegCmds ==========
        print(f"{C_CYAN}[4/5] Generating RegCmds...{C_END}")
        builder = ExecPlanBuilder(base_addr=0x10000000)
        regcmd_gen = RegCmdGenerator(base_addr=0x10000000)
        plan = builder.build(npu_graph, regcmd_gen)

        print(f"{C_CYAN}  Generated {len(plan.tasks)} task(s){C_END}")
        for j, task in enumerate(plan.tasks):
            task_name = plan.metadata.get(f'task_{j}', f'task_{j}')
            print(f"{C_CYAN}    Task {j}: {task_name} ({len(task.regcmds)} RegCmds){C_END}")

        # ========== Step 5: Execute ==========
        print(f"{C_CYAN}[5/5] Executing (DRY_RUN mode)...{C_END}")
        executor = Executor(use_real_hardware=False)
        result = executor.execute(plan, synchronous=True)

        # ========== Results ==========
        if result.success:
            print(f"\n{C_GREEN}✓ SUCCESS{C_END}")
            print(f"{C_GREEN}  Tasks completed: {result.tasks_completed}{C_END}")
            print(f"{C_GREEN}  Elapsed: {result.elapsed_ms}ms{C_END}")

            results.append({
                'test': i+1,
                'M': M,
                'K': K,
                'N': N,
                'tasks': len(plan.tasks),
                'regcmds_per_task': len(plan.tasks[0].regcmds) if plan.tasks else 0,
                'total_regcmds': sum(len(t.regcmds) for t in plan.tasks),
                'success': True,
                'error': None,
            })
        else:
            print(f"\n{C_RED}✗ FAILED{C_END}")
            print(f"{C_RED}  Error: {result.error}{C_END}")
            results.append({
                'test': i+1,
                'M': M,
                'K': K,
                'N': N,
                'tasks': 0,
                'regcmds_per_task': 0,
                'total_regcmds': 0,
                'success': False,
                'error': result.error,
            })

    except Exception as e:
        print(f"\n{C_RED}✗ EXCEPTION{C_END}")
        print(f"{C_RED}  {type(e).__name__}: {e}{C_END}")
        import traceback
        traceback.print_exc()
        results.append({
            'test': i+1,
            'M': M,
            'K': K,
            'N': N,
            'tasks': 0,
            'regcmds_per_task': 0,
            'total_regcmds': 0,
            'success': False,
            'error': str(e),
        })

# ========== Summary ==========
print(f"\n{C_GREEN}{C_BOLD}{'='*70}{C_END}")
print(f"{C_GREEN}{C_BOLD}SUMMARY{C_END}")
print(f"{C_GREEN}{C_BOLD}{'='*70}{C_END}\n")

print(f"{'Test':<6} {'M':<4} {'K':<4} {'N':<8} {'Tasks':<8} {'RegCmds':<10} {'Status':<8}")
print(f"{'-'*70}")

for r in results:
    status = f"{C_GREEN}PASS{C_END}" if r['success'] else f"{C_RED}FAIL{C_END}"
    print(f"{r['test']:<6} {r['M']:<4} {r['K']:<4} {r['N']:<8} {r['tasks']:<8} {r['total_regcmds']:<10} {status}")

print(f"\n{C_YELLOW}NOTE: This is rknpu-compiler output{C_END}")
print(f"{C_YELLOW}Compare with rknpu-py output to verify tiling behavior{C_END}")
print(f"{C_GREEN}{C_BOLD}{'='*70}{C_END}\n")

# Exit with error code if any test failed
if not all(r['success'] for r in results):
    sys.exit(1)
