#!/usr/bin/env python3
"""Elementwise add hardware execution sweep - real NPU execution.

Tests a representative subset of shapes to verify the compiler works correctly
across different boundary conditions.
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.expanduser('~/code/rknpu-py'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from rknpu import Device as RkDevice
from rknpu.compute import elementwise_add_f32
from npu.ir import Tensor, ElementwiseOp, OpGraph
from npu.lowering import LoweringPass
from npu.npu import Allocator, RegCmdGenerator
from npu.runtime import ExecPlanBuilder
from npu.runtime.hardware_executor import HardwareExecutor, execute_plan_compat


def run_elementwise_sweep():
    """Run elementwise sweep test."""

    # ANSI colors
    C_END = '\033[0m'
    C_GREEN = '\033[92m'
    C_RED = '\033[91m'
    C_CYAN = '\033[96m'
    C_BOLD = '\033[1m'

    print(f"{C_CYAN}{'='*70}{C_END}")
    print(f"{C_CYAN}{C_BOLD}Elementwise Add: Hardware Execution Sweep{C_END}")
    print(f"{C_CYAN}{'='*70}{C_END}\n")

    # Test cases - representative subset
    test_cases = [
        # Smoke tests
        ("Small: H=8, C=8", 8, 8),
        ("Medium: H=32, C=32", 32, 32),
        ("Large: H=128, C=64", 128, 64),

        # H boundary (alignment to 8)
        ("H boundary: H=8", 8, 64),
        ("H boundary: H=9", 9, 64),
        ("H boundary: H=16", 16, 64),
        ("H boundary: H=17", 17, 64),

        # C boundary
        ("C boundary: C=8", 64, 8),
        ("C boundary: C=16", 64, 16),
        ("C boundary: C=128", 64, 128),
        ("C boundary: C=129", 64, 129),
    ]

    total_tests = len(test_cases)
    passed = 0
    failed = 0

    for test_name, H, C in test_cases:
        print(f"{C_CYAN}[{passed + failed + 1}/{total_tests}] Testing: {test_name}{C_END}")

        try:
            # Generate test data
            np.random.seed(42)
            A = np.random.randn(H, C).astype(np.float32) * 0.5
            B = np.random.randn(H, C).astype(np.float32) * 0.5

            # Reference (numpy FP16)
            A16 = A.astype(np.float16).astype(np.float32)
            B16 = B.astype(np.float16).astype(np.float32)
            reference = (A16 + B16).astype(np.float32)

            # Build graph
            graph = OpGraph()
            A_t = Tensor(name="A", shape=(H, C), dtype="float16")
            B_t = Tensor(name="B", shape=(H, C), dtype="float16")
            C_t = Tensor(name="C", shape=(H, C), dtype="float16")
            graph.add_tensor(A_t)
            graph.add_tensor(B_t)
            graph.add_tensor(C_t)
            op = ElementwiseOp(name="elementwise_add", op_type="Add", inputs=[A_t, B_t], output=C_t)
            graph.add_op(op)
            graph.set_inputs(["A", "B"])
            graph.set_outputs(["C"])
            graph.validate()

            # Lower
            lowering = LoweringPass(default_precision="float16")
            npu_graph = lowering.run(graph)

            # Allocate
            allocator = Allocator(base_addr=0x10000000)
            allocator.allocate(npu_graph)

            # Generate ExecPlan
            builder = ExecPlanBuilder(base_addr=0x10000000)
            regcmd_gen = RegCmdGenerator(base_addr=0x10000000)
            plan = builder.build(npu_graph, regcmd_gen)

            # Execute on hardware
            hw_executor = HardwareExecutor()
            result = execute_plan_compat(plan, hw_executor, inputs={"A": A, "B": B})
            hw_executor.close()

            if not result.success:
                print(f"  {C_RED}✗{C_END} Execution failed: {result.error}")
                failed += 1
                continue

            # Verify output
            if result.output_data and "C" in result.output_data:
                compiler_output = result.output_data["C"]
                diff = np.abs(compiler_output - reference)
                max_diff = np.max(diff)

                if max_diff < 0.01:
                    print(f"  {C_GREEN}✓{C_END} PASS - Max diff: {max_diff:.6f}")
                    passed += 1
                else:
                    print(f"  {C_RED}✗{C_END} FAIL - Max diff: {max_diff:.6f}")
                    failed += 1
            else:
                print(f"  {C_RED}✗{C_END} No output data")
                failed += 1

        except Exception as e:
            print(f"  {C_RED}✗{C_END} ERROR: {e}")
            import traceback
            traceback.print_exc()
            failed += 1

        print()

    # Summary
    print(f"{C_CYAN}{'='*70}{C_END}")
    print(f"{C_CYAN}{C_BOLD}SUMMARY{C_END}")
    print(f"{C_CYAN}{'='*70}{C_END}\n")
    print(f"Total tests: {total_tests}")
    print(f"{C_GREEN}Passed: {passed}{C_END}")
    print(f"{C_RED}Failed: {failed}{C_END}")

    if failed == 0:
        print(f"\n{C_GREEN}✓{C_END} ALL TESTS PASSED!")
        return 0
    else:
        print(f"\n{C_RED}✗{C_END} SOME TESTS FAILED")
        return 1


if __name__ == "__main__":
    sys.exit(run_elementwise_sweep())
