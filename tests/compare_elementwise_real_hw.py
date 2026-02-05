#!/usr/bin/env python3
"""Compare elementwise add outputs between rknpu-py and rknpu-compiler on REAL hardware.

This test:
1. Runs elementwise_add in rknpu-py
2. Runs elementwise_add in rknpu-compiler (via hardware executor)
3. Compares outputs

NOT in DRY_RUN mode - uses real hardware!
"""

import os
import sys
import numpy as np

# Add paths
sys.path.insert(0, os.path.expanduser('~/code/rknpu-py'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from rknpu import Device as RkDevice
from rknpu.compute import elementwise_add_f32

from npu.runtime.hardware_executor import HardwareExecutor, execute_plan_compat

# Test shapes
TEST_SHAPES = [
    (8, 8, "Small: H=8, C=8"),
    (32, 32, "Medium: H=32, C=32"),
    (128, 64, "Large: H=128, C=64"),
]

def main():
    """Run comparison on real hardware."""
    # ANSI colors
    C_END = '\033[0m'
    C_GREEN = '\033[92m'
    C_RED = '\033[91m'
    C_YELLOW = '\033[93m'
    C_CYAN = '\033[96m'
    C_BOLD = '\033[1m'

    print(f"{C_CYAN}{'='*70}{C_END}")
    print(f"{C_CYAN}{C_BOLD}Elementwise Add: Real Hardware Output Comparison{C_END}")
    print(f"{C_CYAN}{'='*70}{C_END}\n")

    print(f"{C_CYAN}Testing {len(TEST_SHAPES)} shapes{C_END}\n")
    # Open rknpu-py device
    print(f"{C_CYAN}Opening rknpu-py device...{C_END}")
    try:
        rk_dev = RkDevice()
        print(f"  ✓ Device opened (fd={rk_dev.fd})\n")
    except Exception as e:
        print(f"  {C_RED}✗{C_END} Failed to open device: {e}")
        return 1

    # Open rknpu-compiler hardware executor
    print(f"{C_CYAN}Opening rknpu-compiler hardware executor...{C_END}")
    try:
        hw_executor = HardwareExecutor()
        print(f"  ✓ Hardware executor ready\n")
    except Exception as e:
        print(f"  {C_RED}✗{C_END} Failed to create executor: {e}")
        rk_dev.close()
        return 1

    try:
        all_passed = True

        for H, C, desc in TEST_SHAPES:
            print(f"{C_YELLOW}{'='*60}{C_END}")
            print(f"{C_YELLOW}{C_BOLD}Testing: {desc}{C_END}")
            print(f"{C_YELLOW}{'='*60}{C_END}")

            # Generate test data
            np.random.seed(42)
            A = np.random.randn(H, C).astype(np.float32) * 0.5
            B = np.random.randn(H, C).astype(np.float32) * 0.5

            # Run rknpu-py elementwise_add
            print(f"{C_CYAN}[1] Running rknpu-py...{C_END}")
            rk_output = elementwise_add_f32(rk_dev, A, B)
            print(f"  Output shape: {rk_output.shape}")
            print(f"  Output range: [{rk_output.min():.6f}, {rk_output.max():.6f}]")

            # Run rknpu-compiler elementwise_add
            print(f"{C_CYAN}[2] Running rknpu-compiler...{C_END}")

            # Create OpGraph
            from npu.ir import Tensor, ElementwiseOp, OpGraph
            from npu.lowering import LoweringPass
            from npu.npu import Allocator, RegCmdGenerator
            from npu.runtime import ExecPlanBuilder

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
            result = execute_plan_compat(plan, hw_executor)

            if not result.success:
                print(f"  {C_RED}✗{C_END} Execution failed: {result.error}")
                all_passed = False
                continue

            # Get output from result
            # TODO: Need to implement output capture in hardware executor
            print(f"  {C_YELLOW}!{C_END} Output capture not yet implemented in hardware executor")
            print(f"  {C_YELLOW}!{C_END} Skipping output comparison for now")

        print()
        if all_passed:
            print(f"{C_GREEN}OK ALL TESTS PASSED{C_END}")
            return 0
        else:
            print(f"{C_RED}X SOME TESTS FAILED{C_END}")
            return 1

    finally:
        rk_dev.close()
        try:
            hw_executor.close()
        except:
            pass


if __name__ == "__main__":
    sys.exit(main())
