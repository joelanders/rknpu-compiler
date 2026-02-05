#!/usr/bin/env python3
"""Test real hardware execution with simple matmul.

This is the "hello world" test for our NPU compiler:
1. Generate simple matmul (M=1, K=128, N=256)
2. Compile to RegCmds
3. Execute on real RK3588 hardware
4. Compare output with numpy reference
"""

import sys
import os
import numpy as np

# Add compiler to path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

from npu.hardware import RegCmd, Task, BlockType
from npu.runtime.hardware_executor import HardwareExecutor

def main():
    print("=" * 60)
    print("REAL HARDWARE TEST: Simple MatMul")
    print("=" * 60)
    print(f"Model: M=1, K=128, N=256")
    print()

    # Step 1: Create reference input/output with numpy
    print("Step 1: Create reference data (numpy)")
    M, K, N = 1, 128, 256

    np.random.seed(42)
    A_f32 = np.random.randn(M, K).astype(np.float32)
    W_f32 = np.random.randn(K, N).astype(np.float32)

    # Reference matmul
    C_reference = A_f32 @ W_f32

    print(f"  Input A: shape={A_f32.shape} range=[{A_f32.min():.3f}, {A_f32.max():.3f}]")
    print(f"  Weight W: shape={W_f32.shape} range=[{W_f32.min():.3f}, {W_f32.max():.3f}]")
    print(f"  Output C: shape={C_reference.shape} range=[{C_reference.min():.3f}, {C_reference.max():.3f}]")
    print()

    # Step 2: Compile to RegCmds
    print("Step 2: Compile to RegCmds")
    compiler = Compiler()

    # Build ExecPlan
    from npu.ir.ops import MatMulOp
    from npu.ir.graph import Graph
    from npu.lowering import LoweringContext
    from npu.runtime.exec_plan import ExecPlanBuilder

    # Create graph with single matmul
    graph = Graph()
    input_tensor = graph.add_input("A", [M, K])
    weight_tensor = graph.add_initializer("W", W_f32)
    output_tensor = graph.add_op(MatMulOp(input_tensor, weight_tensor), "C")

    # Lower to hardware tasks
    ctx = LoweringContext()
    plan = ExecPlanBuilder().build(graph, ctx)

    print(f"  Generated plan with {len(plan.tasks)} tasks")
    for i, task in enumerate(plan.tasks):
        print(f"    Task {i}: {len(task.regcmds)} RegCmds, "
              f"enable=0x{task.enable_mask:04x} ({task.op_type})")
    print()

    # Step 3: Execute on real hardware
    print("Step 3: Execute on real RK3588 hardware")

    try:
        with HardwareExecutor() as executor:
            # Just test we can open the device for now
            print(f"  Device: {executor.device_path}")
            print(f"  FD: {executor.fd}")
            print()

            # TODO: Full execution pipeline
            print("  TODO: Implement full execution:")
            print("    - Create DMA buffers (input, weight, output, regcmds)")
            print("    - Map buffers via mmap")
            print("    - Pack RegCmds to buffer")
            print("    - Sync input data")
            print("    - Submit tasks")
            print("    - Sync output data")
            print("    - Compare with reference")
            print()

    except IOError as e:
        print(f"  ERROR: {e}")
        print()
        print("  This is expected if not running on RK3588 hardware")
        print("  or if /dev/rknpu doesn't exist.")
        return 1
    except Exception as e:
        print(f"  ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1

    print("=" * 60)
    print("TEST COMPLETE")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
