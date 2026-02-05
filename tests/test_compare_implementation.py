#!/usr/bin/env python3
"""Direct comparison test: rknpu-py vs rknpu-compiler."""

import os
import sys
sys.path.insert(0, os.path.expanduser('~/code/rknpu-py'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))


def run_comparison():
    """Run the comparison test."""
    from rknpu import Device as RkDevice
    from rknpu.compute import elementwise_add_f32
    from rknpu.regcmd import gen_elementwise
    import numpy as np

    # Use same seed for both
    np.random.seed(42)
    A = np.random.randn(8, 8).astype(np.float32) * 0.5
    B = np.random.randn(8, 8).astype(np.float32) * 0.5

    print("=== Test Data ===")
    print(f"A shape: {A.shape}, B shape: {B.shape}")
    print(f"A range: [{A.min():.6f}, {A.max():.6f}]")
    print(f"B range: [{B.min():.6f}, {B.max():.6f}]")

    # Run rknpu-py
    print("\n=== Running rknpu-py ===")
    rk_dev = RkDevice()
    rk_result = elementwise_add_f32(rk_dev, A, B)
    rk_dev.close()

    print(f"Result shape: {rk_result.shape}")
    print(f"Result range: [{rk_result.min():.6f}, {rk_result.max():.6f}]")

    # Run rknpu-compiler (without hardware execution, just RegCmd generation)
    print("\n=== Generating RegCmds with rknpu-compiler ===")

    from npu.ir import Tensor, ElementwiseOp, OpGraph
    from npu.lowering import LoweringPass
    from npu.npu import Allocator, RegCmdGenerator
    from npu.runtime import ExecPlanBuilder
    import struct

    H, C = 8, 8
    H_aligned = ((H + 7) // 8) * 8

    graph = OpGraph()
    A_t = Tensor(name='A', shape=(H, C), dtype='float16')
    B_t = Tensor(name='B', shape=(H, C), dtype='float16')
    C_t = Tensor(name='C', shape=(H, C), dtype='float16')
    graph.add_tensor(A_t)
    graph.add_tensor(B_t)
    graph.add_tensor(C_t)
    op = ElementwiseOp(name='elementwise_add', op_type='Add', inputs=[A_t, B_t], output=C_t)
    graph.add_op(op)
    graph.set_inputs(['A', 'B'])
    graph.set_outputs(['C'])
    graph.validate()

    lowering = LoweringPass(default_precision='float16')
    npu_graph = lowering.run(graph)
    allocator = Allocator(base_addr=0x10000000)
    allocator.allocate(npu_graph)

    builder = ExecPlanBuilder(base_addr=0x10000000)
    regcmd_gen = RegCmdGenerator(base_addr=0x10000000)
    plan = builder.build(npu_graph, regcmd_gen)

    # Compare RegCmds
    src_a_addr = 0x10000000
    src_b_addr = 0x10000080
    dst_addr = 0x10000100

    ops_rknpupy = [0] * 73
    gen_elementwise(ops_rknpupy, H_aligned, C, src_a_addr, src_b_addr, dst_addr)

    ops_compiler = list(struct.unpack('<' + 'Q' * (len(plan.regcmd_buffer) // 8), plan.regcmd_buffer))

    print(f"RegCmds match: {ops_rknpupy == ops_compiler}")

    if ops_rknpupy != ops_compiler:
        print("\nDifferences:")
        for i in range(73):
            if ops_rknpupy[i] != ops_compiler[i]:
                print(f"  [{i:2d}] rknpu-py: 0x{ops_rknpupy[i]:016x}  compiler: 0x{ops_compiler[i]:016x}")

    # Print task struct details
    task = plan.tasks[0]
    print(f"\n=== Task Details ===")
    print(f"op_type: {task.op_type}")
    print(f"enable_mask: 0x{task.enable_mask:04x}")
    print(f"int_mask: 0x{task.int_mask:04x}")
    print(f"int_clear: 0x{task.int_clear:04x}")
    print(f"regcmd_count: {task.regcmd_count}")

    # Expected values from rknpu-py
    from rknpu.regcmd import TASK_EW_ENABLE_MASK, TASK_EW_INT_MASK, TASK_EW_INT_CLEAR
    print(f"\nExpected (from rknpu-py):")
    print(f"enable_mask: 0x{TASK_EW_ENABLE_MASK:04x}")
    print(f"int_mask: 0x{TASK_EW_INT_MASK:04x}")
    print(f"int_clear: 0x{TASK_EW_INT_CLEAR:04x}")
    print(f"regcmd_count: 73")

    # Check match
    print(f"\nTask masks match: {task.enable_mask == TASK_EW_ENABLE_MASK and task.int_mask == TASK_EW_INT_MASK and task.int_clear == TASK_EW_INT_CLEAR}")


if __name__ == "__main__":
    run_comparison()
