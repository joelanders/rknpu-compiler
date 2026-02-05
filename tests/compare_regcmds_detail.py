#!/usr/bin/env python3
"""Compare RegCmds between rknpu-py and rknpu-compiler."""

import os
import sys
sys.path.insert(0, os.path.expanduser('~/code/rknpu-py'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))


def run_comparison():
    """Run RegCmd comparison."""
    from rknpu import Device, elementwise_add_f32
    from rknpu.regcmd import gen_elementwise
    import numpy as np
    import struct

    # Generate RegCmds using rknpu-py
    H, C = 8, 8
    H_aligned = ((H + 7) // 8) * 8

    # Mock DMA addresses
    src_a_addr = 0x10000000
    src_b_addr = 0x10000080
    dst_addr = 0x10000100

    ops_rknpupy = [0] * 73
    gen_elementwise(ops_rknpupy, H_aligned, C, src_a_addr, src_b_addr, dst_addr)

    print('rknpu-py RegCmds (first 20):')
    for i in range(20):
        print(f'  [{i:2d}] 0x{ops_rknpupy[i]:016x}')

    print('\nGenerating with rknpu-compiler...')

    from npu.ir import Tensor, ElementwiseOp, OpGraph
    from npu.lowering import LoweringPass
    from npu.npu import Allocator, RegCmdGenerator
    from npu.runtime import ExecPlanBuilder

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

    ops_compiler = list(struct.unpack('<' + 'Q' * (len(plan.regcmd_buffer) // 8), plan.regcmd_buffer))

    print('rknpu-compiler RegCmds (first 20):')
    for i in range(20):
        print(f'  [{i:2d}] 0x{ops_compiler[i]:016x}')

    print('\nDifferences:')
    diffs = 0
    for i in range(73):
        if ops_rknpupy[i] != ops_compiler[i]:
            diffs += 1
            print(f'  [{i:2d}] rknpu-py: 0x{ops_rknpupy[i]:016x}  compiler: 0x{ops_compiler[i]:016x}')

    if diffs == 0:
        print('  No differences! RegCmds match perfectly.')
    else:
        print(f'  Total differences: {diffs}')


if __name__ == "__main__":
    run_comparison()
