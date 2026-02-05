#!/usr/bin/env python3
"""Simple test: Run matmul on real NPU hardware."""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

from npu.ir import OpGraph, Tensor, MatmulOp, Precision
from npu.lowering import LoweringPass
from npu.npu import Allocator, RegCmdGenerator
from npu.runtime import ExecPlanBuilder
from npu.runtime.device import Device, MEM_TASK
from npu.runtime.regcmd_convert import convert_regcmd_to_hw_format
import struct


def main():
    print("=" * 70)
    print("REAL HARDWARE TEST: Simple MatMul (1x128x256)")
    print("=" * 70)
    print()

    M, K, N = 1, 128, 256

    # Step 1: Create reference data
    print("Step 1: Create reference data (numpy)")
    np.random.seed(42)
    A_f32 = np.random.randn(M, K).astype(np.float32)
    W_f32 = np.random.randn(K, N).astype(np.float32)
    C_reference = A_f32 @ W_f32

    print(f"  Input A:  shape={A_f32.shape}")
    print(f"  Weight W: shape={W_f32.shape}")
    print(f"  Output C: shape={C_reference.shape}")
    print()

    # Step 2: Build graph
    print("Step 2: Build graph")
    graph = OpGraph()
    A_t = Tensor(name="A", shape=(M, K), dtype="float16")
    B_t = Tensor(name="B", shape=(K, N), dtype="float16")
    C_t = Tensor(name="C", shape=(M, N), dtype="float16")

    graph.add_tensor(A_t)
    graph.add_tensor(B_t)
    graph.add_tensor(C_t)

    op = MatmulOp(name="test_matmul", A=A_t, B=B_t, C=C_t, precision=Precision.FP16, relu=False)
    graph.add_op(op)
    graph.set_inputs(["A", "B"])
    graph.set_outputs(["C"])
    print(f"  ✓ Graph built with 1 matmul op")
    print()

    # Step 3: Lower to NpuGraph
    print("Step 3: Lower to NpuGraph")
    lowering = LoweringPass(default_precision="float16")
    npu_graph = lowering.run(graph)
    print(f"  ✓ Lowered to {len(npu_graph.tasks)} tasks")
    print()

    # Step 4: Allocate buffers
    print("Step 4: Allocate buffers")
    allocator = Allocator(base_addr=0x10000000)
    total_size = allocator.allocate(npu_graph)
    print(f"  ✓ Allocated {total_size} bytes")
    print()

    # Step 5: Generate RegCmds
    print("Step 5: Generate RegCmds")
    builder = ExecPlanBuilder(base_addr=0x10000000)
    regcmd_gen = RegCmdGenerator(base_addr=0x10000000)
    plan = builder.build(npu_graph, regcmd_gen)

    print(f"  ✓ Generated {len(plan.tasks)} tasks")
    for i, task in enumerate(plan.tasks):
        print(f"    Task {i}: {len(task.regcmds)} RegCmds")

    # Convert to hardware format
    hw_regcmds = convert_regcmd_to_hw_format(plan.regcmd_buffer)
    print(f"  ✓ Converted to hardware format: {len(hw_regcmds)} bytes")
    print()

    # Step 6: Open NPU device
    print("Step 6: Open NPU device")
    try:
        dev = Device()
        print(f"  ✓ Opened device (fd={dev.fd})")
        print()
    except Exception as e:
        print(f"  ✗ Failed to open device: {e}")
        print()
        print("  This is expected if not running on RK3588 hardware")
        return 1

    try:
        # Step 7: Allocate DMA buffers
        print("Step 7: Allocate DMA buffers")
        A_fp16 = A_f32.astype(np.float16)
        W_fp16 = W_f32.astype(np.float16)

        input_buf = dev.alloc(A_fp16.nbytes)
        weight_buf = dev.alloc(W_fp16.nbytes)
        output_buf = dev.alloc(M * N * 4)  # FP32 output

        input_buf.as_np(dtype=np.float16, count=A_fp16.size)[:] = A_fp16.flatten()
        weight_buf.as_np(dtype=np.float16, count=W_fp16.size)[:] = W_fp16.flatten()

        dev.sync_to_device(input_buf)
        dev.sync_to_device(weight_buf)

        print(f"  ✓ Input:  0x{input_buf.dma_addr:x} ({input_buf.size} bytes)")
        print(f"  ✓ Weight: 0x{weight_buf.dma_addr:x} ({weight_buf.size} bytes)")
        print(f"  ✓ Output: 0x{output_buf.dma_addr:x} ({output_buf.size} bytes)")
        print()

        # Step 8: Patch RegCmds with actual addresses
        print("Step 8: Patch RegCmds with buffer addresses")

        # Get allocator addresses from tensor infos
        tensor_addrs = {}
        for name, tensor_info in plan.tensors.items():
            if tensor_info.dma_addr is not None:
                tensor_addrs[tensor_info.dma_addr] = None  # Will map to actual DMA addr

        # Map allocator addresses to actual DMA addresses
        if "A" in plan.tensors and plan.tensors["A"].dma_addr in tensor_addrs:
            tensor_addrs[plan.tensors["A"].dma_addr] = input_buf.dma_addr
        if "B" in plan.tensors and plan.tensors["B"].dma_addr in tensor_addrs:
            tensor_addrs[plan.tensors["B"].dma_addr] = weight_buf.dma_addr
        if "C" in plan.tensors and plan.tensors["C"].dma_addr in tensor_addrs:
            tensor_addrs[plan.tensors["C"].dma_addr] = output_buf.dma_addr

        # Unpack hardware-format RegCmds
        regcmds = []
        for i in range(0, len(hw_regcmds), 8):
            reg_flags, value = struct.unpack('<II', hw_regcmds[i:i+8])
            regcmds.append((reg_flags, value))

        # Patch addresses in value field
        patched_regcmds = []
        for reg_flags, value in regcmds:
            # Replace allocator addresses with actual DMA addresses
            if value in tensor_addrs and tensor_addrs[value] is not None:
                value = tensor_addrs[value] & 0xFFFFFFFF

            patched_regcmds.append(struct.pack('<II', reg_flags, value))

        patched_bytes = b''.join(patched_regcmds)

        print(f"  ✓ Patched addresses in {len(regcmds)} RegCmds")
        print()

        # Step 9: Submit to NPU
        print("Step 9: Submit to NPU")
        task_buf = dev.alloc(len(patched_bytes), flags=MEM_TASK)
        task_buf.as_np()[:] = np.frombuffer(patched_bytes, dtype=np.uint8)

        elapsed = dev.submit(task_buf, core_mask=0x1, num_tasks=1, task_start=0)
        print(f"  ✓ Completed in {elapsed}ms")
        print()

        # Step 10: Read results
        print("Step 10: Read results")
        dev.sync_from_device(output_buf)
        C_npu = output_buf.as_np(dtype=np.float32, count=M*N).reshape(M, N)

        print(f"  Output: shape={C_npu.shape} range=[{C_npu.min():.3f}, {C_npu.max():.3f}]")
        print()

        # Step 11: Compare with reference
        print("Step 11: Compare with numpy")
        diff = np.abs(C_npu - C_reference)
        max_diff = diff.max()
        rel_diff = max_diff / (np.abs(C_reference).max() + 1e-9)

        print(f"  Max diff: {max_diff:.6f}")
        print(f"  Rel diff: {rel_diff:.6f}")

        if rel_diff < 0.01:
            print("  ✓ SUCCESS!")
            print()
            print("=" * 70)
            print("REAL HARDWARE TEST PASSED!")
            print("=" * 70)
            ret = 0
        else:
            print("  ✗ FAILED: Output doesn't match reference")
            ret = 1

        # Cleanup
        dev.free(input_buf)
        dev.free(weight_buf)
        dev.free(output_buf)
        dev.free(task_buf)

        return ret

    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1
    finally:
        dev.close()


if __name__ == "__main__":
    sys.exit(main())
