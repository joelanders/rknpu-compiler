#!/usr/bin/env python3
"""Test matmul on real NPU using rknpu-py's layout functions."""

import sys
import os
import numpy as np
import ctypes

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.expanduser('~/code/rknpu-py'))

from npu.ir import OpGraph, Tensor, MatmulOp, Precision
from npu.lowering import LoweringPass
from npu.npu import Allocator, RegCmdGenerator
from npu.runtime import ExecPlanBuilder
from npu.runtime.device import Device, MEM_TASK, RknpuTask
from rknpu.layout import feature_index
from rknpu.compute import pack_weights_fp16, _scatter_to_feature, _gather_from_feature


def main():
    print("=" * 70)
    print("REAL HARDWARE TEST: MatMul (1x128x256) - with rknpu-py layouts")
    print("=" * 70)
    print()

    M, K, N = 1, 128, 256

    # Step 1: Create reference data
    print("Step 1: Create reference data")
    np.random.seed(42)
    A_f32 = np.random.randn(M, K).astype(np.float32)
    W_f32 = np.random.randn(K, N).astype(np.float32)
    C_reference = A_f32 @ W_f32
    print(f"  Reference: shape={C_reference.shape}, range=[{C_reference.min():.3f}, {C_reference.max():.3f}]")
    print()

    # Step 2: Compile to RegCmds
    print("Step 2: Compile to RegCmds")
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

    lowering = LoweringPass(default_precision="float16")
    npu_graph = lowering.run(graph)

    allocator = Allocator(base_addr=0x10000000)
    allocator.allocate(npu_graph)

    builder = ExecPlanBuilder(base_addr=0x10000000)
    regcmd_gen = RegCmdGenerator(base_addr=0x10000000)
    plan = builder.build(npu_graph, regcmd_gen)

    print(f"  ✓ Generated {len(plan.tasks)} tasks, {len(plan.regcmd_buffer)} bytes")
    print()

    # Step 3: Open device
    print("Step 3: Open NPU device")
    dev = Device()
    print(f"  ✓ Opened (fd={dev.fd})")
    print()

    try:
        # Step 4: Allocate buffers
        print("Step 4: Allocate buffers")

        def align_up(val, align):
            return ((val + align - 1) // align) * align
        def pad_m(M):
            return M if M <= 1 else ((M + 3) // 4) * 4

        K_aligned = align_up(K, 32)
        Mp = pad_m(M)
        N_aligned = align_up(N, 16)

        input_size = Mp * K_aligned * 2  # FP16
        weight_size = K_aligned * N_aligned * 2  # FP16
        output_size = Mp * N_aligned * 4  # FP32 output
        regcmd_size = len(plan.regcmd_buffer)
        task_size = ctypes.sizeof(RknpuTask)

        input_buf = dev.alloc(input_size)
        weight_buf = dev.alloc(weight_size)
        output_buf = dev.alloc(output_size)
        regcmd_buf = dev.alloc(regcmd_size)
        task_buf = dev.alloc(task_size, flags=MEM_TASK)

        print(f"  Input:  0x{input_buf.dma_addr:x} ({input_buf.size} bytes)")
        print(f"  Weight: 0x{weight_buf.dma_addr:x} ({weight_buf.size} bytes)")
        print(f"  Output: 0x{output_buf.dma_addr:x} ({output_buf.size} bytes)")
        print(f"  RegCmd: 0x{regcmd_buf.dma_addr:x} ({regcmd_buf.size} bytes)")
        print()

        # Step 5: Scatter using rknpu-py's functions
        print("Step 5: Scatter data (using rknpu-py functions)")

        inp = input_buf.as_np(np.float16, count=Mp * K_aligned)
        A_fp16 = A_f32.astype(np.float16)
        W_fp16 = W_f32.astype(np.float16)

        C2_in = 8  # FP16 input
        _scatter_to_feature(inp, A_fp16.reshape(M, K), M, K, K_aligned, Mp, C2_in)

        # Weight layout - use rknpu-py's pack function
        pack_weights_fp16(weight_buf, W_fp16, K, N)

        dev.sync_to_device(input_buf)
        dev.sync_to_device(weight_buf)

        print(f"  ✓ Scattered input and weights")
        print()

        # Step 6: Patch RegCmds
        print("Step 6: Patch RegCmds with DMA addresses")

        addr_map = {}
        for name, tensor_info in plan.tensors.items():
            if tensor_info.dma_addr is not None:
                if name == "A":
                    addr_map[tensor_info.dma_addr] = input_buf.dma_addr
                    print(f"  Patching A: 0x{tensor_info.dma_addr:x} -> 0x{input_buf.dma_addr:x}")
                elif name == "B":
                    addr_map[tensor_info.dma_addr] = weight_buf.dma_addr
                    print(f"  Patching B: 0x{tensor_info.dma_addr:x} -> 0x{weight_buf.dma_addr:x}")
                elif name == "C":
                    addr_map[tensor_info.dma_addr] = output_buf.dma_addr
                    print(f"  Patching C: 0x{tensor_info.dma_addr:x} -> 0x{output_buf.dma_addr:x}")

        import struct
        regcmds = []

        # First, show what addresses are in the RegCmds BEFORE patching
        print("  Addresses in RegCmds BEFORE patching:")
        for i in range(0, len(plan.regcmd_buffer), 8):
            raw = struct.unpack('<Q', plan.regcmd_buffer[i:i+8])[0]
            offset = raw & 0xFFFF
            if offset in [0x1070, 0x1110, 0x4020]:
                value = (raw >> 16) & 0xFFFFFFFF
                block = (raw >> 48) & 0xFFFF
                print(f"    RegCmd[{i//8}] offset=0x{offset:04x} value=0x{value:08x}")

        print()

        # Now patch and show after
        for i in range(0, len(plan.regcmd_buffer), 8):
            raw = struct.unpack('<Q', plan.regcmd_buffer[i:i+8])[0]
            value = (raw >> 16) & 0xFFFFFFFF
            if value in addr_map:
                old_value = value
                new_value = addr_map[value]

                # CORRECTED: Clear the middle 32 bits (value field), then OR in new value
                # Format: [block_id(16) | value(32) | offset(16)]
                block_id = (raw >> 48) & 0xFFFF
                offset = raw & 0xFFFF
                raw = (block_id << 48) | ((new_value & 0xFFFFFFFF) << 16) | offset

                print(f"    Patched RegCmd[{i//8}]: 0x{old_value:08x} -> 0x{new_value:08x}")
            regcmds.append(raw)

        # Verify the DMA addresses are in the right RegCmds
        print("  Checking DMA addresses in patched RegCmds:")
        critical_offsets = {0x1070: 'input', 0x1110: 'weight', 0x4020: 'output'}
        for i, raw in enumerate(regcmds):
            offset = raw & 0xFFFF
            if offset in critical_offsets:
                value = (raw >> 16) & 0xFFFFFFFF
                print(f"    RegCmd[{i}] offset=0x{offset:04x} value=0x{value:08x} <- {critical_offsets[offset]}")

        regcmd_array = regcmd_buf.as_np(np.uint64, count=len(regcmds))
        regcmd_array[:] = regcmds

        dev.sync_to_device(regcmd_buf)

        print(f"  ✓ Patched {len(regcmds)} RegCmds")
        print()

        # Step 7: Fill task struct
        print("Step 7: Fill task struct")

        task = RknpuTask()
        task.enable_mask = 0x000D
        task.int_mask = 0x0300
        task.int_clear = 0x1FFFF
        task.regcfg_amount = 108
        task.regcmd_addr = regcmd_buf.dma_addr

        task_buf.write_bytes(bytes(task))
        dev.sync_to_device(task_buf)

        print(f"  ✓ Task: regcmd_addr=0x{task.regcmd_addr:x}")
        print()

        # Step 8: Submit
        print("Step 8: Submit to NPU")

        # Zero output buffer BEFORE syncing
        output_buf.zero()
        dev.sync_to_device(output_buf)

        elapsed = dev.submit(task_buf, core_mask=0x1, num_tasks=1, task_start=0)
        print(f"  ✓ Completed in {elapsed}ms")
        print()

        # Step 9: Gather results
        print("Step 9: Gather and verify results")

        dev.sync_from_device(output_buf)
        out = output_buf.as_np(np.float32, count=Mp * N_aligned)

        print(f"  Raw output (first 20): {out[:20]}")

        # Gather from feature layout
        C2_out = 4  # FP32 output
        C_npu = _gather_from_feature(out, M, N, N_aligned, Mp, C2_out)

        # Debug: print first 10 values
        print(f"  First 10 values:")
        for i in range(10):
            print(f"    [{i}] ref={C_reference[0,i]:8.3f}  npu={C_npu[0,i]:8.3f}  diff={abs(C_npu[0,i] - C_reference[0,i]):8.3f}")

        diff = np.abs(C_npu - C_reference)
        max_diff = diff.max()
        rel_diff = max_diff / (np.abs(C_reference).max() + 1e-9)

        print(f"  Output:   range=[{C_npu.min():.3f}, {C_npu.max():.3f}]")
        print(f"  Reference: range=[{C_reference.min():.3f}, {C_reference.max():.3f}]")
        print(f"  Max diff: {max_diff:.6f}")
        print(f"  Rel diff: {rel_diff:.6f}")

        if rel_diff < 0.01:
            print()
            print("=" * 70)
            print("✓ SUCCESS! REAL HARDWARE TEST PASSED!")
            print("=" * 70)
            ret = 0
        else:
            print()
            print("✗ FAILED")
            ret = 1

        # Cleanup
        dev.free(input_buf)
        dev.free(weight_buf)
        dev.free(output_buf)
        dev.free(regcmd_buf)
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
