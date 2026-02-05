#!/usr/bin/env python3
"""Test our compiler's matmul on REAL HARDWARE."""

import os
import sys
import numpy as np
import struct

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

from npu.runtime.device import Device, MEM_TASK
from npu.ir import Tensor, MatmulOp, Precision
from npu.npu import AbstractMatmulTask, TensorHandle, RegCmdGenerator, Allocator
from npu.hardware import pack_regcmds


def compile_matmul(M, K, N):
    """Compile a matmul operation using our compiler."""
    # Create matmul operation
    matmul_op = MatmulOp(
        name="test_matmul",
        A=Tensor(name="A", shape=(M, K), dtype="float16"),
        B=Tensor(name="B", shape=(K, N), dtype="float16"),
        C=Tensor(name="C", shape=(M, N), dtype="float16"),
        relu=False,
        precision=Precision.FP16,
    )

    # Lower to abstract task
    abstract_task = matmul_op.to_task({})

    # Create TensorHandles with size info
    size_a = M * K * 2  # FP16 = 2 bytes
    size_b = K * N * 2
    size_c = M * N * 2

    tensor_a = TensorHandle(name="A", shape=(M, K), dtype="float16", size_bytes=size_a)
    tensor_b = TensorHandle(name="B", shape=(K, N), dtype="float16", size_bytes=size_b)
    tensor_c = TensorHandle(name="C", shape=(M, N), dtype="float16", size_bytes=size_c)

    # Allocate addresses for tensors (required by RegCmdGenerator)
    abstract_task.inputs = [tensor_a, tensor_b]
    abstract_task.outputs = [tensor_c]

    allocator = Allocator(base_addr=0x10000000)
    allocator.allocate_task(abstract_task)

    # Generate RegCmds (generator handles addresses)
    gen = RegCmdGenerator(base_addr=0x10000000)
    hw_task = gen.generate_matmul(abstract_task, tensor_a, tensor_b, tensor_c)

    # Pack RegCmds
    regcmds_bytes = pack_regcmds(hw_task.regcmds)

    return regcmds_bytes, hw_task, gen


def main():
    print("=" * 70)
    print("OUR COMPILER ON REAL HARDWARE: MatMul (1x128x256)")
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

    # Step 2: Compile matmul with our compiler
    print("Step 2: Compile matmul with rknpu-compiler")
    try:
        regcmds_bytes, hw_task, gen = compile_matmul(M, K, N)
        print(f"  ✓ Generated {len(hw_task.regcmds)} RegCmds")
        print(f"  ✓ Packed into {len(regcmds_bytes)} bytes")
        print()
    except Exception as e:
        print(f"  ✗ Compilation failed: {e}")
        import traceback
        traceback.print_exc()
        return 1

    # Step 3: Open NPU device
    print("Step 3: Open NPU device")
    try:
        dev = Device()
        print(f"  ✓ Opened device (fd={dev.fd})")
        print()
    except Exception as e:
        print(f"  ✗ Failed to open device: {e}")
        return 1

    try:
        # Step 4: Allocate and prepare buffers
        print("Step 4: Allocate buffers")
        A_fp16 = A_f32.astype(np.float16)
        W_fp16 = W_f32.astype(np.float16)

        input_buf = dev.alloc(A_fp16.nbytes)
        weight_buf = dev.alloc(W_fp16.nbytes)
        output_buf = dev.alloc(M * N * 2)

        input_buf.as_np(dtype=np.float16, count=A_fp16.size)[:] = A_fp16.flatten()
        weight_buf.as_np(dtype=np.float16, count=W_fp16.size)[:] = W_fp16.flatten()

        dev.sync_to_device(input_buf)
        dev.sync_to_device(weight_buf)

        print(f"  ✓ Input:   0x{input_buf.dma_addr:x} ({input_buf.size} bytes)")
        print(f"  ✓ Weight:  0x{weight_buf.dma_addr:x} ({weight_buf.size} bytes)")
        print(f"  ✓ Output:  0x{output_buf.dma_addr:x} ({output_buf.size} bytes)")
        print()

        # Step 5: Patch RegCmds with actual addresses
        print("Step 5: Patch RegCmds with buffer addresses")

        regcmds = []
        for i in range(0, len(regcmds_bytes), 8):
            raw = struct.unpack('<Q', regcmds_bytes[i:i+8])[0]
            regcmds.append(raw)

        # Build address mapping from allocator addresses to actual DMA addresses
        addr_map = {
            tensor_a.dma_addr: input_buf.dma_addr,
            tensor_b.dma_addr: weight_buf.dma_addr,
            tensor_c.dma_addr: output_buf.dma_addr,
        }

        # Patch addresses - replace allocator addresses with actual DMA addresses
        patched_regcmds = []
        for raw in regcmds:
            block_id = (raw >> 48) & 0xFFFF
            value = (raw >> 16) & 0xFFFFFFFF
            offset = raw & 0xFFFF

            # Replace allocator addresses with actual DMA addresses
            if value in addr_map:
                value = addr_map[value] & 0xFFFFFFFF

            raw = (block_id << 48) | (value << 16) | offset
            patched_regcmds.append(raw)

        patched_bytes = struct.pack(f'<{len(patched_regcmds)}Q', *patched_regcmds)

        print(f"  ✓ Patched addresses in {len(patched_regcmds)} RegCmds")
        print()

        # Step 6: Submit to NPU
        print("Step 6: Submit to NPU")
        task_buf = dev.alloc(len(patched_bytes), flags=MEM_TASK)
        task_buf.as_np()[:] = np.frombuffer(patched_bytes, dtype=np.uint8)

        elapsed = dev.submit(task_buf, core_mask=0x1, num_tasks=1, task_start=0)
        print(f"  ✓ Completed in {elapsed}ms")
        print()

        # Step 7: Read results
        print("Step 7: Read results")
        dev.sync_from_device(output_buf)
        C_npu = output_buf.as_np(dtype=np.float16, count=M*N).reshape(M, N)

        print(f"  Output: shape={C_npu.shape} range=[{C_npu.min():.3f}, {C_npu.max():.3f}]")
        print()

        # Step 8: Compare with reference
        print("Step 8: Compare with numpy")
        diff = np.abs(C_npu - C_reference)
        max_diff = diff.max()
        rel_diff = max_diff / (np.abs(C_reference).max() + 1e-9)

        print(f"  Max diff: {max_diff:.6f}")
        print(f"  Rel diff: {rel_diff:.6f}")

        if rel_diff < 0.001:
            print("  ✓ SUCCESS!")
            print()
            print("=" * 70)
            print("OUR COMPILER WORKS ON REAL HARDWARE!")
            print("=" * 70)
            ret = 0
        else:
            print("  ✗ FAILED!")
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
