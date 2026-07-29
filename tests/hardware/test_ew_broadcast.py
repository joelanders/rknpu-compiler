#!/usr/bin/env python3
"""Probe 1: Test surf_stride=0 EW broadcast.

Test if setting DPU_RDMA_EW_SURF_STRIDE=0 broadcasts source B group 0
across all groups, enabling zero-cost broadcast for LayerNorm steps.

Approach:
  - Build A[M, C] + B[M, 16] where B is physically [2, Mp, 8] (1 group)
  - Submit via EW Add with standard surf_stride for A, surf_stride=0 for B
  - Compare output against NumPy broadcast reference

If this works: Use for broadcast steps 2, 7, 8, 9 of LayerNorm.
If it fails: Use physical tiling fallback (NEON memcpy).

Usage:
    python3 tests/hardware/test_ew_broadcast.py
"""
import sys
import numpy as np
import pytest

from npu.backend.alignment import align_up, pad_m
from npu.backend.regcmd_gen import (
    RegCmdGenerator, _numpy_to_regcmds, _make_task, npuop,
    OP_REG_DPU, OP_REG_DPU_RDMA, OP_NONE,
    REGCMD_COUNT_EW, TASK_EW_ENABLE_MASK,
)
from npu.backend._dpu_regcfg import (
    _EW_OP_TABLE, _LUT_REGS, _write_pc_tail,
    DPU_S_POINTER, DPU_RDMA_S_POINTER,
    DPU_FEATURE_MODE_CFG, DPU_DATA_FORMAT, DPU_OFFSET_PEND,
    DPU_DST_BASE_ADD, DPU_DST_SURF_STRIDE,
    DPU_DATA_CUBE_WIDTH, DPU_DATA_CUBE_HEIGHT, DPU_DATA_CUBE_NOTCH,
    DPU_DATA_CUBE_CHANNEL,
    DPU_BS_CFG, DPU_BS_ALU_CFG, DPU_BS_MUL_CFG, DPU_BS_RELUX_CMP,
    DPU_BS_OW_CFG, DPU_BS_OW_OP,
    DPU_WDMA_SIZE_0, DPU_WDMA_SIZE_1,
    DPU_BN_CFG, DPU_BN_ALU_CFG, DPU_BN_MUL_CFG, DPU_BN_RELUX_CMP,
    DPU_EW_CFG, DPU_EW_CVT_OFFSET, DPU_EW_CVT_SCALE, DPU_EW_RELUX_CMP,
    DPU_OUT_CVT_OFFSET, DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SHIFT,
    DPU_EW_OP_VALUE_0, DPU_EW_OP_VALUE_7,
    DPU_SURFACE_ADD, DPU_40C4,
    DPU_RDMA_500C, DPU_RDMA_5010, DPU_RDMA_5014,
    DPU_RDMA_SRC_A_ADDR, DPU_RDMA_501C, DPU_RDMA_5020,
    DPU_RDMA_5028, DPU_RDMA_502C, DPU_RDMA_5034,
    DPU_RDMA_EW_SRC_ADDR, DPU_RDMA_EW_SURF_STRIDE,
    DPU_RDMA_LINE_STRIDE, DPU_RDMA_SURF_STRIDE,
    DPU_RDMA_504C, DPU_RDMA_5064, DPU_RDMA_BURST_CFG, DPU_RDMA_506C,
)
from npu.runtime.device import Device
from npu.hardware import RegCmd, Task, BlockType, pack_regcmds, PC_REGISTER_AMOUNTS, PC_OPERATION_ENABLE, PC_BASE_ADDRESS

from npu.runtime.npu_transpose import scatter_feature_neon, gather_conv_output_neon


def gen_ew_broadcast(ops, op, cube_w, cube_h, cube_c,
                     src_a_dma, src_b_dma, dst_dma,
                     surf_stride, ew_surf_stride_b=0):
    """Generate EW op with different surf_stride for source B (broadcast).

    Same as gen_ew_op but DPU_RDMA_EW_SURF_STRIDE is set to ew_surf_stride_b
    instead of surf_stride. When ew_surf_stride_b=0, the DPU_RDMA should
    re-read group 0 of source B for every channel group.
    """
    cfg = _EW_OP_TABLE[op]
    i = 0

    ops[i] = npuop(OP_REG_DPU, 0x0E, DPU_S_POINTER); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0x0E, DPU_RDMA_S_POINTER); i += 1
    ops[i] = npuop(OP_REG_DPU, cfg['feature_mode_cfg'], DPU_FEATURE_MODE_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, cfg['data_format'], DPU_DATA_FORMAT); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_OFFSET_PEND); i += 1
    ops[i] = npuop(OP_REG_DPU, dst_dma & 0xFFFFFFFF, DPU_DST_BASE_ADD); i += 1
    ops[i] = npuop(OP_REG_DPU, surf_stride & 0xFFFFFFFF, DPU_DST_SURF_STRIDE); i += 1
    ops[i] = npuop(OP_REG_DPU, cube_w & 0x1FFF, DPU_DATA_CUBE_WIDTH); i += 1
    ops[i] = npuop(OP_REG_DPU, cube_h & 0x1FFF, DPU_DATA_CUBE_HEIGHT); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_DATA_CUBE_NOTCH); i += 1
    cube_channel = ((cube_c & 0x1FFF) << 16) | (cube_c & 0x1FFF)
    ops[i] = npuop(OP_REG_DPU, cube_channel, DPU_DATA_CUBE_CHANNEL); i += 1
    ops[i] = npuop(OP_REG_DPU, 0x53, DPU_BS_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BS_ALU_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BS_MUL_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BS_RELUX_CMP); i += 1
    ops[i] = npuop(OP_REG_DPU, 0x02, DPU_BS_OW_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BS_OW_OP); i += 1
    ops[i] = npuop(OP_REG_DPU, cube_c & 0xFFFF, DPU_WDMA_SIZE_0); i += 1
    wdma_1 = ((cube_h & 0x1FFF) << 16) | (cube_w & 0x1FFF)
    ops[i] = npuop(OP_REG_DPU, wdma_1, DPU_WDMA_SIZE_1); i += 1
    ops[i] = npuop(OP_REG_DPU, 0x53, DPU_BN_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BN_ALU_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BN_MUL_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_BN_RELUX_CMP); i += 1
    ops[i] = npuop(OP_REG_DPU, cfg['ew_cfg'], DPU_EW_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_EW_CVT_OFFSET); i += 1
    ops[i] = npuop(OP_REG_DPU, 1, DPU_EW_CVT_SCALE); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_EW_RELUX_CMP); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_OUT_CVT_OFFSET); i += 1
    ops[i] = npuop(OP_REG_DPU, cfg['out_cvt_scale'], DPU_OUT_CVT_SCALE); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_OUT_CVT_SHIFT); i += 1
    for reg in range(DPU_EW_OP_VALUE_0, DPU_EW_OP_VALUE_7 + 4, 4):
        ops[i] = npuop(OP_REG_DPU, 0, reg); i += 1
    ops[i] = npuop(OP_REG_DPU, surf_stride & 0xFFFFFFFF, DPU_SURFACE_ADD); i += 1
    ops[i] = npuop(OP_REG_DPU, 0, DPU_40C4); i += 1
    for reg in _LUT_REGS:
        ops[i] = npuop(OP_REG_DPU, 0, reg); i += 1

    # DPU_RDMA — same as gen_ew_op except EW_SURF_STRIDE
    ops[i] = npuop(OP_REG_DPU_RDMA, cube_w & 0x1FFF, DPU_RDMA_500C); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, cube_h & 0x1FFF, DPU_RDMA_5010); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, cube_c & 0x1FFF, DPU_RDMA_5014); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, src_a_dma & 0xFFFFFFFF, DPU_RDMA_SRC_A_ADDR); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_501C); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_5020); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_5028); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_502C); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, cfg['rdma_5034'], DPU_RDMA_5034); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, src_b_dma & 0xFFFFFFFF, DPU_RDMA_EW_SRC_ADDR); i += 1

    # KEY DIFFERENCE: set ew_surf_stride_b instead of surf_stride
    ops[i] = npuop(OP_REG_DPU_RDMA, ew_surf_stride_b & 0xFFFFFFFF, DPU_RDMA_EW_SURF_STRIDE); i += 1

    ops[i] = npuop(OP_REG_DPU_RDMA, 0x17849, DPU_RDMA_LINE_STRIDE); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_SURF_STRIDE); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_504C); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_5064); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0x01010101, DPU_RDMA_BURST_CFG); i += 1
    ops[i] = npuop(OP_REG_DPU_RDMA, 0, DPU_RDMA_506C); i += 1
    ops[i] = npuop(OP_NONE, 0, 0); i += 1

    _write_pc_tail(ops, i, TASK_EW_ENABLE_MASK)
    i += 4
    assert i == REGCMD_COUNT_EW, f"Expected {REGCMD_COUNT_EW}, wrote {i}"


def scatter_feature(data_fp16, M, K, K_al, Mp):
    """Scatter [M, K] FP16 data into NPU [G, Mp, 8] layout."""
    G = K_al // 8
    return scatter_feature_neon(data_fp16, M, K, G, Mp)


def gather_feature(npu_data, M, N, N_al, Mp):
    """Gather NPU [G, Mp, 8] layout back to [M, N]."""
    G = N_al // 8
    return gather_conv_output_neon(npu_data, G, M, N, Mp)


MAX_ERR_TOL = 0.1


def _run_ew_broadcast(M=16, C=128):
    """Test EW Add with surf_stride=0 for source B broadcast.

    A has shape [M, C] (multiple channel groups), B has shape [M, 16] (2 groups).
    We want: output[m, c] = A[m, c] + B[m, c % 16]
    With surf_stride=0 for B, the DPU_RDMA should re-read B's group 0 for every
    channel group of A.
    """
    print(f"=== Probe 1: EW Broadcast (M={M}, C={C}) ===")

    C_al = align_up(C, 16)
    Mp = pad_m(M)
    G_a = C_al // 8  # channel groups for A
    surf_stride = Mp * 8 * 2  # standard surf_stride

    # B: only 16 channels = 2 groups
    B_C = 16
    B_C_al = 16
    B_G = B_C_al // 8  # = 2

    print(f"  A: [{M}, {C}], C_aligned={C_al}, G_a={G_a}, Mp={Mp}")
    print(f"  B: [{M}, {B_C}], B_G={B_G}")
    print(f"  surf_stride={surf_stride}, ew_surf_stride_b=0")

    # Create test data
    np.random.seed(42)
    A = np.random.randn(M, C).astype(np.float16)
    B = np.random.randn(M, B_C).astype(np.float16)

    # Expected: broadcast B across all channel groups
    B_broadcast = np.tile(B, (1, C // B_C + 1))[:, :C]
    expected = (A.astype(np.float32) + B_broadcast.astype(np.float32)).astype(np.float32)

    # Scatter to NPU layout
    A_npu = scatter_feature(A, M, C, C_al, Mp)
    B_npu = scatter_feature(B, M, B_C, B_C_al, Mp)

    # Allocate device buffers
    dev = Device()
    a_size = C_al * Mp * 2
    b_size = B_C_al * Mp * 2
    out_size = C_al * Mp * 2

    a_buf = dev.alloc(a_size)
    b_buf = dev.alloc(b_size)
    out_buf = dev.alloc(out_size)

    # Write data
    a_np = a_buf.as_np(np.float16, count=C_al * Mp)
    np.copyto(a_np[:A_npu.size], A_npu)
    b_np = b_buf.as_np(np.float16, count=B_C_al * Mp)
    np.copyto(b_np[:B_npu.size], B_npu)

    # Zero output
    out_np = out_buf.as_np(np.float16, count=C_al * Mp)
    out_np[:] = 0

    dev.sync_to_device(a_buf)
    dev.sync_to_device(b_buf)
    dev.sync_to_device(out_buf)

    # Generate broadcast EW regcmds
    cube_w = 0
    cube_h = Mp - 1
    cube_c = C_al - 1

    ops = np.zeros(REGCMD_COUNT_EW, dtype=np.uint64)
    gen_ew_broadcast(ops, 'add', cube_w, cube_h, cube_c,
                     a_buf.dma_addr, b_buf.dma_addr, out_buf.dma_addr,
                     surf_stride, ew_surf_stride_b=0)

    regcmds = _numpy_to_regcmds(ops, REGCMD_COUNT_EW)
    task = Task(
        regcmds=regcmds,
        enable_mask=TASK_EW_ENABLE_MASK,
        int_mask=0x001C,
        int_clear=0x001C,
    )

    # Build regcmd buffer
    regcmd_bytes = pack_regcmds(regcmds)
    regcmd_buf = dev.alloc(len(regcmd_bytes))
    regcmd_buf._mmap[:len(regcmd_bytes)] = regcmd_bytes
    dev.sync_to_device(regcmd_buf)

    # Build task struct
    import ctypes
    from npu.runtime.device import RknpuTask, MEM_TASK
    task_buf = dev.alloc(ctypes.sizeof(RknpuTask), flags=MEM_TASK)
    ts = RknpuTask()
    ts.flags = 0
    ts.op_idx = 0
    ts.enable_mask = task.enable_mask
    ts.int_mask = task.int_mask
    ts.int_clear = task.int_clear
    ts.int_status = 0
    ts.regcfg_amount = len(regcmds) - 4
    ts.regcmd_addr = regcmd_buf.dma_addr
    task_buf.write_bytes(bytes(ts), offset=0)
    dev.sync_to_device(task_buf)

    # Submit
    print("  Submitting EW broadcast task...")
    try:
        hw_ns = dev.submit(task_buf, core_mask=0x1, num_tasks=1, task_start=0)
        print(f"  HW elapsed: {(hw_ns or 0) / 1e6:.3f}ms")
    except Exception as e:
        print(f"  FAIL: Submit failed: {e}")
        dev.free(a_buf)
        dev.free(b_buf)
        dev.free(out_buf)
        dev.free(regcmd_buf)
        dev.free(task_buf)
        dev.close()
        raise

    # Read output
    dev.sync_from_device(out_buf)
    out_data = out_buf.as_np(np.float16, count=C_al * Mp)
    result = gather_feature(out_data, M, C, C_al, Mp)

    # Compare
    abs_err = np.abs(result - expected)
    max_err = abs_err.max()
    mean_err = abs_err.mean()

    print(f"  Max absolute error: {max_err:.6f}")
    print(f"  Mean absolute error: {mean_err:.6f}")
    print(f"  Sample expected[0,:8]: {expected[0,:8]}")
    print(f"  Sample result[0,:8]:   {result[0,:8]}")

    # Clean up
    dev.free(a_buf)
    dev.free(b_buf)
    dev.free(out_buf)
    dev.free(regcmd_buf)
    dev.free(task_buf)
    dev.close()

    if max_err < MAX_ERR_TOL:
        print("  PASS: surf_stride=0 broadcast works!")
    else:
        print("  FAIL: surf_stride=0 broadcast does not work as expected")
        print("  Will need physical tiling fallback (Phase 6)")

    return max_err, mean_err


@pytest.mark.hw
def test_ew_broadcast():
    """DPU_RDMA_EW_SURF_STRIDE=0 must broadcast B across all channel groups.

    KNOWN FAILING (2026-07-29).  This probe times out the NPU on submit
    ([Errno 110]) and the device is auto-reset.  It previously ``return
    False``d, which pytest reports as a PASS, so the failure was invisible.
    It is left asserting deliberately: either the hand-written descriptors
    here are wrong, or the surf_stride=0 broadcast mechanism used inside the
    LayerNorm decomposition (npu/runtime/cpu_ops.py `_cpu_rsqrt` docstring)
    does not work.  See AUDIT-2026-07-29-BUGS.md B1.
    """
    max_err, _ = _run_ew_broadcast()
    assert max_err < MAX_ERR_TOL, (
        f"EW surf_stride=0 broadcast max abs error {max_err:.6f} exceeds "
        f"{MAX_ERR_TOL}")


if __name__ == "__main__":
    try:
        max_err, _ = _run_ew_broadcast()
        ok = max_err < MAX_ERR_TOL
    except Exception as exc:
        print(f"  EXCEPTION: {exc}")
        ok = False
    print("\n" + "=" * 60)
    if ok:
        print("PROBE 1 PASSED: EW broadcast via surf_stride=0 is viable")
    else:
        print("PROBE 1 FAILED: Need physical tiling fallback")
    sys.exit(0 if ok else 1)
