#!/usr/bin/env python3
"""Probe 1: does DPU_RDMA_EW_SURF_STRIDE=0 broadcast source B?

The hypothesis this probe was written to test: setting DPU_RDMA_EW_SURF_STRIDE
to 0 makes the DPU_RDMA re-read channel group 0 of source B for every channel
group of source A, giving a zero-cost broadcast for the LayerNorm steps.

**The answer, measured 2026-07-29, is no.**  See
notes/opus/2026-07-29-fix-hardware-bugs.md, bug 2.  Two separate findings:

1. The probe used to time out the NPU ([Errno 110], device auto-reset) and
   never reached a numeric check.  That was a defect in *this file*, not the
   hardware: the task struct armed ``int_mask=0x001C`` (the CNA/CORE
   interrupt bits used by matmul tasks) while an elementwise task raises the
   DPU interrupt, ``TASK_EW_INT_MASK = 0x0300``.  The driver waited forever
   for an interrupt that is never raised.  Fixed here by using the shared
   constants instead of hand-written magic numbers.

2. With the interrupt mask corrected the task completes, and
   ``ew_surf_stride=0`` turns out to be a no-op: an A-shaped source B added
   with ``ew_surf_stride=0`` gives exactly the same, correct, result as one
   added with the matching stride.  The DPU_RDMA walks (cube_c+1)/8 surfaces
   of B linearly either way.  With an undersized B that walk runs off the end
   of the buffer, which is why the broadcast attempt yields A unchanged for
   the groups past B (freshly-zeroed DMA pages) and occasionally NaN/1e4
   garbage (recycled dirty pages).

``npu/lowering/lower_matmul.py`` already expands bias with ``row_broadcast``
rather than relying on this, and its comment says so.  This file now records
*why*.

Usage:
    python3 tests/hardware/test_ew_broadcast.py
"""
import ctypes
import sys

import numpy as np
import pytest

from npu.backend.alignment import align_up, pad_m
from npu.backend.regcmd_gen import _numpy_to_regcmds
from npu.backend._dpu_regcfg import gen_ew_op
from npu.hardware import (
    Task, pack_regcmds,
    REGCMD_COUNT_EW, TASK_EW_ENABLE_MASK, TASK_EW_INT_MASK, TASK_EW_INT_CLEAR,
)
from npu.runtime.device import Device, RknpuTask, MEM_TASK
from npu.runtime.npu_transpose import scatter_feature_neon, gather_conv_output_neon


def scatter_feature(data_fp16, M, K, K_al, Mp):
    """Scatter [M, K] FP16 data into NPU [G, Mp, 8] layout."""
    return scatter_feature_neon(data_fp16, M, K, K_al // 8, Mp)


def gather_feature(npu_data, M, N, N_al, Mp):
    """Gather NPU [G, Mp, 8] layout back to [M, N]."""
    return gather_conv_output_neon(npu_data, N_al // 8, M, N, Mp)


MAX_ERR_TOL = 0.1

# FP16 sentinel written into the output buffer before every submit.  If it
# survives, the NPU never wrote; if it is gone, something wrote.  Zeroing the
# buffer instead (what this probe used to do) cannot tell those apart.
POISON = np.float16(-7777.0)


def _run_ew_add(M=16, C=128, B_C=None, ew_surf_stride=None):
    """Run one EW Add on hardware and return (max_err, poison_left).

    Parameters
    ----------
    M, C : int
        Shape of source A.
    B_C : int or None
        Channel count of source B.  None means "same as A" (the matched-stride
        case).  A smaller value is the broadcast attempt: B then has fewer
        channel groups than the DPU_RDMA will walk.
    ew_surf_stride : int or None
        Override for DPU_RDMA_EW_SURF_STRIDE.  None uses the natural stride;
        0 is the broadcast hypothesis.
    """
    C_al = align_up(C, 16)
    Mp = pad_m(M)
    surf_stride = Mp * 8 * 2
    broadcast = B_C is not None and B_C != C
    if B_C is None:
        B_C = C
    B_C_al = align_up(B_C, 16)

    print(f"=== EW Add M={M} C={C} B_C={B_C} "
          f"ew_surf_stride={'natural' if ew_surf_stride is None else ew_surf_stride} ===")

    np.random.seed(42)
    A = np.random.randn(M, C).astype(np.float16)
    B = np.random.randn(M, B_C).astype(np.float16)

    # Reference: B tiled across A's channels (identical to A + B when B_C == C).
    B_tiled = np.tile(B, (1, C // B_C + 1))[:, :C]
    expected = A.astype(np.float32) + B_tiled.astype(np.float32)

    A_npu = scatter_feature(A, M, C, C_al, Mp)
    B_npu = scatter_feature(B, M, B_C, B_C_al, Mp)

    dev = Device()
    a_buf = dev.alloc(C_al * Mp * 2)
    b_buf = dev.alloc(B_C_al * Mp * 2)
    out_buf = dev.alloc(C_al * Mp * 2)
    regcmd_buf = task_buf = None
    try:
        a_np = a_buf.as_np(np.float16, count=C_al * Mp)
        a_np[:] = 0
        np.copyto(a_np[:A_npu.size], A_npu)
        b_np = b_buf.as_np(np.float16, count=B_C_al * Mp)
        b_np[:] = 0
        np.copyto(b_np[:B_npu.size], B_npu)
        out_np = out_buf.as_np(np.float16, count=C_al * Mp)
        out_np[:] = POISON

        dev.sync_to_device(a_buf)
        dev.sync_to_device(b_buf)
        dev.sync_to_device(out_buf)

        # Non-transposed feature layout: width=1, height=Mp, channels=C_al.
        ops = np.zeros(REGCMD_COUNT_EW, dtype=np.uint64)
        gen_ew_op(ops, 'add', 0, Mp - 1, C_al - 1,
                  a_buf.dma_addr, b_buf.dma_addr, out_buf.dma_addr,
                  surf_stride, ew_surf_stride=ew_surf_stride)
        regcmds = _numpy_to_regcmds(ops, REGCMD_COUNT_EW)

        regcmd_bytes = pack_regcmds(regcmds)
        regcmd_buf = dev.alloc(len(regcmd_bytes))
        regcmd_buf._mmap[:len(regcmd_bytes)] = regcmd_bytes
        dev.sync_to_device(regcmd_buf)

        task_buf = dev.alloc(ctypes.sizeof(RknpuTask), flags=MEM_TASK)
        ts = RknpuTask()
        ts.flags = 0
        ts.op_idx = 0
        ts.enable_mask = TASK_EW_ENABLE_MASK
        # An elementwise task raises the DPU interrupt.  Arming the matmul
        # bits here is what used to hang the submit — see the module docstring.
        ts.int_mask = TASK_EW_INT_MASK
        ts.int_clear = TASK_EW_INT_CLEAR
        ts.int_status = 0
        ts.regcfg_amount = len(regcmds) - 4
        ts.regcmd_addr = regcmd_buf.dma_addr
        task_buf.write_bytes(bytes(ts), offset=0)
        dev.sync_to_device(task_buf)

        hw_ns = dev.submit(task_buf, core_mask=0x1, num_tasks=1, task_start=0)
        print(f"  HW elapsed: {(hw_ns or 0) / 1e6:.3f}ms")

        dev.sync_from_device(out_buf)
        out_data = out_buf.as_np(np.float16, count=C_al * Mp)
        poison_left = int((np.asarray(out_data, dtype=np.float32) == float(POISON)).sum())
        result = gather_feature(out_data, M, C, C_al, Mp)

        abs_err = np.abs(result - expected)
        max_err = float(np.nanmax(abs_err))
        print(f"  Poison surviving: {poison_left}/{out_data.size}")
        print(f"  Max absolute error: {max_err:.6f}")
        print(f"  Sample expected[0,:4]: {expected[0, :4]}")
        print(f"  Sample result[0,:4]:   {result[0, :4]}")
        if broadcast:
            g = B_C  # first channel past B's own groups
            print(f"  Past B's groups, result[0,{g}:{g+4}]: {result[0, g:g + 4]}")
            print(f"  (A alone there:                   {A.astype(np.float32)[0, g:g + 4]})")
        return max_err, poison_left
    finally:
        for buf in (a_buf, b_buf, out_buf, regcmd_buf, task_buf):
            if buf is not None:
                try:
                    dev.free(buf)
                except Exception:
                    pass
        dev.close()


@pytest.mark.hw
def test_ew_add_matched_stride():
    """Positive control: EW Add with a full-size B and the natural stride.

    This is the descriptor and task struct the broadcast probe below uses,
    minus the broadcast.  It exists so that a failure of the probe can be
    attributed to the broadcast hypothesis rather than to the hand-written
    descriptor, the interrupt mask, or the submit path.
    """
    max_err, poison_left = _run_ew_add(M=16, C=128, B_C=None, ew_surf_stride=None)
    assert poison_left == 0, (
        f"NPU left {poison_left} poison elements — it did not write the output")
    assert max_err < MAX_ERR_TOL, (
        f"EW Add max abs error {max_err:.6f} exceeds {MAX_ERR_TOL}")


@pytest.mark.hw
def test_ew_surf_stride_zero_is_not_a_broadcast():
    """ew_surf_stride=0 must behave exactly like the natural stride.

    Measured: with a full-size B, ew_surf_stride=0 gives the same correct
    result as the natural stride.  The hardware does not treat 0 specially,
    which is precisely why it cannot be used to broadcast a narrow B.
    """
    max_err, poison_left = _run_ew_add(M=16, C=128, B_C=None, ew_surf_stride=0)
    assert poison_left == 0, (
        f"NPU left {poison_left} poison elements — it did not write the output")
    assert max_err < MAX_ERR_TOL, (
        f"ew_surf_stride=0 with a full-size B should be a no-op, but max abs "
        f"error is {max_err:.6f}")


@pytest.mark.hw
@pytest.mark.xfail(
    strict=True,
    reason="RK3588 DPU_RDMA_EW_SURF_STRIDE=0 does not broadcast channel group "
           "0 of source B; the RDMA walks (cube_c+1)/8 surfaces of B linearly "
           "regardless, running off the end of a narrow B. Measured "
           "2026-07-29; lower_matmul.py expands bias with row_broadcast "
           "instead. Delete this xfail only with hardware evidence.")
def test_ew_broadcast():
    """The original probe: B has 16 channels, A has 128, ew_surf_stride=0.

    Expected to fail.  It is kept as a strict xfail so that the day this
    starts working — a different SoC revision, a different register — the
    suite says so out loud instead of silently agreeing with a stale comment.
    """
    max_err, poison_left = _run_ew_add(M=16, C=128, B_C=16, ew_surf_stride=0)
    assert poison_left == 0, (
        f"NPU left {poison_left} poison elements — it did not write the output")
    assert max_err < MAX_ERR_TOL, (
        f"EW surf_stride=0 broadcast max abs error {max_err:.6f} exceeds "
        f"{MAX_ERR_TOL}")


if __name__ == "__main__":
    ok = True
    for label, kwargs in (
        ("matched stride (control)", dict(B_C=None, ew_surf_stride=None)),
        ("ew_surf_stride=0, full B", dict(B_C=None, ew_surf_stride=0)),
        ("ew_surf_stride=0, narrow B (the broadcast claim)",
         dict(B_C=16, ew_surf_stride=0)),
    ):
        print()
        try:
            max_err, poison_left = _run_ew_add(M=16, C=128, **kwargs)
            good = poison_left == 0 and max_err < MAX_ERR_TOL
        except Exception as exc:
            print(f"  EXCEPTION: {exc}")
            good = False
        print(f"  {label}: {'PASS' if good else 'FAIL'}")
        if label.startswith("ew_surf_stride=0, narrow"):
            # This one is expected to fail; it does not affect the exit code.
            continue
        ok = ok and good

    print("\n" + "=" * 60)
    print("PROBE 1: EW broadcast via surf_stride=0 is NOT viable — the "
          "controls above show the descriptor is fine and the 0 is ignored.")
    sys.exit(0 if ok else 1)
