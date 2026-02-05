# SPDX-License-Identifier: GPL-3.0-or-later
"""Real NPU executor that runs on RK3588 hardware via ioctl.

This replaces the mock Executor with actual hardware execution using
the RKNPU driver ioctl interface.

Usage:
    executor = HardwareExecutor()
    result = executor.execute(plan)
"""

import os
import ctypes
import fcntl
import struct
import time
from typing import TYPE_CHECKING
from dataclasses import dataclass

if TYPE_CHECKING:
    from .exec_plan import ExecPlan

# =============================================================================
# IOCTL Definitions (from intercept_ioctl.c)
# =============================================================================

DRM_COMMAND_BASE = 0x40

RKNPU_ACTION = 0x00
RKNPU_SUBMIT = 0x01
RKNPU_MEM_CREATE = 0x02
RKNPU_MEM_MAP = 0x03
RKNPU_MEM_DESTROY = 0x04
RKNPU_MEM_SYNC = 0x05

RKNPU_JOB_PC = (1 << 0)
RKNPU_JOB_BLOCK = 0
RKNPU_JOB_NONBLOCK = (1 << 1)
RKNPU_JOB_PINGPONG = (1 << 2)
RKNPU_JOB_FENCE_IN = (1 << 3)
RKNPU_JOB_FENCE_OUT = (1 << 4)

RKNPU_MEM_SYNC_TO_DEVICE = (1 << 0)
RKNPU_MEM_SYNC_FROM_DEVICE = (1 << 1)

# IOCTL request encoding (matching rknpu-py)
def _IOWR(type, nr, size):
    """Encode IOWR ioctl request."""
    return (3 << 30) | (size << 16) | (type << 8) | nr

# =============================================================================
# Structures (matching kernel driver)
# =============================================================================

class RknpTask(ctypes.Structure):
    """NPU task structure (40 bytes)."""
    _fields_ = [
        ("flags", ctypes.c_uint32),
        ("op_idx", ctypes.c_uint32),
        ("enable_mask", ctypes.c_uint32),
        ("int_mask", ctypes.c_uint32),
        ("int_clear", ctypes.c_uint32),
        ("int_status", ctypes.c_uint32),
        ("regcfg_amount", ctypes.c_uint32),
        ("regcfg_offset", ctypes.c_uint32),
        ("regcmd_addr", ctypes.c_uint64),
    ]

class RknpSubcoreTask(ctypes.Structure):
    """Subcore task structure."""
    _fields_ = [
        ("task_start", ctypes.c_uint32),
        ("task_number", ctypes.c_uint32),
    ]

class RknpSubmit(ctypes.Structure):
    """Submit structure."""
    _fields_ = [
        ("flags", ctypes.c_uint32),
        ("timeout", ctypes.c_uint32),
        ("task_start", ctypes.c_uint32),
        ("task_number", ctypes.c_uint32),
        ("task_counter", ctypes.c_uint32),
        ("priority", ctypes.c_int32),
        ("task_obj_addr", ctypes.c_uint64),
        ("iommu_domain_id", ctypes.c_int32),
        ("reserved", ctypes.c_uint32),
        ("task_base_addr", ctypes.c_uint64),
        ("hw_elapse_time", ctypes.c_int64),
        ("core_mask", ctypes.c_uint32),
        ("fence_fd", ctypes.c_int32),
        ("subcore_task", RknpSubcoreTask * 5),
    ]

class RknpMemCreate(ctypes.Structure):
    """Memory create structure."""
    _fields_ = [
        ("handle", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("size", ctypes.c_uint64),
        ("obj_addr", ctypes.c_uint64),
        ("dma_addr", ctypes.c_uint64),
        ("sram_size", ctypes.c_uint64),
        ("iommu_domain_id", ctypes.c_int32),
        ("core_mask", ctypes.c_uint32),
    ]

class RknpMemMap(ctypes.Structure):
    """Memory map structure."""
    _fields_ = [
        ("handle", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("offset", ctypes.c_uint64),
    ]

class RknpMemSync(ctypes.Structure):
    """Memory sync structure."""
    _fields_ = [
        ("flags", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("obj_addr", ctypes.c_uint64),
        ("offset", ctypes.c_uint64),
        ("size", ctypes.c_uint64),
    ]

class RknpAction(ctypes.Structure):
    """Action structure."""
    _fields_ = [
        ("flags", ctypes.c_uint32),
        ("value", ctypes.c_uint32),
    ]


class _DrmVersion(ctypes.Structure):
    """DRM version structure for device discovery."""
    _fields_ = [
        ("version_major", ctypes.c_int32),
        ("version_minor", ctypes.c_int32),
        ("version_patchlevel", ctypes.c_int32),
        ("name_len", ctypes.c_size_t),
        ("name", ctypes.c_void_p),
        ("date_len", ctypes.c_size_t),
        ("date", ctypes.c_void_p),
        ("desc_len", ctypes.c_size_t),
        ("desc", ctypes.c_void_p),
    ]


class RknpMemDestroy(ctypes.Structure):
    """Memory destroy structure."""
    _fields_ = [
        ("handle", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("obj_addr", ctypes.c_uint64),
    ]

_CMD_VERSION = _IOWR(ord('d'), 0x00, ctypes.sizeof(_DrmVersion))

# Pre-computed ioctl command numbers (must come after structure definitions)
_CMD_MEM_CREATE = _IOWR(ord('d'), DRM_COMMAND_BASE + RKNPU_MEM_CREATE, ctypes.sizeof(RknpMemCreate))
_CMD_MEM_MAP = _IOWR(ord('d'), DRM_COMMAND_BASE + RKNPU_MEM_MAP, ctypes.sizeof(RknpMemMap))
_CMD_MEM_SYNC = _IOWR(ord('d'), DRM_COMMAND_BASE + RKNPU_MEM_SYNC, ctypes.sizeof(RknpMemSync))
_CMD_SUBMIT = _IOWR(ord('d'), DRM_COMMAND_BASE + RKNPU_SUBMIT, ctypes.sizeof(RknpSubmit))
_CMD_MEM_DESTROY = _IOWR(ord('d'), DRM_COMMAND_BASE + RKNPU_MEM_DESTROY, ctypes.sizeof(RknpMemDestroy))


def _try_open_rknpu(path):
    """Try to open a DRM node and return its fd if it's an rknpu device."""
    try:
        fd = os.open(path, os.O_RDWR)
    except OSError:
        return -1

    name_buf = ctypes.create_string_buffer(256)
    date_buf = ctypes.create_string_buffer(256)
    desc_buf = ctypes.create_string_buffer(256)

    dv = _DrmVersion()
    dv.name_len = 256
    dv.name = ctypes.addressof(name_buf)
    dv.date_len = 256
    dv.date = ctypes.addressof(date_buf)
    dv.desc_len = 256
    dv.desc = ctypes.addressof(desc_buf)

    try:
        fcntl.ioctl(fd, _CMD_VERSION, dv)
    except OSError:
        os.close(fd)
        return -1

    driver_name = name_buf.value.decode("utf-8", errors="ignore")
    if not driver_name.startswith("rknpu"):
        os.close(fd)
        return -1

    print(f"[HardwareExecutor] Found rknpu device at {path} (driver: {driver_name})")
    return fd


# =============================================================================
# Hardware Executor
# =============================================================================

@dataclass
class HWExecResult:
    """Result of hardware NPU execution."""
    success: bool
    elapsed_ms: int
    tasks_completed: int
    error: str | None = None
    output_data: bytes | None = None


class HardwareExecutor:
    """Real NPU executor using ioctl interface.

    This executor:
    1. Opens the RKNPU device via DRM (/dev/dri/renderD128, etc.)
    2. Allocates DMA buffers via MEM_CREATE
    3. Maps buffers via mmap
    4. Syncs data via MEM_SYNC
    5. Submits tasks via SUBMIT
    6. Reads results via MEM_SYNC
    """

    SUBMIT_TIMEOUT_MS = 5000

    def __init__(self, auto_discover: bool = True):
        """Initialize hardware executor.

        Args:
            auto_discover: If True, automatically find the rknpu DRM device.
        """
        self.fd = -1
        self.buffers = {}  # handle -> (virt_addr, dma_addr, size, mmap_offset) or (None, dma_addr, size) for unmapped
        if auto_discover:
            self.open()

    def __enter__(self):
        if self.fd < 0:
            self.open()
        return self

    def __exit__(self, *args):
        self.close()

    @staticmethod
    def _find_device():
        """Find the rknpu DRM device.

        Tries multiple paths in order:
        1. /dev/dri/renderD128 (most common on RK3588)
        2. /dev/dri/card0 .. card7
        3. /dev/dri/renderD129 .. renderD135

        Returns:
            File descriptor (> 0) on success, -1 on failure
        """
        # Try renderD128 first (most common on RK3588).
        fd = _try_open_rknpu("/dev/dri/renderD128")
        if fd >= 0:
            return fd
        # Scan card0..card7.
        for i in range(8):
            fd = _try_open_rknpu(f"/dev/dri/card{i}")
            if fd >= 0:
                return fd
        # Scan renderD129..renderD135.
        for i in range(129, 136):
            fd = _try_open_rknpu(f"/dev/dri/renderD{i}")
            if fd >= 0:
                return fd
        return -1

    def open(self):
        """Open the RKNPU device."""
        if self.fd >= 0:
            return  # Already open

        self.fd = self._find_device()
        if self.fd < 0:
            raise RuntimeError("Could not find an rknpu DRM device")

        print(f"[HardwareExecutor] Opened rknpu device (fd={self.fd})")

    def close(self):
        """Close the RKNPU device and cleanup buffers."""
        # Destroy all buffers
        for handle, buf_data in list(self.buffers.items()):
            self.mem_destroy(handle)

        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1
            print(f"[HardwareExecutor] Closed rknpu device")

    def reset(self):
        """Reset the NPU hardware."""
        if self.fd < 0:
            return  # Device not open

        try:
            act = RknpAction()
            act.flags = 6  # ACT_RESET
            ret = self._ioctl(_CMD_ACTION, act)
            if ret == 0:
                print(f"[HardwareExecutor] NPU reset successful")
                import time
                time.sleep(0.01)  # Small delay to let reset complete
            else:
                print(f"[HardwareExecutor] NPU reset failed: ret={ret}")
        except Exception as e:
            print(f"[HardwareExecutor] NPU reset error: {e}")

    def _ioctl(self, request, arg):
        """Perform an ioctl call.

        Args:
            request: Pre-computed ioctl request number
            arg: Argument (structure or int) - fcntl.ioctl handles this directly

        Returns:
            Return value from ioctl (0 = success, negative = error)
        """
        if self.fd < 0:
            raise RuntimeError("Device not open")

        try:
            ret = fcntl.ioctl(self.fd, request, arg)
            return ret
        except OSError as e:
            print(f"[HardwareExecutor] ioctl error: {e}")
            return -e.errno if e.errno else -1

    def mem_create(self, size: int, flags: int = 0x403) -> int:
        """Allocate a DMA buffer.

        Args:
            size: Buffer size in bytes
            flags: Buffer flags (0x403 = default, 0x40b = task buffer)

        Returns:
            Buffer handle (used for subsequent operations)
        """
        mem = RknpMemCreate()
        mem.size = size
        mem.flags = flags

        print(f"[HardwareExecutor] MEM_CREATE: size={size} flags=0x{flags:x}")

        ret = self._ioctl(_CMD_MEM_CREATE, mem)
        if ret != 0:
            raise RuntimeError(f"MEM_CREATE failed: ret={ret}")

        handle = mem.handle
        dma_addr = mem.dma_addr
        obj_addr = mem.obj_addr

        print(f"  -> handle={handle} dma_addr=0x{dma_addr:x} obj_addr=0x{obj_addr:x}")

        self.buffers[handle] = (None, dma_addr, size, obj_addr)  # Unmapped: (None, dma_addr, size, obj_addr)
        return handle

    def mem_map(self, handle: int, offset: int = 0) -> int:
        """Map a DMA buffer to userspace.

        Args:
            handle: Buffer handle from mem_create
            offset: Offset to map (for task buffers)

        Returns:
            Virtual address (as int, cast to pointer for ctypes)
        """
        if handle not in self.buffers:
            raise ValueError(f"Unknown handle: {handle}")

        mem_map = RknpMemMap()
        mem_map.handle = handle
        mem_map.offset = offset

        ret = self._ioctl(_CMD_MEM_MAP, mem_map)
        if ret != 0:
            raise RuntimeError(f"MEM_MAP failed: ret={ret}")

        # Map via mmap on the device fd
        # The offset is what we got from MEM_MAP
        _, dma_addr, size, obj_addr = self.buffers[handle]

        # Use mmap with the offset returned by MEM_MAP ioctl
        import mmap
        virt = mmap.mmap(
            self.fd,
            size,
            mmap.MAP_SHARED,
            mmap.PROT_READ | mmap.PROT_WRITE,
            offset=mem_map.offset
        )

        # Update buffer entry - store mmap offset and obj_addr as well
        self.buffers[handle] = (virt, dma_addr, size, mem_map.offset, obj_addr)

        print(f"[HardwareExecutor] MEM_MAP: handle={handle} -> virt={id(virt)} size={size}")
        return id(virt)

    def mem_sync(self, handle: int, offset: int, size: int, direction: int, data: bytes | None = None):
        """Sync data to/from device.

        Args:
            handle: Buffer handle
            offset: Offset within buffer
            size: Number of bytes to sync
            direction: RKNPU_MEM_SYNC_TO_DEVICE or RKNPU_MEM_SYNC_FROM_DEVICE
            data: For TO_DEVICE: data to write (gets written to mmap'd region)
                    For FROM_DEVICE: ignored (data read from mmap'd region after ioctl)
        """
        if handle not in self.buffers:
            raise ValueError(f"Unknown handle: {handle}")

        buf_data = self.buffers[handle]
        if len(buf_data) == 5:
            # Mapped: (virt, dma_addr, size, mmap_offset, obj_addr)
            virt_addr, dma_addr, buf_size, mmap_offset, obj_addr = buf_data
        elif len(buf_data) == 4:
            # Unmapped: (None, dma_addr, size, obj_addr)
            virt_addr, dma_addr, buf_size, obj_addr = buf_data
        else:
            raise ValueError(f"Invalid buffer data format: {len(buf_data)} elements")

        if virt_addr is None:
            raise RuntimeError(f"Buffer {handle} not mapped")

        # For TO_DEVICE: write data to buffer before ioctl
        if direction == RKNPU_MEM_SYNC_TO_DEVICE:
            if data is not None:
                # Write data to mmap'd region
                virt_addr[offset:offset + size] = data
            dir_str = "TO_DEVICE"
        else:
            dir_str = "FROM_DEVICE"

        sync = RknpMemSync()
        sync.flags = direction
        sync.obj_addr = obj_addr  # Use obj_addr for MEM_SYNC, not dma_addr!
        sync.offset = offset
        sync.size = size

        print(f"[HardwareExecutor] MEM_SYNC: handle={handle} {dir_str} offset={offset} size={size}")

        ret = self._ioctl(_CMD_MEM_SYNC, sync)
        if ret != 0:
            raise RuntimeError(f"MEM_SYNC failed: ret={ret}")

    def submit(self, task_handle: int, task_start: int, task_number: int,
               core_mask: int = 0x1, flags: int = None,
               timeout_ms: int = SUBMIT_TIMEOUT_MS):
        """Submit tasks to NPU.

        Args:
            task_handle: Handle of task buffer
            task_start: First task index
            task_number: Number of tasks
            core_mask: Which cores to use (0x1 = core 0, 0x7 = all)
            flags: Job flags (RKNPU_JOB_PINGPONG, etc.)
            timeout_ms: Timeout in milliseconds

        Returns:
            Execution time in microseconds
        """
        if task_handle not in self.buffers:
            raise ValueError(f"Unknown task handle: {task_handle}")

        buf_data = self.buffers[task_handle]
        # obj_addr is always at the last index
        obj_addr = buf_data[-1]

        # Default flags: JOB_PC | JOB_BLOCK | JOB_PINGPONG
        if flags is None:
            flags = RKNPU_JOB_PC | RKNPU_JOB_BLOCK | RKNPU_JOB_PINGPONG

        submit = RknpSubmit()
        submit.flags = flags
        submit.timeout = timeout_ms
        submit.task_start = task_start
        submit.task_number = task_number
        submit.task_counter = 0
        submit.priority = 0
        submit.task_obj_addr = obj_addr  # Use obj_addr for task submission!
        submit.iommu_domain_id = 0
        submit.reserved = 0
        submit.task_base_addr = 0
        submit.hw_elapse_time = 0
        submit.core_mask = core_mask
        submit.fence_fd = -1

        # Set subcore tasks
        for i in range(5):
            if core_mask & (1 << i):
                # Active core: use actual task count
                submit.subcore_task[i].task_start = 0
                submit.subcore_task[i].task_number = task_number
            else:
                # Inactive core
                submit.subcore_task[i].task_start = 0
                submit.subcore_task[i].task_number = 0

        print(f"[HardwareExecutor] SUBMIT: handle={task_handle} start={task_start} "
              f"num={task_number} core_mask=0x{core_mask:x}")

        ret = self._ioctl(_CMD_SUBMIT, submit)
        if ret != 0:
            raise RuntimeError(f"SUBMIT failed: ret={ret}")

        elapsed_us = submit.hw_elapse_time
        elapsed_ms = elapsed_us // 1000 if elapsed_us > 0 else 0

        print(f"  -> completed in {elapsed_ms}ms")

        return elapsed_ms

    def mem_destroy(self, handle: int):
        """Destroy a DMA buffer.

        Args:
            handle: Buffer handle to destroy
        """
        if handle not in self.buffers:
            return

        buf_data = self.buffers[handle]
        virt_addr = buf_data[0]  # virt_addr is at index 0
        obj_addr = buf_data[-1]  # obj_addr is always last

        print(f"[HardwareExecutor] MEM_DESTROY: handle={handle}")

        # Unmap if mapped
        if virt_addr is not None:
            try:
                virt_addr.close()
            except:
                pass

        md = RknpMemDestroy()
        md.handle = handle
        md.reserved = 0
        md.obj_addr = obj_addr

        ret = self._ioctl(_CMD_MEM_DESTROY, md)
        if ret != 0:
            print(f"  WARNING: MEM_DESTROY failed: ret={ret}")

        del self.buffers[handle]


# =============================================================================
# NPU Data Layout Helpers
# =============================================================================

def feature_index(C, H, W, C2, c, h, w):
    """Return the flat element index for channel c, row h, column w.

    All of c, h, w are 1-based. Works element-wise with numpy arrays.
    The tiled layout is [C/C2, H, W, C2] flattened in row-major order.

    Ported from rknpu-py/rknpu/layout.py
    """
    plane = (c - 1) // C2
    base = plane * H * W * C2
    offset = (c - 1) % C2
    return base + C2 * ((h - 1) * W + (w - 1)) + offset


def align_up(val, align):
    """Align value up to nearest multiple of align."""
    return ((val + align - 1) // align) * align


def pad_m(M):
    """Pad M to the next multiple of 4 (NPU processes height in groups of 4).

    M=1 is special-cased to avoid unnecessary padding.
    """
    if M <= 1:
        return M
    return ((M + 3) // 4) * 4


def weight_index_fp16(C, k, c):
    """Return the flat element index for kernel k, channel c (FP16).

    Tiles of 16 kernels x 32 channels. k and c are 1-based.
    C is the total (aligned) channel count.

    Ported from rknpu-py/rknpu/layout.py
    """
    kpg = (k - 1) // 16
    cpg = (c - 1) // 32
    base = (cpg * 32) * 16 + kpg * 16 * C
    return base + (c - 1) % 32 + ((k - 1) % 16) * 32


def scatter_matmul_input_a(data, dtype='float16'):
    """Scatter matmul input A from row-major [M, K] to NPU feature layout.

    Layout: [K_aligned/8, Mp, 1, 8] where:
        Mp = pad_m(M) (M if M<=1, else next multiple of 4)
        K_aligned = align_up(K, 32)

    Args:
        data: numpy array with shape [M, K]
        dtype: Data type ('float16' or 'float32')

    Returns:
        numpy array in NPU layout (size: Mp * K_aligned elements)
    """
    import numpy as np

    M, K = data.shape
    Mp = pad_m(M)
    K_aligned = align_up(K, 32)
    C2 = 8  # FP16 channel group

    # Allocate buffer for NPU layout
    buf_elems = Mp * K_aligned
    npu_data = np.zeros(buf_elems, dtype=np.float16 if dtype == 'float16' else np.float32)

    # Scatter data to NPU layout
    # feature_index(C_total, H_total, W_total, C2, c, h, w)
    # Here: C_total=K_aligned, H_total=Mp, W_total=1
    # c = k_val+1 (K becomes channels), h = m_val+1 (M becomes height), w = 1
    m_vals = np.arange(M, dtype=np.intp).reshape(M, 1)
    k_vals = np.arange(K, dtype=np.intp).reshape(1, K)
    idx = feature_index(K_aligned, Mp, 1, C2, k_vals + 1, m_vals + 1, 1).ravel()

    # Convert data to target dtype and scatter
    if dtype == 'float16':
        data_fp16 = data.astype(np.float16).ravel()
        npu_data[idx] = data_fp16
    else:
        npu_data[idx] = data.ravel()

    return npu_data


def pack_matmul_weights_b(data, dtype='float16'):
    """Pack matmul weights B from row-major [K, N] to NPU weight layout.

    Layout: tiles of 16 kernels x 32 channels.
    K_aligned = align_up(K, 32)
    N_aligned = align_up(N, 16)

    Args:
        data: numpy array with shape [K, N]
        dtype: Data type ('float16' or 'float32')

    Returns:
        numpy array in NPU layout (size: K_aligned * N_aligned elements)
    """
    import numpy as np

    K, N = data.shape
    K_aligned = align_up(K, 32)
    N_aligned = align_up(N, 16)

    # Allocate buffer for NPU layout
    buf_elems = K_aligned * N_aligned
    npu_data = np.zeros(buf_elems, dtype=np.float16 if dtype == 'float16' else np.float32)

    # Pack data to NPU weight layout
    n_vals = np.arange(N, dtype=np.intp).reshape(N, 1)
    k_vals = np.arange(K, dtype=np.intp).reshape(1, K)
    dst_idx = weight_index_fp16(K_aligned, n_vals + 1, k_vals + 1)
    src_idx = k_vals * N + n_vals

    src_flat = data.astype(np.float16 if dtype == 'float16' else data.dtype).ravel()
    npu_data[dst_idx.ravel()] = src_flat[src_idx.ravel()]

    return npu_data


def scatter_to_npu_layout(data, shape, dtype='float16'):
    """Scatter numpy array to NPU feature layout.

    For elementwise: Input shape [H, C] becomes [H_aligned/8, 1, C, 8]
    where H becomes the channel dimension and C becomes width.

    Args:
        data: numpy array with shape [H, C]
        shape: Original shape (H, C)
        dtype: Data type ('float16' or 'float32')

    Returns:
        numpy array in NPU layout
    """
    import numpy as np

    H, C = shape
    H_aligned = align_up(H, 8)
    C2 = 8  # FP16 channel group

    # Allocate buffer for NPU layout
    buf_elems = H_aligned * C
    npu_data = np.zeros(buf_elems, dtype=np.float16 if dtype == 'float16' else np.float32)

    # Scatter data to NPU layout
    # feature_index(C_total, H_total, W_total, C2, c, h, w)
    # Here: C_total=H_aligned (H is channels), H_total=1, W_total=C
    # c = h_val+1 (row becomes channel), h = 1 (always), w = c_val+1
    h_vals = np.arange(H, dtype=np.intp).reshape(H, 1)
    c_vals = np.arange(C, dtype=np.intp).reshape(1, C)
    idx = feature_index(H_aligned, 1, C, C2, h_vals + 1, 1, c_vals + 1).ravel()

    # Convert data to target dtype and scatter
    if dtype == 'float16':
        data_fp16 = data.astype(np.float16).ravel()
        npu_data[idx] = data_fp16
    else:
        npu_data[idx] = data.ravel()

    return npu_data


def gather_from_npu_layout(npu_data, shape, dtype='float16', op_type='elementwise'):
    """Gather data from NPU layout back to numpy array.

    Args:
        npu_data: numpy array in NPU layout
        shape: Original shape (H, C) for elementwise or (M, N) for matmul
        dtype: Data type ('float16' or 'float32')
        op_type: Operation type ('elementwise' or 'matmul')

    Returns:
        numpy array with original shape
    """
    import numpy as np

    if op_type == 'matmul':
        # Matmul output: [N_aligned/C2, Mp, 1, C2] where C2=4 for FP32 output
        M, N = shape
        Mp = pad_m(M)
        N_aligned = align_up(N, 16)
        C2 = 4  # FP32 output channel group

        # Compute indices
        m_vals = np.arange(M, dtype=np.intp).reshape(M, 1)
        n_vals = np.arange(N, dtype=np.intp).reshape(1, N)
        idx = feature_index(N_aligned, Mp, 1, C2, n_vals + 1, m_vals + 1, 1).ravel()

        # Gather data
        result = npu_data[idx].reshape(M, N).astype(np.float32)
        return result
    else:
        # Elementwise: [H_aligned/C2, 1, C, C2] transposed feature layout
        H, C = shape
        H_aligned = align_up(H, 8)
        C2 = 8  # FP16 channel group

        # Compute indices
        h_vals = np.arange(H, dtype=np.intp).reshape(H, 1)
        c_vals = np.arange(C, dtype=np.intp).reshape(1, C)
        idx = feature_index(H_aligned, 1, C, C2, h_vals + 1, 1, c_vals + 1).ravel()

        # Gather data
        result = np.zeros((H, C), dtype=np.float32)
        result_flat = npu_data[idx].reshape(H, C)
        result[:] = result_flat.astype(np.float32)

        return result


# =============================================================================
# Compatibility with existing Executor interface
# =============================================================================

@dataclass
class ExecResult:
    """Result of NPU execution (compatible with mock ExecResult)."""
    success: bool
    elapsed_ms: int
    tasks_completed: int
    error: str | None = None
    output_data: dict | None = None  # name -> numpy array


def execute_plan_compat(
    plan: 'ExecPlan',
    executor: HardwareExecutor,
    inputs: dict | None = None,
) -> ExecResult:
    """Execute a plan using HardwareExecutor with full input/output handling.

    This bridges our compiler's ExecPlan to the hardware executor, handling:
    1. Buffer allocation and mapping
    2. Data layout transformation (scatter to NPU layout)
    3. Task submission
    4. Output gathering from NPU layout

    Args:
        plan: ExecPlan from our compiler
        executor: HardwareExecutor instance
        inputs: Dict mapping tensor name to numpy array (for input tensors)

    Returns:
        ExecResult with execution status and output data
    """
    import numpy as np
    import mmap

    start_time = time.time()

    try:
        if executor.fd < 0:
            executor.open()

        print(f"[HardwareExecutor] Executing plan with {len(plan.tasks)} tasks")
        print(f"  Inputs: {len(plan.inputs)}, Outputs: {len(plan.outputs)}")

        # Validate inputs
        if inputs is None:
            inputs = {}

        for input_info in plan.inputs:
            if input_info.name not in inputs:
                raise ValueError(f"Missing input data for: {input_info.name}")

        # Allocate and map buffers for all tensors
        buf_handles = {}  # tensor_name -> handle
        buf_mmaps = {}   # handle -> mmap object

        for tensor_name, tensor_info in plan.tensors.items():
            # Allocate DMA buffer
            handle = executor.mem_create(tensor_info.size_bytes)
            buf_handles[tensor_name] = handle

            # Map buffer
            virt = executor.mem_map(handle)

            # Get buffer data
            buf_data = executor.buffers[handle]
            mm, dma_addr, buf_size, _, obj_addr = buf_data[0], buf_data[1], buf_data[2], buf_data[3], buf_data[4]

            # Zero the buffer for output tensors (NPU requires clean output buffers)
            if tensor_info.is_output:
                mm[:buf_size] = b'\x00' * buf_size
                print(f"  Zeroed output buffer {tensor_name}")
                executor.mem_sync(handle, 0, buf_size, RKNPU_MEM_SYNC_TO_DEVICE)

            # Store mmap object for later cleanup
            # Note: mem_map returns id(mmap), but we need the actual object
            # For now, we'll retrieve it from the buffers dict
            buf_data = executor.buffers[handle]
            buf_size = buf_data[2]  # size is always at index 2
            # The mmap object is stored internally

        # Build a mapping of tensor names to operation types
        # We use task metadata and heuristic to determine operation type
        tensor_op_type = {}  # tensor_name -> "matmul" or "elementwise"

        for task_idx, task in enumerate(plan.tasks):
            task_name = plan.metadata.get(f'task_{task_idx}', '')

            # Determine operation type from task characteristics
            # Matmul tasks have 112 regcmds, elementwise has 73
            if len(task.regcmds) == 112:
                op_type = "matmul"
            elif len(task.regcmds) == 73:
                op_type = "elementwise"
            else:
                op_type = "unknown"

            # Map task name to operation type (for heuristics below)
            # Matmul task names usually contain "matmul"
            if "matmul" in task_name.lower():
                op_type = "matmul"

        # Scatter input data to NPU layout and sync to device
        for input_info in plan.inputs:
            handle = buf_handles[input_info.name]
            data = inputs[input_info.name]

            print(f"  Scattering input '{input_info.name}': shape={data.shape}")

            # Get mmap object from executor (virt_addr IS the mmap object)
            buf_data = executor.buffers[handle]
            mm, dma_addr, buf_size, _, obj_addr = buf_data[0], buf_data[1], buf_data[2], buf_data[3], buf_data[4]
            if mm is None:
                raise RuntimeError(f"Buffer {handle} not mapped")

            # Determine operation type for this input
            # Heuristic: Check task metadata and input characteristics
            # Matmul inputs are typically named 'A' or have shapes suggesting matmul
            op_type = tensor_op_type.get(input_info.name, "elementwise")

            # Additional heuristics based on input name and shape
            if len(plan.tasks) > 0:
                # Check first task's regcmd count
                if len(plan.tasks[0].regcmds) == 112:
                    op_type = "matmul"

            # Convert to numpy array in NPU layout based on operation type
            if op_type == "matmul":
                # Matmul input A: [M, K] -> feature layout
                # Matmul input B: [K, N] -> weight layout
                if len(input_info.shape) == 2:
                    # Use tensor name to distinguish A vs B
                    # A = activation/input (first operand), B = weights (second operand)
                    # Also recognize common names like 'input', 'x', 'activation'
                    is_input_a = input_info.name.upper() in ['A', 'INPUT', 'X', 'ACTIVATION', 'HIDDEN']

                    if is_input_a:
                        npu_data = scatter_matmul_input_a(data, input_info.dtype)
                        print(f"    Using matmul input A scatter (feature layout)")
                    else:
                        # Default to weight layout for B and any other matmul inputs
                        npu_data = pack_matmul_weights_b(data, input_info.dtype)
                        print(f"    Using matmul input B scatter (weight layout)")
                else:
                    # Fallback to elementwise
                    npu_data = scatter_to_npu_layout(data, input_info.shape, input_info.dtype)
            else:
                # Elementwise: use transposed feature layout
                npu_data = scatter_to_npu_layout(data, input_info.shape, input_info.dtype)

            # Debug: show first few elements
            print(f"    NPU layout (first 16): {npu_data[:16]}")

            # Write full NPU layout buffer to device
            npu_data_bytes = npu_data.tobytes()
            if len(npu_data_bytes) > buf_size:
                raise RuntimeError(
                    f"NPU layout buffer ({len(npu_data_bytes)} bytes) exceeds "
                    f"allocated buffer size ({buf_size} bytes) for tensor '{input_info.name}'. "
                    f"shape={input_info.shape}, dtype={input_info.dtype}"
                )
            mm[:len(npu_data_bytes)] = npu_data_bytes

            print(f"    -> DMA addr: 0x{dma_addr:x}, size: {buf_size}")

            # Sync to device
            executor.mem_sync(handle, 0, buf_size, RKNPU_MEM_SYNC_TO_DEVICE)

        # Allocate buffer for RegCmds and tasks
        regcmd_size = len(plan.regcmd_buffer)
        regcmd_handle = executor.mem_create(regcmd_size, flags=0x40b)
        executor.mem_map(regcmd_handle)

        task_size = len(plan.tasks) * ctypes.sizeof(RknpTask)
        task_handle = executor.mem_create(task_size, flags=0x40b)
        executor.mem_map(task_handle)

        # Write RegCmds to buffer with address patching
        regcmd_buf_data = executor.buffers[regcmd_handle]
        regcmd_mm = regcmd_buf_data[0]
        regcmd_dma = regcmd_buf_data[1]

        # Patch DMA addresses in RegCmds with actual addresses from driver
        import struct
        regcmd_list = list(struct.unpack('<' + 'Q' * (len(plan.regcmd_buffer) // 8), plan.regcmd_buffer))

        # Build mapping of allocator addresses to actual DMA addresses
        addr_map = {}
        for tensor_name, tensor_info in plan.tensors.items():
            if tensor_info.dma_addr is not None:
                handle = buf_handles[tensor_name]
                actual_dma_addr = executor.buffers[handle][1]  # dma_addr at index 1
                addr_map[tensor_info.dma_addr] = actual_dma_addr
                print(f"  Address patch: {tensor_name}: 0x{tensor_info.dma_addr:x} -> 0x{actual_dma_addr:x}")

        # Patch addresses in RegCmds
        for i, regcmd in enumerate(regcmd_list):
            value = (regcmd >> 16) & 0xFFFFFFFF
            if value in addr_map:
                new_value = addr_map[value]
                # Keep op and reg, replace value
                op = (regcmd >> 48) & 0xFFFF
                reg = regcmd & 0xFFFF
                regcmd_list[i] = (op << 48) | (new_value << 16) | reg

        # Pack and write RegCmds
        patched_regcmds = struct.pack('<' + 'Q' * len(regcmd_list), *regcmd_list)
        regcmd_mm[:len(patched_regcmds)] = patched_regcmds
        executor.mem_sync(regcmd_handle, 0, len(patched_regcmds), RKNPU_MEM_SYNC_TO_DEVICE)

        # Fill task structs
        task_buf_data = executor.buffers[task_handle]
        task_mm = task_buf_data[0]
        task_dma = task_buf_data[1]
        for i, task in enumerate(plan.tasks):
            t = RknpTask()
            t.enable_mask = task.enable_mask
            t.int_mask = task.int_mask
            t.int_clear = task.int_clear
            t.regcfg_amount = task.regcmd_count * 8  # Each regcmd is 8 bytes
            t.regcmd_addr = regcmd_dma  # Use the actual DMA address from mem_create

            offset = i * ctypes.sizeof(RknpTask)
            task_mm[offset:offset + ctypes.sizeof(RknpTask)] = bytes(t)

        executor.mem_sync(task_handle, 0, task_size, RKNPU_MEM_SYNC_TO_DEVICE)

        # Submit tasks
        for i, task in enumerate(plan.tasks):
            core_mask = task.core_mask if task.core_mask else 0x1
            print(f"  Submitting task {i}: op_type={task.op_type}, core_mask=0x{core_mask:x}")
            elapsed = executor.submit(task_handle, i, 1, core_mask=core_mask)

        # Determine operation type from first task (for output gathering)
        # Matmul tasks have 112 regcmds, elementwise has 73
        if len(plan.tasks) > 0:
            first_task = plan.tasks[0]
            if len(first_task.regcmds) == 112:
                output_op_type = 'matmul'
            elif len(first_task.regcmds) == 73:
                output_op_type = 'elementwise'
            else:
                output_op_type = 'elementwise'  # Default
        else:
            output_op_type = 'elementwise'

        # Gather output data from NPU layout
        outputs = {}
        for output_info in plan.outputs:
            handle = buf_handles[output_info.name]

            # Sync from device
            buf_data = executor.buffers[handle]
            mm, dma_addr, buf_size, _, obj_addr = buf_data[0], buf_data[1], buf_data[2], buf_data[3], buf_data[4]
            executor.mem_sync(handle, 0, buf_size, RKNPU_MEM_SYNC_FROM_DEVICE)

            # Read from mmap'd buffer
            # Matmul output is FP32 (4 bytes), elementwise output is FP16 (2 bytes)
            output_dtype = np.float32 if output_op_type == 'matmul' else np.float16
            npu_data_bytes = mm[:buf_size]
            npu_data = np.frombuffer(npu_data_bytes, dtype=output_dtype)

            print(f"  Raw output buffer (first 32 elements): {npu_data[:32]}")

            # Gather from NPU layout using correct operation type
            output_data = gather_from_npu_layout(npu_data, output_info.shape, output_info.dtype, op_type=output_op_type)
            outputs[output_info.name] = output_data

            print(f"  Output '{output_info.name}': DMA addr=0x{dma_addr:x}, shape={output_info.shape}")
            print(f"    Range: [{output_data.min():.6f}, {output_data.max():.6f}]")

        elapsed_ms = int((time.time() - start_time) * 1000)

        # Cleanup buffers
        for handle in buf_handles.values():
            executor.mem_destroy(handle)
        executor.mem_destroy(regcmd_handle)
        executor.mem_destroy(task_handle)

        # Reset and close device to prevent state pollution between tests
        executor.reset()
        executor.close()

        return ExecResult(
            success=True,
            elapsed_ms=elapsed_ms,
            tasks_completed=len(plan.tasks),
            error=None,
            output_data=outputs if outputs else None,
        )

    except Exception as e:
        import traceback
        traceback.print_exc()
        elapsed_ms = int((time.time() - start_time) * 1000)
        return ExecResult(
            success=False,
            elapsed_ms=elapsed_ms,
            tasks_completed=0,
            error=str(e),
        )
