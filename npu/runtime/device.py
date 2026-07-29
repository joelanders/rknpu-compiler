# SPDX-License-Identifier: GPL-3.0-or-later
"""Layer 0: DRM device management for the RK3588 NPU.

Wraps the Linux DRM ioctl interface to the rknpu kernel driver.
Provides device open/close, DMA buffer allocation, cache sync, task
submission, and NPU reset.

Ported from rknpu (GPL-3.0, Jasbir Matharu <jasjnuk@gmail.com>).
"""
import ctypes
import fcntl
import mmap
import os
import struct
import warnings

import numpy as np

from . import debug

# ---------------------------------------------------------------------------
# Memory type flags
# ---------------------------------------------------------------------------

MEM_NON_CONTIGUOUS = 1 << 0
MEM_CACHEABLE = 1 << 1
MEM_KERNEL_MAPPING = 1 << 3   # required for task buffers
MEM_UNKNOWN_BIT10 = 1 << 10   # used by official runtime

MEM_DEFAULT = MEM_NON_CONTIGUOUS | MEM_CACHEABLE | MEM_UNKNOWN_BIT10
MEM_TASK = MEM_DEFAULT | MEM_KERNEL_MAPPING

# ---------------------------------------------------------------------------
# IOMMU address limit
# ---------------------------------------------------------------------------
# The RK3588 NPU IOMMU does not map IOVAs at or above this address.
# DMA accesses to unmapped IOVAs cause the NPU to hang with a timeout.
# Discovered empirically: the last mapped 4KB page ends at 0xFFF3F000.
IOVA_LIMIT = 0xFFF3F000

# ---------------------------------------------------------------------------
# Sync direction flags
# ---------------------------------------------------------------------------

SYNC_TO_DEVICE = 1 << 0
SYNC_FROM_DEVICE = 1 << 1

# ---------------------------------------------------------------------------
# Job submission flags
# ---------------------------------------------------------------------------

JOB_PC = 1 << 0
JOB_NONBLOCK = 1 << 1
JOB_PINGPONG = 1 << 2
JOB_BLOCK = 0

# ---------------------------------------------------------------------------
# Core masks
# ---------------------------------------------------------------------------
# The rknpu driver only accepts a *contiguous* set of cores starting at core 0
# (single-core masks excepted).  0x5 (cores 0+2) and 0x6 (cores 1+2) return a
# bare EINVAL from the SUBMIT ioctl, which is easy to misread as a bug in the
# regcmds.  Reject them here with an explanation instead.
SINGLE_CORE_MASKS = (0x1, 0x2, 0x4)
VALID_CORE_MASKS = (0x1, 0x2, 0x4, 0x3, 0x7)


class CoreMaskWarning(UserWarning):
    """Raised when the requested core_mask cannot be honoured as asked.

    This hardware fails silently: a dependency chain split across cores
    returns zeros rather than an error.  Any reduction of the requested
    core_mask is therefore reported rather than applied quietly.
    """


def lowest_core(core_mask):
    """Return the single-core mask for the lowest core in *core_mask*."""
    return core_mask & -core_mask


def resolve_core_mask(core_mask, num_tasks, independent_tasks=False,
                      context=""):
    """Return the core_mask that may actually be used for this submit.

    The RK3588 NPU executes *all tasks belonging to one job sequentially on
    one core* (Mesa UAPI: "All tasks in the same job will be executed
    sequentially on the same core.").  The driver's ``subcore_task[]`` array
    is the mechanism for spreading *independent* tasks over cores — using it
    for a PC-chained dependency chain runs the consumer concurrently with the
    producer, which reads a zeroed intermediate buffer and yields exactly 0.0.

    Therefore:

    * ``num_tasks > 1`` and ``independent_tasks=False`` (the default, and the
      only case this compiler currently generates, since every multi-task
      submit group is PC-chained) → the whole run stays on **one** core.
    * ``num_tasks == 1`` under a multi-core mask → the driver would idle the
      other cores anyway; collapse to one core.
    * ``independent_tasks=True`` with more tasks than cores is the only case
      that keeps a multi-core mask.

    Every reduction is reported through :class:`CoreMaskWarning`.
    """
    if core_mask not in VALID_CORE_MASKS:
        raise ValueError(
            f"core_mask=0x{core_mask:x} is not supported by the rknpu driver. "
            f"Valid masks are 0x1/0x2/0x4 (a single core), 0x3 (cores 0+1) and "
            f"0x7 (all three cores).  Non-contiguous masks such as 0x5 and 0x6 "
            f"are rejected by SUBMIT with a bare EINVAL."
        )

    if core_mask in SINGLE_CORE_MASKS:
        return core_mask

    where = f" [{context}]" if context else ""

    if num_tasks > 1 and not independent_tasks:
        new_mask = lowest_core(core_mask)
        warnings.warn(
            f"core_mask 0x{core_mask:x} -> 0x{new_mask:x}{where}: a submit of "
            f"{num_tasks} PC-chained tasks must run on a single core.  All "
            f"tasks in one job execute sequentially on the same core; "
            f"distributing a dependency chain across cores runs the consumer "
            f"before the producer has written its output and silently returns "
            f"zeros.  Split the work into independent submit groups to use "
            f"more than one core.",
            CoreMaskWarning, stacklevel=3)
        return new_mask

    if num_tasks == 1:
        new_mask = lowest_core(core_mask)
        warnings.warn(
            f"core_mask 0x{core_mask:x} -> 0x{new_mask:x}{where}: a single-task "
            f"submit occupies one core; the driver times out if a core in the "
            f"mask is left idle.",
            CoreMaskWarning, stacklevel=3)
        return new_mask

    # independent_tasks and num_tasks > 1: we may keep multiple cores, but no
    # core in the mask is allowed to be idle.
    active = [i for i in range(3) if core_mask & (1 << i)]
    if num_tasks < len(active):
        new_mask = sum(1 << c for c in active[:num_tasks])
        warnings.warn(
            f"core_mask 0x{core_mask:x} -> 0x{new_mask:x}{where}: only "
            f"{num_tasks} independent tasks to spread over {len(active)} "
            f"cores; the driver times out if a core in the mask is idle.",
            CoreMaskWarning, stacklevel=3)
        return new_mask

    return core_mask

# ---------------------------------------------------------------------------
# Action types
# ---------------------------------------------------------------------------

ACT_RESET = 6

# ---------------------------------------------------------------------------
# DRM constants
# ---------------------------------------------------------------------------

_DRM_BASE = 0x64          # ord('d')
_DRM_COMMAND_BASE = 0x40

# RKNPU ioctl command numbers (offsets from DRM_COMMAND_BASE)
_NR_ACTION = 0x00
_NR_SUBMIT = 0x01
_NR_MEM_CREATE = 0x02
_NR_MEM_MAP = 0x03
_NR_MEM_DESTROY = 0x04
_NR_MEM_SYNC = 0x05

# ---------------------------------------------------------------------------
# Kernel ioctl structs
# ---------------------------------------------------------------------------


class RknpuTask(ctypes.Structure):
    """Task descriptor passed to the NPU via DMA."""
    _pack_ = 1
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


class RknpuSubcoreTask(ctypes.Structure):
    _fields_ = [
        ("task_start", ctypes.c_uint32),
        ("task_number", ctypes.c_uint32),
    ]


class RknpuSubmit(ctypes.Structure):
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
        ("subcore_task", RknpuSubcoreTask * 5),
    ]


class _RknpuMemCreate(ctypes.Structure):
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


class _RknpuMemMap(ctypes.Structure):
    _fields_ = [
        ("handle", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("offset", ctypes.c_uint64),
    ]


class _RknpuMemDestroy(ctypes.Structure):
    _fields_ = [
        ("handle", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("obj_addr", ctypes.c_uint64),
    ]


class _RknpuMemSync(ctypes.Structure):
    _fields_ = [
        ("flags", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("obj_addr", ctypes.c_uint64),
        ("offset", ctypes.c_uint64),
        ("size", ctypes.c_uint64),
    ]


class _RknpuAction(ctypes.Structure):
    _fields_ = [
        ("flags", ctypes.c_uint32),
        ("value", ctypes.c_uint32),
    ]


class _DrmVersion(ctypes.Structure):
    """struct drm_version — used to identify the DRM driver."""
    _fields_ = [
        ("version_major", ctypes.c_int),
        ("version_minor", ctypes.c_int),
        ("version_patchlevel", ctypes.c_int),
        ("name_len", ctypes.c_size_t),
        ("name", ctypes.c_void_p),
        ("date_len", ctypes.c_size_t),
        ("date", ctypes.c_void_p),
        ("desc_len", ctypes.c_size_t),
        ("desc", ctypes.c_void_p),
    ]


# ---------------------------------------------------------------------------
# ioctl command numbers (precomputed)
# ---------------------------------------------------------------------------

def _ioctl_cmd(nr, struct_cls):
    """Compute an ``_IOWR('d', nr, type)`` DRM ioctl command number."""
    return (3 << 30) | (ctypes.sizeof(struct_cls) << 16) | (_DRM_BASE << 8) | nr


_CMD_VERSION = _ioctl_cmd(0x00, _DrmVersion)
_CMD_ACTION = _ioctl_cmd(_DRM_COMMAND_BASE + _NR_ACTION, _RknpuAction)
_CMD_SUBMIT = _ioctl_cmd(_DRM_COMMAND_BASE + _NR_SUBMIT, RknpuSubmit)
_CMD_MEM_CREATE = _ioctl_cmd(_DRM_COMMAND_BASE + _NR_MEM_CREATE, _RknpuMemCreate)
_CMD_MEM_MAP = _ioctl_cmd(_DRM_COMMAND_BASE + _NR_MEM_MAP, _RknpuMemMap)
_CMD_MEM_DESTROY = _ioctl_cmd(_DRM_COMMAND_BASE + _NR_MEM_DESTROY, _RknpuMemDestroy)
_CMD_MEM_SYNC = _ioctl_cmd(_DRM_COMMAND_BASE + _NR_MEM_SYNC, _RknpuMemSync)


# ---------------------------------------------------------------------------
# Buffer
# ---------------------------------------------------------------------------

class Buffer:
    """An IOMMU-mapped DMA buffer visible to both CPU and NPU.

    Attributes
    ----------
    handle : int
        Kernel buffer handle.
    obj_addr : int
        Kernel object address (used for sync / destroy ioctls).
    dma_addr : int
        32-bit IOMMU address the NPU sees.
    size : int
        Buffer size in bytes.
    """

    __slots__ = ("handle", "obj_addr", "dma_addr", "size", "_mmap")

    def __init__(self, handle=0, obj_addr=0, dma_addr=0, size=0, mapped=None):
        self.handle = handle
        self.obj_addr = obj_addr
        self.dma_addr = dma_addr
        self.size = size
        self._mmap = mapped

    @property
    def valid(self):
        return self.handle != 0 and self._mmap is not None

    def as_np(self, dtype=np.uint8, count=-1):
        """Return a writable numpy array viewing the mapped memory."""
        return np.frombuffer(self._mmap, dtype=dtype, count=count)

    def zero(self, nbytes=None):
        """Zero (part of) the buffer."""
        n = nbytes if nbytes is not None else self.size
        self._mmap[:n] = bytes(n)

    def write_bytes(self, data, offset=0):
        """Write raw bytes into the buffer."""
        self._mmap[offset:offset + len(data)] = data


# ---------------------------------------------------------------------------
# Mock Buffer (for DRY_RUN mode)
# ---------------------------------------------------------------------------

class MockBuffer:
    """A fake DMA buffer for dry-run mode.

    Mimics Buffer API but doesn't require actual hardware.
    Uses a bytearray for backing storage.
    """

    __slots__ = ("handle", "obj_addr", "dma_addr", "size", "_data", "_mock_addr_counter")

    # Class-level counter for generating unique fake DMA addresses
    _next_dma_addr = 0xffff0000

    def __init__(self, size=0):
        self.size = size
        self._data = bytearray(size)
        # Generate a fake DMA address
        self.dma_addr = MockBuffer._next_dma_addr
        MockBuffer._next_dma_addr -= 0x1000  # Allocate in 4KB chunks
        self.handle = 1  # Fake handle
        self.obj_addr = 0xffff000000000000  # Fake object address

    @property
    def valid(self):
        return True

    def _get_mmap(self):
        """Provide mmap-like interface for compatibility."""
        # Return memoryview of the data
        return memoryview(self._data)

    def _set_mmap(self, value):
        """Allow setting _mmap to None for cleanup compatibility."""
        pass  # Ignore, we don't need to cleanup

    _mmap = property(_get_mmap, _set_mmap)

    def as_np(self, dtype=np.uint8, count=-1):
        """Return a writable numpy array viewing the data."""
        return np.frombuffer(self._data, dtype=dtype, count=count)

    def zero(self, nbytes=None):
        """Zero (part of) the buffer."""
        n = nbytes if nbytes is not None else self.size
        self._data[:n] = bytes(n)

    def write_bytes(self, data, offset=0):
        """Write raw bytes into the buffer."""
        self._data[offset:offset + len(data)] = data


# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------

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

    return fd


class Device:
    """Handle to the RK3588 NPU via the rknpu DRM driver.

    Usage::

        dev = Device()
        buf = dev.alloc(4096)
        dev.sync_to_device(buf)
        dev.free(buf)
        dev.close()

    DRY_RUN Mode:
        Set RKNPU_DRY_RUN=1 environment variable to enable dry-run mode.
        In dry-run mode, no actual hardware operations are performed.
    """

    def __init__(self):
        self.dry_run = debug.DRY_RUN
        if self.dry_run:
            print(f"\033[93m[Device] DRY_RUN MODE: No actual hardware operations will be performed\033[0m")
            self.fd = -1  # No real device
        else:
            self.fd = self._find_device()
            if self.fd < 0:
                raise RuntimeError("Could not find an rknpu DRM device")

    # -- device discovery --------------------------------------------------

    @staticmethod
    def _find_device():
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

    # -- buffer management -------------------------------------------------

    def alloc(self, size, flags=MEM_DEFAULT, core_mask=0):
        """Allocate a DMA buffer and mmap it into user space.

        Returns a :class:`Buffer` (check ``.valid`` on failure).
        """
        if self.dry_run:
            # Dry-run mode: use mock buffer
            buf = MockBuffer(size=size)
            debug.log_alloc(buf)
            return buf

        buf = self._alloc_raw(size, flags, core_mask)

        # If the buffer's usable range exceeds the IOMMU limit, pad the
        # allocation so the kernel places it at a lower IOVA base.
        if buf.dma_addr + size > IOVA_LIMIT:
            padding = (buf.dma_addr + size) - IOVA_LIMIT
            padding = (padding + 0xFFF) & ~0xFFF  # round up to page
            self.free(buf)
            buf = self._alloc_raw(size + padding, flags, core_mask)

        debug.log_alloc(buf)
        return buf

    def _alloc_raw(self, size, flags, core_mask=0):
        """Low-level DMA buffer allocation (no IOVA limit check)."""
        # Step 1: create kernel DMA memory.
        mc = _RknpuMemCreate(flags=flags, size=size)
        mc.core_mask = core_mask
        try:
            fcntl.ioctl(self.fd, _CMD_MEM_CREATE, mc)
        except OSError as exc:
            raise RuntimeError(f"MEM_CREATE failed (size={size}): {exc}") from exc

        handle = mc.handle
        obj_addr = mc.obj_addr
        dma_addr = int(mc.dma_addr) & 0xFFFFFFFF  # 32-bit IOMMU address

        # Step 2: get mmap offset.
        mm = _RknpuMemMap(handle=handle)
        try:
            fcntl.ioctl(self.fd, _CMD_MEM_MAP, mm)
        except OSError as exc:
            self._destroy_handle(handle, obj_addr)
            raise RuntimeError(f"MEM_MAP failed: {exc}") from exc

        # Step 3: mmap into user space.
        try:
            mapped = mmap.mmap(
                self.fd, size,
                flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
                offset=mm.offset,
            )
        except OSError as exc:
            self._destroy_handle(handle, obj_addr)
            raise RuntimeError(f"mmap failed: {exc}") from exc

        return Buffer(
            handle=handle,
            obj_addr=obj_addr,
            dma_addr=dma_addr,
            size=size,
            mapped=mapped,
        )

    def free(self, buf):
        """Free a DMA buffer."""
        # Don't call _mmap.close() explicitly — numpy views created by
        # as_np() hold references to the mmap and would cause
        # "cannot close exported pointers exist".  Setting to None drops
        # our reference; the GC will unmap once all views are collected.
        buf._mmap = None
        if buf.handle != 0 and not self.dry_run:
            self._destroy_handle(buf.handle, buf.obj_addr)
            buf.handle = 0

    def _destroy_handle(self, handle, obj_addr):
        if self.dry_run:
            # Skip actual hardware operation
            return
        md = _RknpuMemDestroy(handle=handle, obj_addr=obj_addr)
        try:
            fcntl.ioctl(self.fd, _CMD_MEM_DESTROY, md)
        except OSError:
            pass

    # -- cache sync --------------------------------------------------------

    def sync_to_device(self, buf, label="", offset=0, size=None):
        """Flush CPU caches so the NPU sees the latest data.

        Args:
            buf: Buffer to sync.
            label: Debug label.
            offset: Byte offset within buffer (default 0 = start).
            size: Number of bytes to sync (default None = entire buffer).
        """
        if buf.obj_addr == 0:
            return
        sync_size = size if size is not None else buf.size
        debug.log_sync_to_device(buf, label)
        if self.dry_run:
            return
        ms = _RknpuMemSync(flags=SYNC_TO_DEVICE, obj_addr=buf.obj_addr,
                           offset=offset, size=sync_size)
        try:
            fcntl.ioctl(self.fd, _CMD_MEM_SYNC, ms)
        except OSError as exc:
            raise RuntimeError(f"SYNC_TO_DEVICE failed: {exc}") from exc

    def sync_from_device(self, buf, label="", offset=0, size=None):
        """Invalidate CPU caches so the CPU sees NPU-written data.

        Args:
            buf: Buffer to sync.
            label: Debug label.
            offset: Byte offset within buffer (default 0 = start).
            size: Number of bytes to sync (default None = entire buffer).
        """
        if buf.obj_addr == 0:
            return
        sync_size = size if size is not None else buf.size
        if self.dry_run:
            debug.log_sync_from_device(buf, label)
            return
        ms = _RknpuMemSync(flags=SYNC_FROM_DEVICE, obj_addr=buf.obj_addr,
                           offset=offset, size=sync_size)
        try:
            fcntl.ioctl(self.fd, _CMD_MEM_SYNC, ms)
        except OSError:
            pass  # match C behaviour: sync_from_device ignores errors
        debug.log_sync_from_device(buf, label)

    # -- task submission ---------------------------------------------------

    def submit(self, task_buf, core_mask, num_tasks=1, task_start=0,
               flags=None, timeout=1000, independent_tasks=False):
        """Submit a task to the NPU.

        Parameters
        ----------
        task_buf : Buffer
            Buffer containing ``RknpuTask`` struct(s), allocated with ``MEM_TASK``.
        core_mask : int
            1=core0, 2=core1, 4=core2, 3=cores 0+1, 7=all three.  Any other
            value raises ``ValueError``: the driver rejects non-contiguous
            masks (0x5, 0x6) with a bare ``EINVAL``.
        num_tasks : int
            Number of ``RknpuTask`` entries in the buffer.
        task_start : int
            Index of the first task in the buffer (default 0).
        flags : int or None
            Submit flags.  ``None`` → ``JOB_PC | JOB_BLOCK | JOB_PINGPONG``.
        timeout : int
            Timeout in milliseconds (default 1000).
        independent_tasks : bool
            ``True`` only if the ``num_tasks`` tasks in this submit have **no
            data dependency on each other** and may therefore be spread over
            several cores.  Defaults to ``False`` — every multi-task submit
            this compiler builds is a PC chain, and splitting a PC chain
            across cores silently produces zeros (see
            :func:`resolve_core_mask`).  A dependent run is forced onto a
            single core, with a :class:`CoreMaskWarning`.
        """
        core_mask = resolve_core_mask(
            core_mask, num_tasks, independent_tasks=independent_tasks,
            context=f"submit task_start={task_start} num_tasks={num_tasks}")

        sub = RknpuSubmit()
        sub.flags = flags if flags is not None else (JOB_PC | JOB_BLOCK | JOB_PINGPONG)
        sub.timeout = timeout
        sub.task_start = task_start
        sub.task_number = num_tasks
        sub.task_counter = 0
        sub.task_obj_addr = task_buf.obj_addr
        sub.task_base_addr = 0
        sub.core_mask = core_mask
        sub.fence_fd = -1

        # Clear subcore_task entries.
        for i in range(5):
            sub.subcore_task[i].task_start = 0
            sub.subcore_task[i].task_number = 0

        # Assign tasks to cores.
        #
        # The kernel driver (rknpu_job.c) uses different subcore_task indices
        # depending on how many cores are active (use_core_num):
        #   1 or 2 cores: subcore_task[core_index]        (indices 0..1)
        #   3 cores:      subcore_task[core_index + 2]    (indices 2..4)
        if core_mask in SINGLE_CORE_MASKS:
            # Single core: use_core_num=1, driver reads subcore_task[core_idx].
            # All num_tasks tasks run sequentially on this one core, which is
            # what a PC chain requires.
            core_idx = {1: 0, 2: 1, 4: 2}[core_mask]
            sub.subcore_task[core_idx].task_start = task_start
            sub.subcore_task[core_idx].task_number = num_tasks
        else:
            # Multi-core: distribute *independent* tasks across active cores.
            # resolve_core_mask() guarantees we only get here with
            # independent_tasks=True and num_tasks >= len(active), so no core
            # is left idle and no dependency chain is being split.
            active = [i for i in range(3) if core_mask & (1 << i)]
            count = len(active)
            per_core = num_tasks // count
            remainder = num_tasks % count
            # Kernel quirk: for 3-core mode the driver reads
            # subcore_task[core_index + 2], so we must write to indices 2..4.
            idx_offset = 2 if count == 3 else 0
            offset = task_start
            for i, core_idx in enumerate(active):
                n = per_core + (1 if i < remainder else 0)
                sub.subcore_task[core_idx + idx_offset].task_start = offset
                sub.subcore_task[core_idx + idx_offset].task_number = n
                offset += n

        # Log before submitting
        task_bytes = bytes(task_buf._mmap[:task_buf.size])
        debug.log_submit(sub, task_bytes, core_mask)

        if self.dry_run:
            # Skip actual hardware submission
            print(f"\033[93m[Device] DRY_RUN: Skipping submit to NPU (core_mask=0x{core_mask:x})\033[0m")
            return 0

        try:
            fcntl.ioctl(self.fd, _CMD_SUBMIT, sub)
        except OSError as exc:
            # Auto-reset on timeout to avoid cascading failures.
            self.reset()
            raise RuntimeError(
                f"SUBMIT failed (core_mask=0x{core_mask:x}): {exc}"
            ) from exc

        return sub.hw_elapse_time

    # -- reset / close -----------------------------------------------------

    def reset(self):
        """Reset the NPU."""
        debug.log_reset()
        if self.dry_run:
            # Skip actual hardware reset
            print(f"\033[93m[Device] DRY_RUN: Skipping NPU reset\033[0m")
            return
        act = _RknpuAction(flags=ACT_RESET)
        try:
            fcntl.ioctl(self.fd, _CMD_ACTION, act)
        except OSError:
            pass

    def close(self):
        """Close the DRM device."""
        if self.fd >= 0:
            self.reset()
            os.close(self.fd)
            self.fd = -1

    def __del__(self):
        if hasattr(self, "fd") and self.fd >= 0:
            self.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
