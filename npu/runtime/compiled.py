# SPDX-License-Identifier: GPL-3.0-or-later
"""CompiledModel: pre-compiled NPU model with persistent device buffers.

Allocates ONE DMA buffer for all tensors, pre-patches regcmds, and
pre-builds task structs at compile time.  Per-inference only scatters
new activations, zeros outputs, syncs, submits, and gathers.
"""

import ctypes
import os
import struct
import sys
import time

import numpy as np

from .device import Device, MEM_TASK, MEM_DEFAULT, RknpuTask
from .exec_plan import ExecPlan, ExecPlanBuilder, TensorInfo, apply_pc_chaining
from ..lowering.lower import LoweringPass
from ..npu.allocator import Allocator
from ..npu.regcmd_gen import RegCmdGenerator

# rknpu-py layout helpers (loaded lazily)
sys.path.insert(0, os.path.expanduser('~/code/rknpu-py'))
from rknpu.compute import _scatter_to_feature, _gather_from_feature
from .weight_pack import pack_weight
from .scatter_gather import (scatter_conv2d_feature, scatter_conv2d_residual,
                             scatter_elementwise, gather_conv2d_output,
                             gather_pool_output, gather_elementwise)

from ..npu.alignment import align_up as _align_up, pad_m as _pad_m

BASE = 0xDEAD0000  # Allocator base address (must not collide with HW config values like 0x108202C0)


class _BufferView:
    """Lightweight view into a sub-region of a Buffer's mmap.

    Implements the ``as_np()`` interface expected by rknpu-py layout
    functions (pack_weights_fp16, _scatter_to_feature).
    """
    __slots__ = ('_mmap', '_offset', 'size')

    def __init__(self, mmap_obj, offset, size):
        self._mmap = mmap_obj
        self._offset = offset
        self.size = size

    def as_np(self, dtype=np.uint8, count=-1):
        return np.frombuffer(self._mmap, dtype=dtype, count=count,
                             offset=self._offset)


class CompiledModel:
    """Pre-compiled NPU model with persistent device buffers.

    Compiles the graph once, allocates 3 DMA buffers total (one for all
    tensors, one for regcmds, one for task structs), and reuses them
    across inference calls.

    Usage::

        model = CompiledModel(graph, weights={"W1": w1, "W2": w2})
        out = model(input=x)          # first inference
        out = model(input=x_new)      # reuses everything
        model.close()

    Or as a context manager::

        with CompiledModel(graph, weights={"W1": w1}) as model:
            out = model(input=x)
    """

    def __init__(self, graph, weights=None, precision="float16",
                 core_mask=0x1, trace=False, task_transform=None):
        """Compile graph and allocate persistent device buffers.

        Args:
            graph: OpGraph to compile.
            weights: Dict mapping weight tensor name to numpy array.
            precision: Default precision for lowering (default "float16").
            core_mask: NPU cores to use (0x1=core0, 0x7=all).
            trace: Enable execution tracing (or set RKNPU_TRACE=1).
            task_transform: Optional callable(task) applied to each AbstractTask
                after lowering but before plan building.
        """
        if weights is None:
            weights = {}

        self.core_mask = core_mask
        self.trace = trace or os.environ.get('RKNPU_TRACE', '0') == '1'
        self._closed = False

        # ------------------------------------------------------------------
        # 1. Compile graph → ExecPlan
        # ------------------------------------------------------------------
        npu_graph = LoweringPass(default_precision=precision).run(graph)
        if task_transform is not None:
            for task in npu_graph.tasks:
                task_transform(task)
        total_size = Allocator(base_addr=BASE).allocate(npu_graph)
        plan = ExecPlanBuilder(base_addr=BASE).build(
            npu_graph, RegCmdGenerator(base_addr=BASE))

        self._plan = plan
        self._total_size = total_size

        # ------------------------------------------------------------------
        # 2. Build tensor offset / size maps
        # ------------------------------------------------------------------
        self.tensor_offsets = {}   # name → byte offset into self.mem
        self.tensor_sizes = {}     # name → size in bytes
        self.tensor_infos = {}     # name → TensorInfo

        for name, tinfo in plan.tensors.items():
            self.tensor_offsets[name] = tinfo.dma_addr - BASE
            self.tensor_sizes[name] = tinfo.size_bytes
            self.tensor_infos[name] = tinfo

        # Classify tensors
        self._weight_names = plan.metadata.get('weight_tensors', set())
        self._matmul_outputs = plan.metadata.get('matmul_outputs', set())
        self._input_names = [t.name for t in plan.inputs]
        self._output_names = [t.name for t in plan.outputs]
        self._activation_names = [
            n for n in self._input_names if n not in self._weight_names
        ]

        # Store input/output shapes for scatter/gather
        self._input_infos = {t.name: t for t in plan.inputs}
        self._output_infos = {t.name: t for t in plan.outputs}

        # Conv2d metadata
        self._conv2d_weight_meta = plan.metadata.get('conv2d_weight_meta', {})
        self._conv2d_input_meta = plan.metadata.get('conv2d_input_meta', {})
        self._conv2d_output_meta = plan.metadata.get('conv2d_output_meta', {})
        self._conv2d_bias_meta = plan.metadata.get('conv2d_bias_meta', {})
        self._conv2d_residual_meta = plan.metadata.get('conv2d_residual_meta', {})
        # Maps output_name → residual_input_name for software residual add
        self._software_residual_map = plan.metadata.get('software_residual_map', {})

        # MaxPool metadata
        self._pool_input_meta = plan.metadata.get('pool_input_meta', {})
        self._pool_output_meta = plan.metadata.get('pool_output_meta', {})

        # ------------------------------------------------------------------
        # 3. Check for N-tiling (not supported in compiled path)
        # ------------------------------------------------------------------
        has_ntile = any(
            plan.metadata.get(f'task_{i}', {}).get('is_ntile', False)
            for i in range(len(plan.tasks))
            if isinstance(plan.metadata.get(f'task_{i}', {}), dict)
        )
        if has_ntile:
            raise NotImplementedError(
                "CompiledModel does not support N-tiled graphs (N > 8192). "
                "Use Executor for N-tiled models."
            )

        # ------------------------------------------------------------------
        # 4. Allocate 3 device buffers
        # ------------------------------------------------------------------
        self.device = Device()
        self._trace_log('INIT', f"Opened NPU device (fd={self.device.fd})")

        # ONE buffer for all tensors
        self.mem = self.device.alloc(total_size)
        self._trace_log('ALLOC', f"tensor_buf  {total_size}B  dma@0x{self.mem.dma_addr:x}")

        # RegCmd buffer
        regcmd_size = len(plan.regcmd_buffer)
        self.regcmd_buf = self.device.alloc(regcmd_size)
        self._trace_log('ALLOC', f"regcmd_buf  {regcmd_size}B  dma@0x{self.regcmd_buf.dma_addr:x}")

        # Task struct buffer
        num_tasks = len(plan.tasks)
        task_struct_size = ctypes.sizeof(RknpuTask)
        self.task_buf = self.device.alloc(num_tasks * task_struct_size, flags=MEM_TASK)
        self._trace_log('ALLOC', f"task_buf  {num_tasks}×{task_struct_size}B  dma@0x{self.task_buf.dma_addr:x}")

        # ------------------------------------------------------------------
        # 5. Patch regcmds with base-offset transform
        # ------------------------------------------------------------------
        dma_base = self.mem.dma_addr
        regcmd_array = self.regcmd_buf.as_np(np.uint64,
                                              count=plan.total_regcmds)
        raw = np.frombuffer(plan.regcmd_buffer, dtype=np.uint64)

        for i in range(len(raw)):
            r = int(raw[i])
            value = (r >> 16) & 0xFFFFFFFF
            if BASE <= value < BASE + total_size:
                real = dma_base + (value - BASE)
                block_id = (r >> 48) & 0xFFFF
                offset = r & 0xFFFF
                regcmd_array[i] = (block_id << 48) | ((real & 0xFFFFFFFF) << 16) | offset
            else:
                regcmd_array[i] = r

        self._trace_log('PATCH', f"{plan.total_regcmds} regcmds patched (base-offset)")

        # ------------------------------------------------------------------
        # 6. PC-chain consecutive tasks
        # ------------------------------------------------------------------
        if num_tasks > 1:
            apply_pc_chaining(plan, regcmd_array, self.regcmd_buf.dma_addr)

        # Upload regcmds
        self.device.sync_to_device(self.regcmd_buf)

        # ------------------------------------------------------------------
        # 7. Build task structs
        # ------------------------------------------------------------------
        for i, hw_task in enumerate(plan.tasks):
            meta = plan.metadata.get(f'task_{i}', {})
            regcmd_offset = meta.get('regcmd_offset', 0) if isinstance(meta, dict) else 0

            ts = RknpuTask()
            ts.flags = 0
            ts.op_idx = 0
            ts.enable_mask = hw_task.enable_mask
            ts.int_mask = hw_task.int_mask
            ts.int_clear = hw_task.int_clear
            ts.int_status = 0
            ts.regcfg_amount = len(hw_task.regcmds) - 4  # minus PC tail
            ts.regcmd_addr = self.regcmd_buf.dma_addr + regcmd_offset * 8

            self.task_buf.write_bytes(bytes(ts), offset=i * task_struct_size)
            self._trace_log('TASK', f"task_{i}  enable=0x{hw_task.enable_mask:04x}  "
                            f"regcmds={len(hw_task.regcmds)}  "
                            f"regcmd_addr=0x{ts.regcmd_addr:x}")

        self.device.sync_to_device(self.task_buf)
        self._num_tasks = num_tasks

        # ------------------------------------------------------------------
        # 8. Pack weights into tensor buffer
        # ------------------------------------------------------------------
        for wname, wdata in weights.items():
            if wname not in self.tensor_offsets:
                raise ValueError(f"Weight tensor '{wname}' not found in graph. "
                                 f"Available: {list(self.tensor_offsets.keys())}")
            buf_view = self._tensor_buf_view(wname)
            info = self.tensor_infos[wname]
            desc = pack_weight(buf_view, wdata, wname,
                               self._conv2d_weight_meta, self._conv2d_bias_meta,
                               info.shape)
            if desc:
                self._trace_log('PACK', f"'{wname}'  {desc}")

        # Upload entire tensor buffer (weights are now in place)
        self.device.sync_to_device(self.mem)
        self._trace_log('SYNC', f"tensor_buf synced to device  {total_size}B")

        # ------------------------------------------------------------------
        # 9. Pre-compute scatter/gather metadata per tensor
        # ------------------------------------------------------------------
        self._scatter_meta = {}  # name → (type, ...)
        for name in self._activation_names:
            info = self._input_infos[name]
            if name in self._conv2d_residual_meta:
                # Residual: [H_out, W_out, N] → FP16 [N_al/8, M_pad, 1, 8]
                N_r, H_out, W_out, N_al, M_pad = self._conv2d_residual_meta[name]
                self._scatter_meta[name] = ('conv2d_residual', N_r, H_out, W_out, N_al, M_pad)
            elif name in self._pool_input_meta:
                # Pool input: same spatial layout as conv2d feature
                C_in, H_in, W_in, C_al = self._pool_input_meta[name]
                self._scatter_meta[name] = ('conv2d', C_in, H_in, W_in, C_al)
            elif name in self._conv2d_input_meta:
                # Conv2d input: [H, W, C] → spatial layout [C_aligned/8, H, W, 8]
                C_in, H_in, W_in, C_al = self._conv2d_input_meta[name]
                self._scatter_meta[name] = ('conv2d', C_in, H_in, W_in, C_al)
            elif len(info.shape) == 2:
                # Check if this tensor feeds an elementwise task
                if info.dtype == 'elementwise':
                    H, C = info.shape
                    H_al = _align_up(H, 8)
                    self._scatter_meta[name] = ('ew', H, C, H_al, 8)
                else:
                    M, K = info.shape
                    K_al = _align_up(K, 32)
                    Mp = _pad_m(M)
                    self._scatter_meta[name] = ('matmul', M, K, K_al, Mp)

        self._gather_meta = {}  # name → (op_type, ...)
        for name in self._output_names:
            info = self._output_infos[name]
            if name in self._pool_output_meta:
                # Pool output: spatial [C_al/8, H_out, W_out, 8] → [H_out, W_out, C]
                C_pool, H_out, W_out, C_al = self._pool_output_meta[name]
                self._gather_meta[name] = ('pool', C_pool, H_out, W_out, C_al)
            elif name in self._conv2d_output_meta:
                # Conv2d output: FP16 [N_aligned/8, M_padded, 1, 8]
                meta = self._conv2d_output_meta[name]
                N_conv, H_out, W_out, N_al, M_pad = meta[0], meta[1], meta[2], meta[3], meta[4]
                mode = meta[5] if len(meta) > 5 else 6
                self._gather_meta[name] = ('conv2d', N_conv, H_out, W_out, N_al, M_pad)
            elif len(info.shape) == 2:
                if name in self._matmul_outputs:
                    M, N = info.shape
                    Mp = _pad_m(M)
                    N_al = _align_up(N, 16)
                    self._gather_meta[name] = ('matmul', M, N, N_al, Mp, 4)
                else:
                    H, C = info.shape
                    H_al = _align_up(H, 8)
                    self._gather_meta[name] = ('ew', H, C, C, H_al, 8)

        # Pre-compute sync regions: only need to flush input regions to
        # device and invalidate output regions from device.  Intermediate
        # tensors stay in DMA memory — the NPU writes them before reading.
        self._input_sync_regions = []  # (offset, size) for sync_to_device
        for name in self._activation_names:
            if name in self.tensor_offsets:
                off = self.tensor_offsets[name]
                sz = self.tensor_sizes[name]
                self._input_sync_regions.append((off, sz))
        self._output_sync_regions = []  # (offset, size) for sync_from_device
        for name in self._output_names:
            if name in self.tensor_offsets:
                off = self.tensor_offsets[name]
                sz = self.tensor_sizes[name]
                self._output_sync_regions.append((off, sz))

        self._trace_log('READY', f"{num_tasks} tasks, {len(self.tensor_offsets)} tensors, "
                        f"{len(self._activation_names)} activations, "
                        f"{len(self._output_names)} outputs")

    # ------------------------------------------------------------------
    # Per-inference call
    # ------------------------------------------------------------------

    def __call__(self, **inputs):
        """Run inference with given activation inputs.

        Args:
            **inputs: Keyword arguments mapping tensor name to numpy array.

        Returns:
            Dict mapping output tensor name to numpy array (float32).
        """
        if self._closed:
            raise RuntimeError("CompiledModel is closed")

        start = time.time()

        # 1. Scatter activation inputs (skip weights — already packed)
        for name, data in inputs.items():
            if name not in self.tensor_offsets:
                raise ValueError(f"Unknown input tensor '{name}'. "
                                 f"Expected: {self._activation_names}")
            data_fp16 = data if data.dtype == np.float16 else data.astype(np.float16)
            meta = self._scatter_meta.get(name)
            if meta is None:
                continue

            buf_view = self._tensor_np(name, np.float16)
            if meta[0] == 'conv2d_residual':
                _, N_r, H_out, W_out, N_al, M_pad = meta
                scatter_conv2d_residual(buf_view, data_fp16, N_r, H_out, W_out, N_al, M_pad)
            elif meta[0] == 'conv2d':
                _, C_in, H_in, W_in, C_al = meta
                scatter_conv2d_feature(buf_view, data_fp16, C_in, H_in, W_in, C_al)
            elif meta[0] == 'matmul':
                _, M, K, K_al, Mp = meta
                _scatter_to_feature(buf_view, data_fp16, M, K, K_al, Mp, 8)
            elif meta[0] == 'ew':
                _, H, C, H_al, C2 = meta
                scatter_elementwise(buf_view, data_fp16, H, C, H_al)

        # 2. Sync only input regions to device (not the entire buffer).
        # Weights are synced once at compile time and don't change.
        # Intermediate tensors are written by the NPU before being read.
        for off, sz in self._input_sync_regions:
            self.device.sync_to_device(self.mem, offset=off, size=sz)

        # 3. Submit (single ioctl — all tasks PC-chained)
        hw_ns = self.device.submit(
            self.task_buf,
            core_mask=self.core_mask,
            num_tasks=self._num_tasks,
            task_start=0,
        )
        self._last_hw_ns = hw_ns or 0
        self._trace_log('SUBMIT', f"{self._num_tasks} tasks  hw_elapsed={self._last_hw_ns/1e6:.3f}ms")

        # 4. Sync only output regions from device
        for off, sz in self._output_sync_regions:
            self.device.sync_from_device(self.mem, offset=off, size=sz)

        # 5. Gather outputs
        outputs = {}
        for name in self._output_names:
            meta = self._gather_meta.get(name)
            if meta is None:
                continue

            if meta[0] == 'pool':
                _, C_pool, H_out, W_out, C_al = meta
                npu_data = self._tensor_np(name, np.float16)
                outputs[name] = gather_pool_output(npu_data, C_pool, H_out, W_out, C_al)
            elif meta[0] == 'conv2d':
                _, N_conv, H_out, W_out, N_al, M_pad = meta
                npu_data = self._tensor_np(name, np.float16)
                outputs[name] = gather_conv2d_output(npu_data, N_conv, H_out, W_out, N_al, M_pad)
            elif meta[0] == 'matmul':
                _, M, N, N_al, Mp, C2 = meta
                out = self._tensor_np(name, np.float32)
                outputs[name] = _gather_from_feature(out, M, N, N_al, Mp, C2)
            elif meta[0] == 'ew':
                _, H, C, C_al, H_al, C2 = meta
                npu_data = self._tensor_np(name, np.float16)
                outputs[name] = gather_elementwise(npu_data, H, C, H_al)

        total_ms = (time.time() - start) * 1000
        self._trace_log('DONE', f"inference done  {total_ms:.1f}ms")

        return outputs

    # ------------------------------------------------------------------
    # Tensor access helpers
    # ------------------------------------------------------------------

    def _tensor_np(self, name, dtype):
        """Return a numpy view into the DMA buffer for tensor *name*."""
        offset = self.tensor_offsets[name]
        size = self.tensor_sizes[name]
        count = size // np.dtype(dtype).itemsize
        return np.frombuffer(self.mem._mmap, dtype=dtype,
                             count=count, offset=offset)

    def _tensor_buf_view(self, name):
        """Return a _BufferView (has .as_np()) for rknpu-py functions."""
        offset = self.tensor_offsets[name]
        size = self.tensor_sizes[name]
        return _BufferView(self.mem._mmap, offset, size)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self):
        """Free device buffers and close device."""
        if self._closed:
            return
        self._closed = True
        self.device.free(self.mem)
        self.device.free(self.regcmd_buf)
        self.device.free(self.task_buf)
        self.device.close()
        self._trace_log('CLOSE', 'freed 3 buffers, closed device')

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def __del__(self):
        if not self._closed:
            try:
                self.close()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Tracing
    # ------------------------------------------------------------------

    def _trace_log(self, tag, msg=''):
        if not self.trace:
            return
        print(f"[compiled] {tag:<8s} {msg}")
