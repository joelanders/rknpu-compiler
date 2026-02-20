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
from ..backend.allocator import Allocator
from ..backend.regcmd_gen import RegCmdGenerator

# NEON-accelerated scatter/gather (preferred) with rknpu-py fallback
from .weight_pack import pack_weight
from .scatter_gather import (scatter_conv2d_feature, scatter_conv2d_residual,
                             scatter_elementwise, gather_conv2d_output,
                             gather_pool_output, gather_elementwise)
try:
    from .npu_transpose import scatter_feature_neon, gather_conv_output_neon
    _HAS_NEON = True
except (ImportError, OSError):
    _HAS_NEON = False

# rknpu-py fallback for non-NEON paths
sys.path.insert(0, os.path.expanduser('~/code/rknpu-py'))
from rknpu.compute import _scatter_to_feature, _gather_from_feature
from .cpu_ops import CPU_OPS

from ..backend.alignment import align_up as _align_up, pad_m as _pad_m

BASE = 0xDEAD0000  # Allocator base address (must not collide with HW config values like 0x108202C0)


def _compute_kv_arena_layout(kv_cache_bytes: int, kv_cache_slots: int, alignment: int = 16) -> dict:
    """Compute aligned KV arena/slot sizes.

    Returns dict:
      - enabled: bool
      - slot_size_bytes: int
      - num_slots: int
      - arena_size_bytes: int
    """
    if kv_cache_bytes < 0:
        raise ValueError(f"kv_cache_bytes must be >= 0, got {kv_cache_bytes}")
    if kv_cache_slots < 0:
        raise ValueError(f"kv_cache_slots must be >= 0, got {kv_cache_slots}")

    if kv_cache_bytes == 0:
        return {
            'enabled': False,
            'slot_size_bytes': 0,
            'num_slots': 0,
            'arena_size_bytes': 0,
        }

    if kv_cache_slots == 0:
        kv_cache_slots = 1

    slot_size = ((kv_cache_bytes + alignment - 1) // alignment) * alignment
    arena_size = slot_size * kv_cache_slots
    return {
        'enabled': True,
        'slot_size_bytes': slot_size,
        'num_slots': kv_cache_slots,
        'arena_size_bytes': arena_size,
    }


def _apply_pc_chaining_range(plan, regcmd_array, regcmd_buf_dma, start, count):
    """PC-chain tasks within a range [start, start+count), leaving other tasks untouched."""
    from ..backend.regcmd_gen import (patch_pc_chain, patch_pc_chain_mode6,
                                   patch_pc_chain_task1, patch_pc_chain_ppu,
                                   patch_pc_chain_ew, _REGCMD_COUNT_TASK1)
    from ..hardware import (TASK_ENABLE_MASK_MODE6, TASK_PPU_ENABLE_MASK,
                            TASK_EW_ENABLE_MASK)

    for i in range(start, start + count - 1):
        meta_i = plan.metadata.get(f'task_{i}', {})
        meta_next = plan.metadata.get(f'task_{i+1}', {})
        offset_i = meta_i.get('regcmd_offset', 0) if isinstance(meta_i, dict) else 0
        offset_next = meta_next.get('regcmd_offset', 0) if isinstance(meta_next, dict) else 0

        n_cmds_i = len(plan.tasks[i].regcmds)
        task_ops = regcmd_array[offset_i:offset_i + n_cmds_i]

        next_dma = regcmd_buf_dma + offset_next * 8
        next_n_cmds = len(plan.tasks[i + 1].regcmds)

        task = plan.tasks[i]
        if task.enable_mask == TASK_PPU_ENABLE_MASK:
            patch_pc_chain_ppu(task_ops, next_dma, next_n_cmds)
        elif task.enable_mask == TASK_EW_ENABLE_MASK:
            patch_pc_chain_ew(task_ops, next_dma, next_n_cmds)
        elif task.enable_mask == TASK_ENABLE_MASK_MODE6:
            if n_cmds_i == _REGCMD_COUNT_TASK1:
                patch_pc_chain_task1(task_ops, next_dma, next_n_cmds)
            else:
                patch_pc_chain_mode6(task_ops, next_dma, next_n_cmds)
        else:
            patch_pc_chain(task_ops, next_dma, next_n_cmds)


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
                 core_mask=0x1, trace=False, task_transform=None,
                 kv_cache_bytes: int = 0, kv_cache_slots: int = 0):
        """Compile graph and allocate persistent device buffers.

        Args:
            graph: OpGraph to compile.
            weights: Dict mapping weight tensor name to numpy array.
            precision: Default precision for lowering (default "float16").
            core_mask: NPU cores to use (0x1=core0, 0x7=all).
            trace: Enable execution tracing (or set RKNPU_TRACE=1).
            task_transform: Optional callable(task) applied to each AbstractTask
                after lowering but before plan building.
            kv_cache_bytes: Per-slot persistent KV arena bytes (0 disables).
            kv_cache_slots: Number of KV slots reserved in the arena.
        """
        if weights is None:
            weights = {}

        self.core_mask = core_mask
        self.trace = trace or os.environ.get('RKNPU_TRACE', '0') == '1'
        self._closed = False

        # ------------------------------------------------------------------
        # 0. Optional persistent KV arena layout
        # ------------------------------------------------------------------
        kv_layout = _compute_kv_arena_layout(kv_cache_bytes, kv_cache_slots)

        # ------------------------------------------------------------------
        # 1. Compile graph → ExecPlan
        # ------------------------------------------------------------------
        npu_graph = LoweringPass(default_precision=precision).run(graph)
        if task_transform is not None:
            for task in npu_graph.tasks:
                task_transform(task)
        allocator = Allocator(base_addr=BASE, kv_arena_size=kv_layout['arena_size_bytes'])
        total_size = allocator.allocate(npu_graph)
        plan = ExecPlanBuilder(base_addr=BASE).build(
            npu_graph, RegCmdGenerator(base_addr=BASE))

        if kv_layout['enabled']:
            plan.metadata['kv_cache'] = {
                'arena_addr': allocator.kv_arena_addr,
                'arena_size_bytes': kv_layout['arena_size_bytes'],
                'slot_size_bytes': kv_layout['slot_size_bytes'],
                'num_slots': kv_layout['num_slots'],
            }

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
        # Include derived weight names (from LayerNorm decomposition etc.)
        # so they're excluded from activation scatter.
        derived_weight_names = set(getattr(npu_graph, 'derived_weights', {}).keys())
        self._weight_names = self._weight_names | derived_weight_names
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

        # Sigmoid output metadata
        self._sigmoid_output_meta = plan.metadata.get('sigmoid_output_meta', {})
        # Rsqrt output metadata (same spatial layout as sigmoid)
        self._rsqrt_output_meta = plan.metadata.get('rsqrt_output_meta', {})
        self._kv_cache = None

        # INT8 matmul metadata
        self._matmul_weight_precision = plan.metadata.get('matmul_weight_precision', {})

        # Build sets of INT8 matmul input/output tensor names for scatter/gather
        self._int8_matmul_inputs = set()   # inputs that need INT8 scatter (C2=16, K_al=64)
        self._int8_matmul_outputs = set()  # outputs that are INT32 (output_fp16=False only)
        from npu.backend.abstract import AbstractMatmulTask as _AMT
        for abstract_task in npu_graph.tasks:
            if isinstance(abstract_task, _AMT) and abstract_task.precision == "int8":
                if len(abstract_task.inputs) >= 1:
                    self._int8_matmul_inputs.add(abstract_task.inputs[0].name)
                # Only flag as INT32 output when DPU doesn't convert to FP16
                if abstract_task.outputs and not abstract_task.output_fp16:
                    self._int8_matmul_outputs.add(abstract_task.outputs[0].name)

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
        self.mem = self.device.alloc(total_size, core_mask=self.core_mask)
        self._trace_log('ALLOC', f"tensor_buf  {total_size}B  dma@0x{self.mem.dma_addr:x}")

        kv_meta = plan.metadata.get('kv_cache')
        if isinstance(kv_meta, dict) and kv_meta.get('arena_addr') is not None:
            kv_offset = int(kv_meta['arena_addr']) - BASE
            self._kv_cache = {
                **kv_meta,
                'arena_offset': kv_offset,
                'arena_dma': self.mem.dma_addr + kv_offset,
            }
            self._trace_log(
                'KV',
                f"arena {kv_meta['arena_size_bytes']}B  slots={kv_meta['num_slots']}  "
                f"slot={kv_meta['slot_size_bytes']}B  dma@0x{self._kv_cache['arena_dma']:x}",
            )

        # RegCmd buffer
        regcmd_size = len(plan.regcmd_buffer)
        self.regcmd_buf = self.device.alloc(regcmd_size, core_mask=self.core_mask)
        self._trace_log('ALLOC', f"regcmd_buf  {regcmd_size}B  dma@0x{self.regcmd_buf.dma_addr:x}")

        # Task struct buffer
        num_tasks = len(plan.tasks)
        task_struct_size = ctypes.sizeof(RknpuTask)
        self.task_buf = self.device.alloc(num_tasks * task_struct_size, flags=MEM_TASK, core_mask=self.core_mask)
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
        # 5b. Separate regcmd buffers for LUT tasks
        # ------------------------------------------------------------------
        # The NPU hardware requires LUT execute regcmds at offset 0 of
        # their DMA buffer — they time out at any non-zero offset within
        # a shared buffer.  Allocate separate small DMA buffers for each
        # LUT task and copy the already-patched regcmds into them.
        self._lut_regcmd_bufs = []
        self._lut_task_regcmd_addrs = {}  # task_index → dma_addr
        for i in range(num_tasks):
            meta = plan.metadata.get(f'task_{i}', {})
            name = meta.get('name', '') if isinstance(meta, dict) else str(meta)
            if 'lut_upload' in name or 'lut_exec' in name:
                regcmd_offset = meta.get('regcmd_offset', 0) if isinstance(meta, dict) else 0
                n_cmds = len(plan.tasks[i].regcmds)
                lut_buf = self.device.alloc(n_cmds * 8, core_mask=self.core_mask)
                lut_arr = lut_buf.as_np(np.uint64, count=n_cmds)
                lut_arr[:] = regcmd_array[regcmd_offset:regcmd_offset + n_cmds]
                self.device.sync_to_device(lut_buf)
                self._lut_regcmd_bufs.append(lut_buf)
                self._lut_task_regcmd_addrs[i] = lut_buf.dma_addr
                self._trace_log('LUT', f"task_{i} ({name}): separate regcmd buf "
                                f"{n_cmds}×8B dma@0x{lut_buf.dma_addr:x}")

        # ------------------------------------------------------------------
        # 6. PC-chain consecutive tasks (skip LUT barriers)
        # ------------------------------------------------------------------
        # Detect LUT task boundaries — LUT upload and execute cannot be
        # PC-chained (WDMA/RDMA hazard on DPU SRAM).
        lut_upload_indices = set()
        lut_execute_indices = set()
        for i in range(num_tasks):
            meta = plan.metadata.get(f'task_{i}', {})
            name = meta.get('name', '') if isinstance(meta, dict) else str(meta)
            if 'lut_upload' in name:
                lut_upload_indices.add(i)
            elif 'lut_exec' in name:
                lut_execute_indices.add(i)

        # Build submit groups: consecutive tasks that can be PC-chained.
        # Each LUT task (upload or execute) is a standalone single-task group.
        # Hardware confirmed: LUT tasks CANNOT be PC-chained with CNA/EW tasks
        # (NPU hangs with ETIMEDOUT if attempted).
        # CPU task positions also act as group breaks (segmented execution).
        lut_indices = lut_upload_indices | lut_execute_indices

        # Per-group core masking.  A group can use full core_mask only if:
        #   1. It's not a LUT task (DPU SRAM is per-core)
        #   2. All tasks in the group have the SAME enable_mask (type).
        #      Mixed EW+matmul PC-chains fail on multi-core due to
        #      inter-core coherency issues with intermediate buffers.
        self._lut_indices = lut_indices

        cpu_break_positions = set(
            plan.metadata.get('cpu_task_positions', {}).values()
        )

        raw_groups = []  # list of (start, count) before core mask assignment
        group_start = 0
        for i in range(num_tasks):
            if i in lut_indices:
                # Close preceding group (if any)
                if i > group_start:
                    raw_groups.append((group_start, i - group_start))
                # LUT task is its own group
                raw_groups.append((i, 1))
                group_start = i + 1
            elif i in cpu_break_positions:
                # CPU task boundary — close preceding group
                if i > group_start:
                    raw_groups.append((group_start, i - group_start))
                group_start = i
            elif i > group_start:
                # Break on task type change: mixed EW+CNA PC-chains fail
                # on multi-core due to inter-core coherency issues.
                if plan.tasks[i].enable_mask != plan.tasks[i - 1].enable_mask:
                    raw_groups.append((group_start, i - group_start))
                    group_start = i
        if group_start < num_tasks:
            raw_groups.append((group_start, num_tasks - group_start))

        # Assign core mask per group: (start, count, core_mask).
        # All groups are now homogeneous in task type (same enable_mask).
        self._submit_groups = []
        for g_start, g_count in raw_groups:
            if g_count == 1 and g_start in lut_indices:
                self._submit_groups.append((g_start, g_count, 0x1))
            else:
                self._submit_groups.append((g_start, g_count, self.core_mask))

        if num_tasks > 1:
            # Only PC-chain within each submit group
            for g_start, g_count, _ in self._submit_groups:
                if g_count > 1:
                    # Create a temporary sub-plan view for chaining
                    _apply_pc_chaining_range(
                        plan, regcmd_array, self.regcmd_buf.dma_addr,
                        g_start, g_count)

        # Build repeat-run submit groups: skip LUT upload tasks (DPU SRAM
        # persists between submits, so the LUT only needs uploading once).
        # HOWEVER: DPU SRAM has only one bank — when a graph has multiple
        # distinct LUT types (e.g. rsqrt + sigmoid), later uploads overwrite
        # earlier ones.  Skipping uploads on repeat would cause exec tasks
        # to use stale LUT data.  Only safe to skip when all LUTs are the
        # same type.
        lut_types = set()
        for i in lut_upload_indices:
            meta_i = plan.metadata.get(f'task_{i}', {})
            name_i = meta_i.get('name', '') if isinstance(meta_i, dict) else str(meta_i)
            if 'rsqrt' in name_i:
                lut_types.add('rsqrt')
            elif 'sigmoid' in name_i:
                lut_types.add('sigmoid')
            else:
                lut_types.add(name_i)

        if len(lut_types) <= 1:
            # Single LUT type: safe to skip all uploads on repeat
            self._submit_groups_repeat = [
                (g_start, g_count, g_mask)
                for g_start, g_count, g_mask in self._submit_groups
                if not (g_count == 1 and g_start in lut_upload_indices)
            ]
        else:
            # Multiple LUT types: must re-upload before each type change
            self._submit_groups_repeat = list(self._submit_groups)
        self._lut_loaded = False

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
            if i in self._lut_task_regcmd_addrs:
                ts.regcmd_addr = self._lut_task_regcmd_addrs[i]
            else:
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

        # 8a. Process derived weights from LayerNorm/etc decompositions
        derived_weights = getattr(npu_graph, 'derived_weights', {})
        for dname, spec in derived_weights.items():
            if dname not in self.tensor_offsets:
                continue
            if isinstance(spec, np.ndarray):
                # Direct constant (e.g., W_neg_mean, W_pos_mean)
                weights[dname] = spec
            elif isinstance(spec, dict) and 'data' in spec:
                # Direct constant with metadata (e.g., prescale with feature_layout)
                weights[dname] = spec['data']
            elif isinstance(spec, dict) and spec.get('op') == 'row_broadcast':
                # Row-broadcast: tile [K] → [M, K]
                source_name = spec['source']
                M_bcast = spec['M']
                K_bcast = spec['K']
                if source_name in weights:
                    src = weights[source_name].astype(np.float16).ravel()[:K_bcast]
                    weights[dname] = np.tile(src.reshape(1, -1), (M_bcast, 1))

        # 8b. Identify feature-layout weights (EW operands, not matmul/conv weights)
        # These need scatter_feature packing instead of pack_weights_fp16.
        feature_weight_names = set()
        for dname, spec in derived_weights.items():
            if isinstance(spec, dict) and (
                spec.get('op') == 'row_broadcast' or spec.get('feature_layout')
            ):
                feature_weight_names.add(dname)

        for wname, wdata in weights.items():
            if wname not in self.tensor_offsets:
                continue  # Skip weights not used in the plan (e.g., pre-broadcast originals)

            if wname in feature_weight_names:
                # Feature-layout weight: scatter as [G, Mp, 8] FP16
                wdata_fp16 = wdata.astype(np.float16) if wdata.dtype != np.float16 else wdata
                M_fw, K_fw = wdata_fp16.shape
                K_al_fw = _align_up(K_fw, 16)
                Mp_fw = _pad_m(M_fw)
                G_fw = K_al_fw // 8
                buf = self._tensor_np(wname, np.float16)
                if _HAS_NEON:
                    result = scatter_feature_neon(wdata_fp16, M_fw, K_fw, G_fw, Mp_fw)
                    np.copyto(buf[:result.size], result)
                else:
                    _scatter_to_feature(buf, wdata_fp16, M_fw, K_fw, K_al_fw, Mp_fw, 8)
                self._trace_log('PACK', f"'{wname}'  feature weight {M_fw}x{K_fw}")
                continue

            buf_view = self._tensor_buf_view(wname)
            info = self.tensor_infos[wname]
            prec = self._matmul_weight_precision.get(wname, "float16")
            desc = pack_weight(buf_view, wdata, wname,
                               self._conv2d_weight_meta, self._conv2d_bias_meta,
                               info.shape, precision=prec)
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
                # Both matmul and EW now use the same [C_al/C2, Mp, 1, C2] layout.
                # Matmul inputs use K-aligned (32 FP16 / 64 INT8), EW inputs use C-aligned (16).
                if info.dtype == 'elementwise':
                    H, C = info.shape
                    C_al = _align_up(C, 16)
                    Mp = _pad_m(H)
                    self._scatter_meta[name] = ('matmul', H, C, C_al, Mp)
                else:
                    M, K = info.shape
                    if name in self._int8_matmul_inputs:
                        K_al = _align_up(K, 64)  # INT8
                    else:
                        K_al = _align_up(K, 32)  # FP16
                    Mp = _pad_m(M)
                    self._scatter_meta[name] = ('matmul', M, K, K_al, Mp)

        self._gather_meta = {}  # name → (op_type, ...)
        for name in self._output_names:
            info = self._output_infos[name]
            if name in self._sigmoid_output_meta:
                # Sigmoid output: [C_al/8, M_pad, 8] → [H, W, C] (same as conv2d)
                C_sig, H_out, W_out, C_al, M_pad = self._sigmoid_output_meta[name]
                self._gather_meta[name] = ('conv2d', C_sig, H_out, W_out, C_al, M_pad)
            elif name in self._rsqrt_output_meta:
                # Rsqrt output: same spatial layout as sigmoid
                C_rs, H_out, W_out, C_al, M_pad = self._rsqrt_output_meta[name]
                self._gather_meta[name] = ('conv2d', C_rs, H_out, W_out, C_al, M_pad)
            elif name in self._pool_output_meta:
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
                # Both matmul and EW now use [C_al/C2, Mp, 1, C2] layout.
                if name in self._matmul_outputs:
                    M, N = info.shape
                    Mp = _pad_m(M)
                    if name in self._int8_matmul_outputs:
                        N_al = _align_up(N, 32)  # INT8 → INT32 output
                        self._gather_meta[name] = ('matmul', M, N, N_al, Mp, 4)
                    else:
                        N_al = _align_up(N, 16)
                        self._gather_meta[name] = ('matmul', M, N, N_al, Mp, 8)
                else:
                    H, C = info.shape
                    C_al = _align_up(C, 16)
                    Mp = _pad_m(H)
                    self._gather_meta[name] = ('matmul', H, C, C_al, Mp, 8)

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

        # Batch DMA sync for output regions: compute single contiguous range.
        # Output regions are typically close together so one sync call is
        # far cheaper than N per-tensor calls.
        # Input regions can be scattered (weights at offset 0, activations at end),
        # so we keep per-region sync for inputs.
        if self._output_sync_regions:
            lo = min(o for o, _ in self._output_sync_regions)
            hi = max(o + s for o, s in self._output_sync_regions)
            self._output_sync_range = (lo, hi - lo)
        else:
            self._output_sync_range = None

        # ------------------------------------------------------------------
        # 10. Build CPU scatter/gather metadata and detect CPU tasks
        # ------------------------------------------------------------------
        # For CPU outputs that feed downstream NPU tasks, we need to know
        # the correct tiled layout to scatter into.  Build a map from
        # output tensor name → scatter type.
        self._cpu_scatter_meta = {}  # name → (type, ...)
        # Inspect abstract tasks: if a CPU task output feeds a matmul input,
        # scatter as matmul feature; if it feeds an EW input, scatter as EW.
        from npu.backend.abstract import (AbstractMatmulTask, AbstractElementwiseTask,
                                       AbstractConv2DTask, AbstractCpuTask)
        for abstract_task in npu_graph.tasks:
            if isinstance(abstract_task, AbstractCpuTask):
                continue
            for inp_handle in abstract_task.inputs:
                name = inp_handle.name
                if name in self._cpu_scatter_meta:
                    continue
                shape = inp_handle.shape
                if isinstance(abstract_task, AbstractMatmulTask) and len(shape) == 2:
                    M, K = shape
                    if name in self._int8_matmul_inputs:
                        K_al = _align_up(K, 64)
                    else:
                        K_al = _align_up(K, 32)
                    Mp = _pad_m(M)
                    self._cpu_scatter_meta[name] = ('matmul', M, K, K_al, Mp)
                elif isinstance(abstract_task, AbstractElementwiseTask) and len(shape) == 2:
                    H, C = shape
                    C_al = _align_up(C, 16)
                    Mp = _pad_m(H)
                    self._cpu_scatter_meta[name] = ('matmul', H, C, C_al, Mp)

        # Build gather metadata for intermediate tensors consumed by CPU tasks.
        # _gather_meta only covers graph outputs; this covers NPU-produced
        # intermediates that CPU tasks need to read from DMA.
        self._cpu_gather_meta = {}  # name → (type, ...)
        for abstract_task in npu_graph.tasks:
            if isinstance(abstract_task, AbstractCpuTask):
                continue
            for out_handle in abstract_task.outputs:
                name = out_handle.name
                if name in self._cpu_gather_meta or name in self._gather_meta:
                    continue
                shape = out_handle.shape
                if isinstance(abstract_task, AbstractMatmulTask) and len(shape) == 2:
                    M_g, N_g = shape
                    if name in self._int8_matmul_outputs:
                        N_al = _align_up(N_g, 32)
                        Mp_g = _pad_m(M_g)
                        self._cpu_gather_meta[name] = ('matmul', M_g, N_g, N_al, Mp_g, 4)
                    else:
                        N_al = _align_up(N_g, 16)
                        Mp_g = _pad_m(M_g)
                        self._cpu_gather_meta[name] = ('matmul', M_g, N_g, N_al, Mp_g, 8)
                elif isinstance(abstract_task, AbstractElementwiseTask) and len(shape) == 2:
                    H_g, C_g = shape
                    C_al_g = _align_up(C_g, 16)
                    Mp_g = _pad_m(H_g)
                    self._cpu_gather_meta[name] = ('matmul', H_g, C_g, C_al_g, Mp_g, 8)

        self._cpu_tasks = plan.metadata.get('cpu_tasks', {})
        self._has_cpu_tasks = len(self._cpu_tasks) > 0

        if self._has_cpu_tasks:
            # Build execution segments: interleaved NPU and CPU segments.
            # Each segment is either:
            #   ('npu', submit_groups, sync_from_regions)
            #   ('cpu', cpu_task, inp_names, out_names, sync_to_regions)
            cpu_positions = plan.metadata.get('cpu_task_positions', {})
            self._exec_segments = []
            sg_idx = 0  # index into self._submit_groups

            for npu_idx, hw_pos in sorted(cpu_positions.items()):
                # Collect submit groups for the NPU segment before this CPU task
                npu_groups = []
                while sg_idx < len(self._submit_groups):
                    g_start, g_count, g_mask = self._submit_groups[sg_idx]
                    if g_start + g_count <= hw_pos:
                        npu_groups.append((g_start, g_count, g_mask))
                        sg_idx += 1
                    else:
                        break

                if npu_groups:
                    # Compute sync-from regions: NPU outputs consumed by this CPU task
                    cpu_task = self._cpu_tasks[npu_idx]
                    sync_from = []
                    for h in cpu_task.inputs:
                        if h.name in self.tensor_offsets:
                            sync_from.append((self.tensor_offsets[h.name],
                                              self.tensor_sizes[h.name]))
                    self._exec_segments.append(('npu', npu_groups, sync_from))

                # CPU segment
                cpu_task = self._cpu_tasks[npu_idx]
                inp_names = [h.name for h in cpu_task.inputs]
                out_names = [h.name for h in cpu_task.outputs]
                # Compute sync-to regions: CPU outputs that feed next NPU segment
                sync_to = []
                for h in cpu_task.outputs:
                    if h.name in self.tensor_offsets:
                        sync_to.append((self.tensor_offsets[h.name],
                                        self.tensor_sizes[h.name]))
                self._exec_segments.append(('cpu', cpu_task, inp_names, out_names, sync_to))

            # Trailing NPU segment (after last CPU task)
            trailing_groups = self._submit_groups[sg_idx:]
            if trailing_groups:
                # Final NPU segment — sync from handled by normal output sync
                self._exec_segments.append(('npu', trailing_groups, []))

            # Also build legacy cpu_task_details for compatibility
            self._cpu_task_details = []
            for idx, cpu_task in sorted(self._cpu_tasks.items()):
                inp_names = [h.name for h in cpu_task.inputs]
                out_names = [h.name for h in cpu_task.outputs]
                self._cpu_task_details.append((cpu_task, inp_names, out_names))

            self._trace_log('CPU', f"{len(self._cpu_tasks)} CPU tasks, "
                            f"{len(self._exec_segments)} execution segments")

        self._trace_log('READY', f"{num_tasks} tasks, {len(self.tensor_offsets)} tensors, "
                        f"{len(self._activation_names)} activations, "
                        f"{len(self._output_names)} outputs"
                        f"{', ' + str(len(self._cpu_tasks)) + ' CPU' if self._has_cpu_tasks else ''}")

    # ------------------------------------------------------------------
    # Per-inference call
    # ------------------------------------------------------------------

    def __call__(self, _raw_inputs=None, _raw_outputs=None, **inputs):
        """Run inference with given activation inputs.

        Args:
            _raw_inputs: set of input names already in NPU spatial tiled
                layout [G, H, W, 8] FP16.  Skip scatter, copy directly.
            _raw_outputs: set of output names to return in NPU spatial tiled
                layout [G, H, W, 8] FP16 instead of gathered HWC.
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

            # Raw input: already in NPU tiled layout, just flatten and copy
            if _raw_inputs and name in _raw_inputs:
                buf_view = self._tensor_np(name, np.float16)
                np.copyto(buf_view[:data.size], data.ravel())
                continue

            meta = self._scatter_meta.get(name)
            if meta is None:
                continue

            if name in self._int8_matmul_inputs:
                # INT8 matmul input: scatter as INT8 with C2=16
                data_int8 = data.astype(np.int8) if data.dtype != np.int8 else data
                _, M, K, K_al, Mp = meta
                buf_view = self._tensor_np(name, np.int8)
                _scatter_to_feature(buf_view, data_int8, M, K, K_al, Mp, 16)
            else:
                data_fp16 = data if data.dtype == np.float16 else data.astype(np.float16)
                if meta[0] == 'conv2d_residual':
                    _, N_r, H_out, W_out, N_al, M_pad = meta
                    buf_view = self._tensor_np(name, np.float16)
                    scatter_conv2d_residual(buf_view, data_fp16, N_r, H_out, W_out, N_al, M_pad)
                elif meta[0] == 'conv2d':
                    _, C_in, H_in, W_in, C_al = meta
                    buf_view = self._tensor_np(name, np.float16)
                    scatter_conv2d_feature(buf_view, data_fp16, C_in, H_in, W_in, C_al)
                elif meta[0] == 'matmul':
                    _, M, K, K_al, Mp = meta
                    buf_view = self._tensor_np(name, np.float16)
                    if _HAS_NEON:
                        G = K_al // 8
                        result = scatter_feature_neon(data_fp16, M, K, G, Mp)
                        np.copyto(buf_view[:result.size], result)
                    else:
                        _scatter_to_feature(buf_view, data_fp16, M, K, K_al, Mp, 8)

        # 2. Sync input regions to device (per-region, inputs are scattered).
        # Weights are synced once at compile time and don't change.
        for off, sz in self._input_sync_regions:
            self.device.sync_to_device(self.mem, offset=off, size=sz)

        # Pick submit groups: first run uploads LUTs, repeats skip them
        if self._lut_loaded:
            active_groups = self._submit_groups_repeat
        else:
            active_groups = self._submit_groups
            self._lut_loaded = True

        # 3. Execute — fast path (no CPU tasks) or segmented path
        outputs = {}

        if not self._has_cpu_tasks:
            # ---- Fast path: submit all HW tasks, then gather outputs ----
            total_hw_ns = 0
            for g_idx, (g_start, g_count, g_mask) in enumerate(active_groups):
                self._trace_log('GROUP', f"submit group {g_idx}: task_start={g_start} count={g_count} mask=0x{g_mask:x}")
                hw_ns = self.device.submit(
                    self.task_buf,
                    core_mask=g_mask,
                    num_tasks=g_count,
                    task_start=g_start,
                )
                total_hw_ns += hw_ns or 0
            self._last_hw_ns = total_hw_ns
            self._trace_log('SUBMIT', f"{self._num_tasks} tasks ({len(active_groups)} groups)  "
                            f"hw_elapsed={self._last_hw_ns/1e6:.3f}ms")

            # Sync output regions from device (single range-based sync)
            if self._output_sync_range:
                off, sz = self._output_sync_range
                self.device.sync_from_device(self.mem, offset=off, size=sz)

            # Gather outputs
            self._gather_outputs(outputs, _raw_outputs)

        else:
            # ---- Segmented path: interleave NPU and CPU segments ----
            total_hw_ns = 0
            for seg in self._exec_segments:
                if seg[0] == 'npu':
                    _, seg_groups, sync_from = seg
                    for g_start, g_count, g_mask in seg_groups:
                        self._trace_log('SEG_NPU', f"submit task_start={g_start} count={g_count} mask=0x{g_mask:x}")
                        hw_ns = self.device.submit(
                            self.task_buf,
                            core_mask=g_mask,
                            num_tasks=g_count,
                            task_start=g_start,
                        )
                        total_hw_ns += hw_ns or 0
                    # Sync NPU outputs needed by next CPU task
                    for off, sz in sync_from:
                        self.device.sync_from_device(self.mem, offset=off, size=sz)

                elif seg[0] == 'cpu':
                    _, cpu_task, inp_names, out_names, sync_to = seg
                    self._trace_log('SEG_CPU', f"cpu_op={cpu_task.cpu_op}")

                    # Gather CPU inputs from DMA buffer
                    cpu_inputs = self._gather_cpu_inputs(cpu_task, inp_names, outputs)

                    # Execute CPU op
                    cpu_results = CPU_OPS[cpu_task.cpu_op](cpu_inputs, cpu_task.op_params)

                    # Scatter results back to DMA buffer and/or outputs dict
                    self._scatter_cpu_outputs(cpu_task, out_names, cpu_results, outputs)

                    # Sync CPU outputs to device for downstream NPU tasks
                    for off, sz in sync_to:
                        self.device.sync_to_device(self.mem, offset=off, size=sz)

            self._last_hw_ns = total_hw_ns
            self._trace_log('SUBMIT', f"segmented: {len(self._exec_segments)} segments  "
                            f"hw_elapsed={self._last_hw_ns/1e6:.3f}ms")

            # Sync final output regions from device
            for off, sz in self._output_sync_regions:
                self.device.sync_from_device(self.mem, offset=off, size=sz)

            # Gather any remaining outputs not yet gathered
            self._gather_outputs(outputs, _raw_outputs)

        total_ms = (time.time() - start) * 1000
        self._trace_log('DONE', f"inference done  {total_ms:.1f}ms")

        return outputs

    # ------------------------------------------------------------------
    # Split API: write_input / execute / read_output
    # ------------------------------------------------------------------

    def write_input(self, name, data):
        """Scatter a single activation input into the DMA buffer.

        Call this once (or whenever input data changes), then call
        execute() repeatedly without paying the scatter cost each time.
        """
        if name not in self.tensor_offsets:
            raise ValueError(f"Unknown input tensor '{name}'")

        meta = self._scatter_meta.get(name)
        if meta is None:
            return

        if name in self._int8_matmul_inputs:
            # INT8 matmul input: scatter as INT8 with C2=16
            data_int8 = data.astype(np.int8) if data.dtype != np.int8 else data
            _, M, K, K_al, Mp = meta
            buf_view = self._tensor_np(name, np.int8)
            _scatter_to_feature(buf_view, data_int8, M, K, K_al, Mp, 16)
        else:
            data_fp16 = data if data.dtype == np.float16 else data.astype(np.float16)
            buf_view = self._tensor_np(name, np.float16)
            if meta[0] == 'conv2d_residual':
                _, N_r, H_out, W_out, N_al, M_pad = meta
                scatter_conv2d_residual(buf_view, data_fp16, N_r, H_out, W_out, N_al, M_pad)
            elif meta[0] == 'conv2d':
                _, C_in, H_in, W_in, C_al = meta
                scatter_conv2d_feature(buf_view, data_fp16, C_in, H_in, W_in, C_al)
            elif meta[0] == 'matmul':
                _, M, K, K_al, Mp = meta
                if _HAS_NEON:
                    G = K_al // 8
                    result = scatter_feature_neon(data_fp16, M, K, G, Mp)
                    np.copyto(buf_view[:result.size], result)
                else:
                    _scatter_to_feature(buf_view, data_fp16, M, K, K_al, Mp, 8)

        # Sync this input region to device
        for off, sz in self._input_sync_regions:
            # Check if this region covers our tensor
            t_off = self.tensor_offsets[name]
            t_sz = self.tensor_sizes[name]
            if off <= t_off < off + sz:
                self.device.sync_to_device(self.mem, offset=off, size=sz)
                break

    def execute(self):
        """Run NPU inference without scatter/gather.

        Assumes inputs are already in the DMA buffer (via write_input or
        a previous execution whose output feeds this model's input).
        Returns hw_elapsed_ns.
        """
        if self._closed:
            raise RuntimeError("CompiledModel is closed")

        # Sync input regions to device (per-region, inputs are scattered)
        for off, sz in self._input_sync_regions:
            self.device.sync_to_device(self.mem, offset=off, size=sz)

        # Pick submit groups: first run uploads LUTs, repeats skip them
        if self._lut_loaded:
            groups = self._submit_groups_repeat
        else:
            groups = self._submit_groups
            self._lut_loaded = True

        # Submit tasks (task_buf is pre-synced at init, never changes)
        total_hw_ns = 0
        if not self._has_cpu_tasks:
            for g_start, g_count, g_mask in groups:
                hw_ns = self.device.submit(
                    self.task_buf, core_mask=g_mask,
                    num_tasks=g_count, task_start=g_start)
                total_hw_ns += hw_ns or 0
        else:
            outputs = {}
            for seg in self._exec_segments:
                if seg[0] == 'npu':
                    _, seg_groups, sync_from = seg
                    for g_start, g_count, g_mask in seg_groups:
                        hw_ns = self.device.submit(
                            self.task_buf, core_mask=g_mask,
                            num_tasks=g_count, task_start=g_start)
                        total_hw_ns += hw_ns or 0
                    for off, sz in sync_from:
                        self.device.sync_from_device(self.mem, offset=off, size=sz)
                elif seg[0] == 'cpu':
                    _, cpu_task, inp_names, out_names, sync_to = seg
                    cpu_inputs = self._gather_cpu_inputs(cpu_task, inp_names, outputs)
                    cpu_results = CPU_OPS[cpu_task.cpu_op](cpu_inputs, cpu_task.op_params)
                    self._scatter_cpu_outputs(cpu_task, out_names, cpu_results, outputs)
                    for off, sz in sync_to:
                        self.device.sync_to_device(self.mem, offset=off, size=sz)

        # Sync output regions from device (single range-based sync)
        if self._output_sync_range:
            off, sz = self._output_sync_range
            self.device.sync_from_device(self.mem, offset=off, size=sz)

        self._last_hw_ns = total_hw_ns
        return total_hw_ns

    def read_output(self, name):
        """Gather a single output from the DMA buffer.

        Call after execute() to get the result in flat numpy format.
        """
        meta = self._gather_meta.get(name)
        if meta is None:
            return None
        if meta[0] == 'pool':
            _, C_pool, H_out, W_out, C_al = meta
            npu_data = self._tensor_np(name, np.float16)
            return gather_pool_output(npu_data, C_pool, H_out, W_out, C_al)
        elif meta[0] == 'conv2d':
            _, N_conv, H_out, W_out, N_al, M_pad = meta
            npu_data = self._tensor_np(name, np.float16)
            return gather_conv2d_output(npu_data, N_conv, H_out, W_out, N_al, M_pad)
        elif meta[0] == 'matmul':
            _, M, N, N_al, Mp, C2 = meta
            if C2 == 4:  # INT32 output from INT8 matmul
                out = self._tensor_np(name, np.int32)
                gathered = _gather_from_feature(out, M, N, N_al, Mp, 4)
                return gathered.astype(np.float32)
            else:
                out = self._tensor_np(name, np.float16)
                if _HAS_NEON:
                    G = N_al // 8
                    return gather_conv_output_neon(out, G, M, N, Mp)
                else:
                    return _gather_from_feature(out, M, N, N_al, Mp, C2)

    # ------------------------------------------------------------------
    # Gather / scatter helpers
    # ------------------------------------------------------------------

    def _gather_outputs(self, outputs, _raw_outputs=None):
        """Gather graph outputs from DMA buffer into outputs dict."""
        for name in self._output_names:
            if name in outputs:
                continue  # Already gathered (e.g., by CPU task)
            meta = self._gather_meta.get(name)
            if meta is None:
                continue

            # Raw output: return in NPU tiled layout
            if _raw_outputs and name in _raw_outputs:
                if meta[0] == 'conv2d':
                    _, N, H_out, W_out, N_al, M_pad = meta
                    M = H_out * W_out
                    G = N_al // 8
                    npu_data = self._tensor_np(name, np.float16)
                    raw = npu_data[:G * M_pad * 8].reshape(G, M_pad, 8)
                    outputs[name] = raw[:, :M, :].reshape(G, H_out, W_out, 8).copy()
                elif meta[0] == 'pool':
                    _, C, H_out, W_out, C_al = meta
                    G = C_al // 8
                    npu_data = self._tensor_np(name, np.float16)
                    outputs[name] = npu_data[:G*H_out*W_out*8].reshape(G, H_out, W_out, 8).copy()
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
                if C2 == 4:  # INT32 output from INT8 matmul
                    out = self._tensor_np(name, np.int32)
                    gathered = _gather_from_feature(out, M, N, N_al, Mp, 4)
                    outputs[name] = gathered.astype(np.float32)
                else:
                    out = self._tensor_np(name, np.float16)
                    if _HAS_NEON:
                        G = N_al // 8
                        outputs[name] = gather_conv_output_neon(out, G, M, N, Mp)
                    else:
                        outputs[name] = _gather_from_feature(out, M, N, N_al, Mp, C2)

    def _gather_cpu_inputs(self, cpu_task, inp_names, outputs):
        """Gather inputs for a CPU task from DMA buffer or outputs dict."""
        cpu_inputs = []
        for i, inp_name in enumerate(inp_names):
            if inp_name in outputs:
                # Input was already gathered as a graph output or CPU output
                cpu_inputs.append(outputs[inp_name].astype(np.float32))
            elif inp_name in self.tensor_offsets:
                # Read from DMA buffer — try to gather from NPU layout
                shape = cpu_task.input_shapes[i] if i < len(cpu_task.input_shapes) else None
                meta = self._gather_meta.get(inp_name) or self._cpu_gather_meta.get(inp_name)
                if meta is not None:
                    npu_data = self._tensor_np(inp_name, np.float16)
                    if meta[0] == 'conv2d':
                        _, N_c, H_o, W_o, N_a, M_p = meta
                        arr = gather_conv2d_output(npu_data, N_c, H_o, W_o, N_a, M_p)
                    elif meta[0] == 'pool':
                        _, C_p, H_o, W_o, C_a = meta
                        arr = gather_pool_output(npu_data, C_p, H_o, W_o, C_a)
                    elif meta[0] == 'matmul':
                        _, M, N, N_al, Mp, C2 = meta
                        out_data = self._tensor_np(inp_name, np.float16)
                        if _HAS_NEON:
                            G = N_al // 8
                            arr = gather_conv_output_neon(out_data, G, M, N, Mp)
                        else:
                            arr = _gather_from_feature(out_data, M, N, N_al, Mp, C2)
                    else:
                        arr = npu_data.astype(np.float32)
                    cpu_inputs.append(arr)
                elif shape is not None:
                    total_elems = 1
                    for d in shape:
                        total_elems *= d
                    raw = self._tensor_np(inp_name, np.float16)[:total_elems]
                    cpu_inputs.append(raw.reshape(shape).astype(np.float32))
                else:
                    raw = self._tensor_np(inp_name, np.float16)
                    cpu_inputs.append(raw.astype(np.float32))
        return cpu_inputs

    def _scatter_cpu_outputs(self, cpu_task, out_names, cpu_results, outputs):
        """Scatter CPU task results back to DMA buffer and/or outputs dict."""
        for j, out_name in enumerate(out_names):
            result = cpu_results[j] if j < len(cpu_results) else cpu_results[0]
            # Store in outputs dict if it's a graph output
            if out_name in self._output_names:
                outputs[out_name] = result.astype(np.float32) if result.dtype != np.float32 else result
            # Also store if it's a CPU-to-CPU intermediate
            elif out_name not in outputs:
                outputs[out_name] = result.astype(np.float32) if result.dtype != np.float32 else result
            # Write back to DMA buffer for downstream NPU tasks using proper layout
            if out_name in self.tensor_offsets:
                result_fp16 = result.astype(np.float16) if result.dtype != np.float16 else result
                meta = self._cpu_scatter_meta.get(out_name)
                if meta is not None:
                    buf = self._tensor_np(out_name, np.float16)
                    if meta[0] == 'matmul':
                        _, M, K, K_al, Mp = meta
                        if _HAS_NEON:
                            G = K_al // 8
                            result_neon = scatter_feature_neon(result_fp16, M, K, G, Mp)
                            np.copyto(buf[:result_neon.size], result_neon)
                        else:
                            _scatter_to_feature(buf, result_fp16, M, K, K_al, Mp, 8)
                else:
                    # Fallback: flat FP16 write (for graph outputs or CPU-to-CPU)
                    buf = self._tensor_np(out_name, np.float16)
                    buf[:result_fp16.size] = result_fp16.ravel()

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
    # KV cache helpers
    # ------------------------------------------------------------------

    @property
    def kv_cache_info(self):
        """Return persistent KV arena metadata, or None if disabled."""
        return self._kv_cache

    def kv_cache_slot_offset(self, slot: int, byte_offset: int = 0) -> int:
        """Return absolute arena byte offset for (slot, byte_offset)."""
        if self._kv_cache is None:
            raise RuntimeError("KV cache arena is not enabled for this model")
        num_slots = int(self._kv_cache['num_slots'])
        slot_size = int(self._kv_cache['slot_size_bytes'])
        if slot < 0 or slot >= num_slots:
            raise IndexError(f"KV slot {slot} out of range [0, {num_slots})")
        if byte_offset < 0 or byte_offset > slot_size:
            raise ValueError(f"byte_offset {byte_offset} out of range [0, {slot_size}]")
        return int(self._kv_cache['arena_offset']) + slot * slot_size + byte_offset

    def kv_cache_np(self, slot: int, dtype=np.float16, count=-1, byte_offset: int = 0):
        """Return numpy view into a KV slot region."""
        off = self.kv_cache_slot_offset(slot, byte_offset=byte_offset)
        slot_size = int(self._kv_cache['slot_size_bytes'])
        if count < 0:
            count = (slot_size - byte_offset) // np.dtype(dtype).itemsize
        return np.frombuffer(self.mem._mmap, dtype=dtype, count=count, offset=off)

    def clear_kv_cache(self, slot: int | None = None) -> None:
        """Zero entire KV arena or a single slot, then sync to device."""
        if self._kv_cache is None:
            return
        arena_off = int(self._kv_cache['arena_offset'])
        slot_size = int(self._kv_cache['slot_size_bytes'])
        num_slots = int(self._kv_cache['num_slots'])
        if slot is None:
            arena_size = int(self._kv_cache['arena_size_bytes'])
            self.mem._mmap[arena_off:arena_off + arena_size] = bytes(arena_size)
            self.device.sync_to_device(self.mem, offset=arena_off, size=arena_size)
            return

        if slot < 0 or slot >= num_slots:
            raise IndexError(f"KV slot {slot} out of range [0, {num_slots})")
        off = arena_off + slot * slot_size
        self.mem._mmap[off:off + slot_size] = bytes(slot_size)
        self.device.sync_to_device(self.mem, offset=off, size=slot_size)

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
        for buf in self._lut_regcmd_bufs:
            self.device.free(buf)
        self.device.free(self.task_buf)
        self.device.close()
        n_bufs = 3 + len(self._lut_regcmd_bufs)
        self._trace_log('CLOSE', f'freed {n_bufs} buffers, closed device')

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
