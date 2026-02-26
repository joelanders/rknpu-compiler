# SPDX-License-Identifier: GPL-3.0-or-later
"""CompiledModel: pre-compiled NPU model with persistent device buffers.

Allocates ONE DMA buffer for all tensors, pre-patches regcmds, and
pre-builds task structs at compile time.  Per-inference only scatters
new activations, zeros outputs, syncs, submits, and gathers.
"""

import ctypes
import os
import struct
import time

import numpy as np

from .device import Device, MEM_TASK, MEM_DEFAULT, MEM_CACHEABLE, RknpuTask
from .exec_plan import ExecPlan, ExecPlanBuilder, TensorInfo, apply_pc_chaining
from ..lowering.lower import LoweringPass
from ..backend.allocator import Allocator
from ..backend.regcmd_gen import RegCmdGenerator

from .scatter_gather import (scatter_conv2d_feature, scatter_conv2d_residual,
                             scatter_elementwise, gather_conv2d_output,
                             gather_pool_output, gather_elementwise,
                             scatter_feature, gather_feature)

# NEON-accelerated scatter/gather (preferred) with pure-Python fallback
try:
    from .npu_transpose import (scatter_feature_neon, gather_conv_output_neon,
                                scatter_feature_int8_neon,
                                sdpa_pack_k_all_neon, sdpa_pack_v_all_neon,
                                sdpa_slice_q_all_neon)
    _HAS_NEON = True
    _HAS_SDPA_NEON = True
except (ImportError, OSError):
    _HAS_NEON = False
    _HAS_SDPA_NEON = False
from .cpu_ops import CPU_OPS

from ..backend.alignment import align_up as _align_up, pad_m as _pad_m
from ._model_setup import (
    _compute_kv_arena_layout, _apply_pc_chaining_range,
    _apply_pc_chaining_separate, _BufferView,
    build_submit_groups, pack_model_weights, build_io_metadata,
    build_exec_segments,
)

BASE = 0xDEAD0000  # Allocator base address (must not collide with HW config values like 0x108202C0)


def _patch_pc_for_task(task, task_ops, n_cmds, next_dma, next_n_cmds):
    """Patch PC chain tail for a single task (any type)."""
    from ..backend.pc_chaining import (patch_pc_chain, patch_pc_chain_mode6,
                                      patch_pc_chain_task1, patch_pc_chain_ppu,
                                      patch_pc_chain_ew,
                                      patch_pc_chain_combined_lut)
    from ..backend.regcmd_gen import _REGCMD_COUNT_TASK1
    from ..hardware import (TASK_ENABLE_MASK_MODE6, TASK_PPU_ENABLE_MASK,
                            TASK_EW_ENABLE_MASK, REGCMD_COUNT_COMBINED_LUT)
    if task.enable_mask == TASK_PPU_ENABLE_MASK:
        patch_pc_chain_ppu(task_ops, next_dma, next_n_cmds)
    elif task.enable_mask == TASK_EW_ENABLE_MASK:
        if n_cmds == REGCMD_COUNT_COMBINED_LUT:
            patch_pc_chain_combined_lut(task_ops, next_dma, next_n_cmds)
        else:
            patch_pc_chain_ew(task_ops, next_dma, next_n_cmds)
    elif task.enable_mask == TASK_ENABLE_MASK_MODE6:
        if n_cmds == _REGCMD_COUNT_TASK1:
            patch_pc_chain_task1(task_ops, next_dma, next_n_cmds)
        else:
            patch_pc_chain_mode6(task_ops, next_dma, next_n_cmds)
    else:
        patch_pc_chain(task_ops, next_dma, next_n_cmds)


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
                 kv_cache_bytes: int = 0, kv_cache_slots: int = 0,
                 device: 'Device | None' = None,
                 mem_flags=None, config: dict | None = None):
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
            device: Optional shared Device instance. If None, a new Device
                is created and owned by this model.
            mem_flags: DMA memory flags for the tensor buffer. Default
                MEM_DEFAULT (cacheable). Pass ``MEM_DEFAULT & ~MEM_CACHEABLE``
                for uncached/write-combining — eliminates cache-flush overhead
                in :meth:`restore_weights` at the cost of slower CPU reads.
        """
        if weights is None:
            weights = {}

        self.core_mask = core_mask
        self.trace = trace or os.environ.get('RKNPU_TRACE', '0') == '1'
        self._closed = False

        if mem_flags is None:
            mem_flags = MEM_DEFAULT
        self._mem_cacheable = bool(mem_flags & MEM_CACHEABLE)

        # ------------------------------------------------------------------
        # 0. Optional persistent KV arena layout
        # ------------------------------------------------------------------
        kv_layout = _compute_kv_arena_layout(kv_cache_bytes, kv_cache_slots)

        # ------------------------------------------------------------------
        # 1. Compile graph → ExecPlan
        # ------------------------------------------------------------------
        npu_graph = LoweringPass(default_precision=precision).run(graph, config=config)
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
        self._derived_weights = getattr(npu_graph, 'derived_weights', {})
        derived_weight_names = set(self._derived_weights.keys())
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

        # LUT output metadata (sigmoid, rsqrt, exp — same spatial layout)
        self._sigmoid_output_meta = plan.metadata.get('sigmoid_output_meta', {})
        self._rsqrt_output_meta = plan.metadata.get('rsqrt_output_meta', {})
        self._exp_output_meta = plan.metadata.get('exp_output_meta', {})
        self._kv_cache = None

        # INT8 matmul metadata
        self._matmul_weight_precision = plan.metadata.get('matmul_weight_precision', {})

        # Build set of INT8 matmul input tensor names for scatter
        self._int8_matmul_inputs = set()   # inputs that need INT8 scatter (C2=16, K_al=64)
        from npu.backend.abstract import AbstractMatmulTask as _AMT
        for abstract_task in npu_graph.tasks:
            if isinstance(abstract_task, _AMT) and abstract_task.precision == "int8":
                if len(abstract_task.inputs) >= 1:
                    self._int8_matmul_inputs.add(abstract_task.inputs[0].name)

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
        if device is not None:
            self.device = device
            self._owns_device = False
        else:
            self.device = Device()
            self._owns_device = True
        self._trace_log('INIT', f"NPU device fd={self.device.fd}"
                        f"{'' if self._owns_device else ' (shared)'}")

        # ONE buffer for all tensors
        self.mem = self.device.alloc(total_size, flags=mem_flags, core_mask=self.core_mask)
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
        # 5b. Separate regcmd buffers for each task
        # ------------------------------------------------------------------
        # The NPU hardware cannot reliably read regcmds from non-zero
        # offsets within a shared DMA buffer.  Allocate a separate small
        # DMA buffer for each task so every task's regcmds start at
        # offset 0 of their own buffer.
        self._lut_regcmd_bufs = []  # kept for cleanup
        self._lut_task_regcmd_addrs = {}  # task_index → dma_addr (all tasks)
        for i in range(num_tasks):
            meta = plan.metadata.get(f'task_{i}', {})
            regcmd_offset = meta.get('regcmd_offset', 0) if isinstance(meta, dict) else 0
            n_cmds = len(plan.tasks[i].regcmds)
            task_buf_i = self.device.alloc(n_cmds * 8, core_mask=self.core_mask)
            task_arr = task_buf_i.as_np(np.uint64, count=n_cmds)
            task_arr[:] = regcmd_array[regcmd_offset:regcmd_offset + n_cmds]
            self.device.sync_to_device(task_buf_i)
            self._lut_regcmd_bufs.append(task_buf_i)
            self._lut_task_regcmd_addrs[i] = task_buf_i.dma_addr
            name = meta.get('name', '') if isinstance(meta, dict) else str(meta)
            if 'lut' in name:
                self._trace_log('LUT', f"task_{i} ({name}): separate regcmd buf "
                                f"{n_cmds}×8B dma@0x{task_buf_i.dma_addr:x}")

        # ------------------------------------------------------------------
        # 6. PC-chain consecutive tasks and build submit groups
        # ------------------------------------------------------------------
        (self._submit_groups, self._submit_groups_repeat, self._lut_indices,
         self._cached_single_group) = \
            build_submit_groups(plan, num_tasks, self.core_mask, regcmd_array,
                                self.regcmd_buf.dma_addr,
                                self._lut_task_regcmd_addrs, self._trace_log)
        self._lut_loaded = False

        # Re-apply PC chaining on the separate buffers using their real
        # DMA addresses (the shared-buffer chaining used wrong addresses).
        for g_start, g_count, _ in self._submit_groups:
            if g_count > 1:
                _apply_pc_chaining_separate(
                    plan, self._lut_regcmd_bufs, self._lut_task_regcmd_addrs,
                    g_start, g_count)

        # Sync separate buffers (PC tail may have been updated)
        for buf in self._lut_regcmd_bufs:
            self.device.sync_to_device(buf)

        # Upload shared regcmds (still used as source-of-truth for debugging)
        self.device.sync_to_device(self.regcmd_buf)

        # ------------------------------------------------------------------
        # 7. Build task structs
        # ------------------------------------------------------------------
        for i, hw_task in enumerate(plan.tasks):
            ts = RknpuTask()
            ts.flags = 0
            ts.op_idx = 0
            ts.enable_mask = hw_task.enable_mask
            ts.int_mask = hw_task.int_mask
            ts.int_clear = hw_task.int_clear
            ts.int_status = 0
            ts.regcfg_amount = len(hw_task.regcmds) - 4  # minus PC tail
            ts.regcmd_addr = self._lut_task_regcmd_addrs[i]

            self.task_buf.write_bytes(bytes(ts), offset=i * task_struct_size)
            self._trace_log('TASK', f"task_{i}  enable=0x{hw_task.enable_mask:04x}  "
                            f"regcmds={len(hw_task.regcmds)}  "
                            f"regcmd_addr=0x{ts.regcmd_addr:x}")

        self.device.sync_to_device(self.task_buf)
        self._num_tasks = num_tasks

        # ------------------------------------------------------------------
        # 7b. Build combined regcmd buffer for cached single-submit
        # ------------------------------------------------------------------
        # When CPU cache is valid (repeated execute() with same inputs),
        # all DMA buffer contents are unchanged.  Instead of submitting 18+
        # individual groups, combine all repeat-run regcmds into one DMA
        # buffer with full PC chaining and submit as 1 ioctl.
        self._cached_task_buf = None
        if self._cached_single_group is not None:
            cs, cc, cmask = self._cached_single_group
            # Collect regcmd data for repeat tasks
            offsets_in_combined = []
            total_regcmd_bytes = 0
            for i in range(cs, cs + cc):
                n_cmds = len(plan.tasks[i].regcmds)
                offsets_in_combined.append(total_regcmd_bytes)
                total_regcmd_bytes += n_cmds * 8

            # Allocate combined buffer
            self._cached_regcmd_buf = self.device.alloc(
                total_regcmd_bytes, core_mask=self.core_mask)
            combined = self._cached_regcmd_buf.as_np(np.uint64,
                count=total_regcmd_bytes // 8)

            # Copy regcmds from separate buffers into combined
            pos = 0
            for i in range(cs, cs + cc):
                n_cmds = len(plan.tasks[i].regcmds)
                src = self._lut_regcmd_bufs[i].as_np(np.uint64, count=n_cmds)
                combined[pos:pos + n_cmds] = src
                pos += n_cmds

            # Apply PC chaining within the combined buffer
            combined_dma = self._cached_regcmd_buf.dma_addr
            pos = 0
            for i in range(cs, cs + cc - 1):
                n_cmds_i = len(plan.tasks[i].regcmds)
                n_cmds_next = len(plan.tasks[i + 1].regcmds)
                next_offset = offsets_in_combined[i - cs + 1]
                next_dma = combined_dma + next_offset

                task_ops = combined[pos:pos + n_cmds_i]
                task = plan.tasks[i]
                _patch_pc_for_task(task, task_ops, n_cmds_i, next_dma, n_cmds_next)
                pos += n_cmds_i

            self.device.sync_to_device(self._cached_regcmd_buf)

            # Build a single-entry task buffer for the combined submit.
            # The task entry describes the FIRST task in the chain;
            # the hardware follows PC links for subsequent tasks.
            self._cached_task_buf = self.device.alloc(
                task_struct_size, core_mask=self.core_mask,
                flags=MEM_TASK)
            cts = RknpuTask()
            cts.flags = 0
            cts.op_idx = 0
            first_task = plan.tasks[cs]
            cts.enable_mask = first_task.enable_mask
            cts.int_mask = first_task.int_mask
            cts.int_clear = first_task.int_clear
            cts.int_status = 0
            # regcfg_amount = first task's regcmd count minus PC tail (4 entries)
            cts.regcfg_amount = len(first_task.regcmds) - 4
            cts.regcmd_addr = combined_dma
            self._cached_task_buf.write_bytes(bytes(cts), offset=0)
            self.device.sync_to_device(self._cached_task_buf)
            self._cached_core_mask = cmask
            self._trace_log('CACHE', f"built cached single-submit: "
                            f"{cc} tasks, {total_regcmd_bytes}B regcmds, "
                            f"dma@0x{combined_dma:x}")

        # ------------------------------------------------------------------
        # 8. Pack weights into tensor buffer
        # ------------------------------------------------------------------
        pack_model_weights(weights, npu_graph, self.tensor_offsets,
                           self.tensor_infos, self._tensor_np,
                           self._tensor_buf_view,
                           self._matmul_weight_precision,
                           self._conv2d_weight_meta, self._conv2d_bias_meta,
                           self._trace_log,
                           mem_cacheable=self._mem_cacheable,
                           mem_mmap=self.mem._mmap,
                           tensor_sizes=self.tensor_sizes)

        # Upload entire tensor buffer (weights are now in place)
        if self._mem_cacheable:
            self.device.sync_to_device(self.mem)
        self._trace_log('SYNC', f"tensor_buf {'synced to device' if self._mem_cacheable else 'written (uncached DMA)'}  {total_size}B")

        # ------------------------------------------------------------------
        # 9. Pre-compute scatter/gather metadata per tensor
        # ------------------------------------------------------------------
        (self._scatter_meta, self._gather_meta,
         self._input_sync_regions, self._output_sync_regions,
         self._output_sync_range) = build_io_metadata(
            plan, self._activation_names, self._output_names,
            self._input_infos, self._output_infos,
            self.tensor_offsets, self.tensor_sizes,
            self._conv2d_input_meta, self._conv2d_residual_meta,
            self._pool_input_meta, self._pool_output_meta,
            self._sigmoid_output_meta, self._rsqrt_output_meta,
            self._conv2d_output_meta, self._matmul_outputs,
            self._int8_matmul_inputs,
            self._exp_output_meta)

        # ------------------------------------------------------------------
        # 10. Build CPU scatter/gather metadata and detect CPU tasks
        # ------------------------------------------------------------------
        (self._exec_segments, self._has_cpu_tasks,
         self._cpu_scatter_meta, self._cpu_gather_meta,
         self._cpu_tasks, self._cpu_task_details) = build_exec_segments(
            plan, npu_graph, self._submit_groups,
            self.tensor_offsets, self.tensor_sizes,
            self._gather_meta, self._int8_matmul_inputs,
            self._trace_log)

        # Caching flags for split API (write_input / execute)
        self._cpu_cache_valid = False   # True when CPU task results are still valid
        self._inputs_synced = False     # True when write_input() already synced inputs

        # ------------------------------------------------------------------
        # 10b. SDPA Phase 1 preprocessing: move slice_q/pack_kv to write_input()
        # ------------------------------------------------------------------
        # Phase 1 CPU tasks (slice_q, pack_kv) only read from model inputs
        # (Q, K, V) and can be pre-computed in write_input() instead of
        # waiting until execute().  This eliminates ~10ms of CPU work from
        # the execute() hot path for SDPA models.
        self._sdpa_preprocess = {}    # input_name → [(cpu_task, out_names)]
        self._sdpa_phase1_sync = {}   # input_name → (offset, size) sync range
        self._sdpa_phase1_seg_idx = None
        self._sdpa_phase1_inputs_done = set()
        self._sdpa_phase1_ready = False
        self._exec_segments_no_phase1 = self._exec_segments

        if self._has_cpu_tasks:
            for seg_idx, seg in enumerate(self._exec_segments):
                if seg[0] != 'cpu_group':
                    continue
                _, task_list, sync_to = seg
                if not task_list:
                    continue
                all_phase1 = all(
                    ct.cpu_op in ('sdpa_slice_q', 'sdpa_pack_kv')
                    for ct, _, _ in task_list
                )
                if not all_phase1:
                    continue

                # Found Phase 1 cpu_group — build preprocess map
                self._sdpa_phase1_seg_idx = seg_idx
                for cpu_task, inp_names, out_names in task_list:
                    input_name = inp_names[0]
                    if input_name not in self._sdpa_preprocess:
                        self._sdpa_preprocess[input_name] = []
                    self._sdpa_preprocess[input_name].append(
                        (cpu_task, out_names)
                    )

                # Pre-compute sync ranges per input
                for input_name, tasks in self._sdpa_preprocess.items():
                    regions = []
                    for cpu_task_i, out_names_i in tasks:
                        for out_name in out_names_i:
                            if out_name in self.tensor_offsets:
                                regions.append((
                                    self.tensor_offsets[out_name],
                                    self.tensor_sizes[out_name],
                                ))
                    if regions:
                        lo = min(o for o, _ in regions)
                        hi = max(o + s for o, s in regions)
                        self._sdpa_phase1_sync[input_name] = (lo, hi - lo)

                # Build segment list without Phase 1
                self._exec_segments_no_phase1 = [
                    s for i, s in enumerate(self._exec_segments)
                    if i != self._sdpa_phase1_seg_idx
                ]

                self._trace_log('SDPA', f"Phase 1 preprocess: "
                                f"{len(task_list)} tasks for "
                                f"{list(self._sdpa_preprocess.keys())}")
                break  # only handle first Phase 1 group

        # Build fused NEON SDPA metadata (one C call per input instead of
        # N Python CPU ops + N scatter calls)
        self._sdpa_fused = {}
        if _HAS_SDPA_NEON and self._sdpa_preprocess:
            self._build_sdpa_fused_meta()

        self._trace_log('READY', f"{num_tasks} tasks, {len(self.tensor_offsets)} tensors, "
                        f"{len(self._activation_names)} activations, "
                        f"{len(self._output_names)} outputs"
                        f"{', ' + str(len(self._cpu_tasks)) + ' CPU' if self._has_cpu_tasks else ''}")

    def _build_sdpa_fused_meta(self):
        """Build metadata for fused C/NEON SDPA Phase 1 packing.

        Instead of running N Python CPU ops + N scatter calls per input,
        a single C function packs all groups directly into the DMA buffer.
        """
        for input_name, tasks in self._sdpa_preprocess.items():
            if not tasks:
                continue
            first_op = tasks[0][0].cpu_op
            first_params = tasks[0][0].op_params

            if first_op == 'sdpa_pack_kv':
                D = first_params['D']
                kv_num_heads = first_params.get('kv_num_heads', len(tasks))
                is_transpose = first_params.get('is_transpose', False)

                # Collect byte offsets for each group's output tensor
                dst_offsets = []
                for cpu_task, out_names in tasks:
                    out_name = out_names[0]
                    dst_offsets.append(self.tensor_offsets[out_name])

                if is_transpose:
                    # K: weight shape [D, S_k], K_al=align_up(D,32), N_al=align_up(S_k,16)
                    S_k = first_params['N_wp']
                    scale = float(first_params.get('scale', 1.0))
                    K_al = _align_up(D, 32)
                    N_al = _align_up(S_k, 16)
                    self._sdpa_fused[input_name] = {
                        'type': 'pack_k',
                        'S_k': S_k, 'D': D,
                        'kv_num_heads': kv_num_heads,
                        'scale': scale,
                        'K_al': K_al, 'N_al': N_al,
                        'dst_offsets': dst_offsets,
                    }
                else:
                    # V: weight shape [S_k, D], K_al=align_up(S_k,32), N_al=align_up(D,16)
                    S_k = first_params['K_wp']
                    K_al = _align_up(S_k, 32)
                    N_al = _align_up(D, 16)
                    self._sdpa_fused[input_name] = {
                        'type': 'pack_v',
                        'S_k': S_k, 'D': D,
                        'kv_num_heads': kv_num_heads,
                        'K_al': K_al, 'N_al': N_al,
                        'dst_offsets': dst_offsets,
                    }

            elif first_op == 'sdpa_slice_q':
                D = first_params['D']
                S = first_params['S']
                num_heads = first_params['num_heads']
                rep = first_params['rep']
                kv_num_heads = len(tasks)
                G = _align_up(D, 8) // 8
                Mp = _pad_m(S * rep)

                dst_offsets = []
                for cpu_task, out_names in tasks:
                    out_name = out_names[0]
                    dst_offsets.append(self.tensor_offsets[out_name])

                self._sdpa_fused[input_name] = {
                    'type': 'slice_q',
                    'S': S, 'D': D,
                    'num_heads': num_heads,
                    'kv_num_heads': kv_num_heads,
                    'rep': rep,
                    'G': G, 'Mp': Mp,
                    'dst_offsets': dst_offsets,
                }

        if self._sdpa_fused:
            self._trace_log('SDPA', f"Fused NEON: {list(self._sdpa_fused.keys())}")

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
                # No NPU scatter layout — flat FP16 copy for CPU task consumption
                data_fp16 = data if data.dtype == np.float16 else data.astype(np.float16)
                buf_view = self._tensor_np(name, np.float16)
                flat = data_fp16.ravel()
                buf_view[:flat.size] = flat
                continue

            if name in self._int8_matmul_inputs:
                # INT8 matmul input: scatter as INT8 with C2=16
                data_int8 = data.astype(np.int8) if data.dtype != np.int8 else data
                _, M, K, K_al, Mp = meta
                buf_view = self._tensor_np(name, np.int8)
                if _HAS_NEON:
                    G = K_al // 16
                    result = scatter_feature_int8_neon(data_int8, M, K, G, Mp)
                    np.copyto(buf_view[:result.size], result)
                else:
                    scatter_feature(buf_view, data_int8, M, K, K_al, Mp, 16)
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
                        scatter_feature(buf_view, data_fp16, M, K, K_al, Mp, 8)
                elif meta[0] == 'flat':
                    # e.g. 3-D SDPA inputs read by CPU tasks.
                    self._tensor_np(name, np.float16)[:data_fp16.size] = data_fp16.ravel()
                else:
                    raise ValueError(f"input '{name}': unknown scatter layout {meta[0]!r}")

        # 2. Sync input regions to device (per-region, inputs are scattered).
        # Weights are synced once at compile time and don't change.
        if self._mem_cacheable:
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
            if self._mem_cacheable and self._output_sync_range:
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
                    # Sync NPU outputs needed by next CPU group (range-based)
                    if self._mem_cacheable and sync_from:
                        off, sz = sync_from
                        self.device.sync_from_device(self.mem, offset=off, size=sz)

                elif seg[0] == 'cpu_group':
                    _, task_list, sync_to = seg
                    for cpu_task, inp_names, out_names in task_list:
                        self._trace_log('SEG_CPU', f"cpu_op={cpu_task.cpu_op}")
                        cpu_inputs = self._gather_cpu_inputs(cpu_task, inp_names, outputs)
                        cpu_results = CPU_OPS[cpu_task.cpu_op](cpu_inputs, cpu_task.op_params)
                        self._scatter_cpu_outputs(cpu_task, out_names, cpu_results, outputs)

                    # ONE sync for all CPU outputs in this phase
                    if self._mem_cacheable and sync_to:
                        off, sz = sync_to
                        self.device.sync_to_device(self.mem, offset=off, size=sz)

            self._last_hw_ns = total_hw_ns
            self._trace_log('SUBMIT', f"segmented: {len(self._exec_segments)} segments  "
                            f"hw_elapsed={self._last_hw_ns/1e6:.3f}ms")

            # Sync final output regions from device (range-based)
            if self._mem_cacheable and self._output_sync_range:
                off, sz = self._output_sync_range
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
            if _HAS_NEON:
                G = K_al // 16
                result = scatter_feature_int8_neon(data_int8, M, K, G, Mp)
                np.copyto(buf_view[:result.size], result)
            else:
                scatter_feature(buf_view, data_int8, M, K, K_al, Mp, 16)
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
                    scatter_feature(buf_view, data_fp16, M, K, K_al, Mp, 8)
            elif meta[0] == 'flat':
                buf_view[:data_fp16.size] = data_fp16.ravel()

        # Sync this input region to device
        if self._mem_cacheable:
            for off, sz in self._input_sync_regions:
                # Check if this region covers our tensor
                t_off = self.tensor_offsets[name]
                t_sz = self.tensor_sizes[name]
                if off <= t_off < off + sz:
                    self.device.sync_to_device(self.mem, offset=off, size=sz)
                    break

        # Reset Phase 1 tracking on first write since last execute
        if self._cpu_cache_valid and self._sdpa_preprocess:
            self._sdpa_phase1_inputs_done = set()
            self._sdpa_phase1_ready = False

        self._cpu_cache_valid = False   # inputs changed, must re-run CPU tasks
        self._inputs_synced = True      # we just synced this input to device

        # SDPA Phase 1 preprocessing: pack K/V weights and scatter Q
        # directly into the DMA buffer using fused C/NEON functions.
        if name in self._sdpa_preprocess:
            fmeta = self._sdpa_fused.get(name) if self._sdpa_fused else None
            if fmeta is not None:
                # Fast path: single C call packs all groups directly into DMA
                data_fp16 = data if data.dtype == np.float16 else data.astype(np.float16)
                if data_fp16.ndim == 3:
                    data_fp16 = data_fp16.reshape(data_fp16.shape[-2],
                                                  data_fp16.shape[-1])
                ftype = fmeta['type']
                if ftype == 'pack_k':
                    sdpa_pack_k_all_neon(
                        data_fp16, self.mem._mmap, fmeta['dst_offsets'],
                        fmeta['S_k'], fmeta['D'], fmeta['kv_num_heads'],
                        fmeta['scale'], fmeta['K_al'], fmeta['N_al'])
                elif ftype == 'pack_v':
                    sdpa_pack_v_all_neon(
                        data_fp16, self.mem._mmap, fmeta['dst_offsets'],
                        fmeta['S_k'], fmeta['D'], fmeta['kv_num_heads'],
                        fmeta['K_al'], fmeta['N_al'])
                elif ftype == 'slice_q':
                    sdpa_slice_q_all_neon(
                        data_fp16, self.mem._mmap, fmeta['dst_offsets'],
                        fmeta['S'], fmeta['D'], fmeta['num_heads'],
                        fmeta['kv_num_heads'], fmeta['rep'],
                        fmeta['G'], fmeta['Mp'])
            else:
                # Fallback: Python CPU ops + scatter
                data_f32 = data.astype(np.float32, copy=False)
                if data_f32.ndim == 3:
                    data_f32 = data_f32.reshape(data_f32.shape[-2],
                                                data_f32.shape[-1])
                dummy_outputs = {}
                for cpu_task, out_names in self._sdpa_preprocess[name]:
                    cpu_results = CPU_OPS[cpu_task.cpu_op](
                        [data_f32], cpu_task.op_params)
                    self._scatter_cpu_outputs(
                        cpu_task, out_names, cpu_results, dummy_outputs)

            # Sync Phase 1 output regions to device
            if self._mem_cacheable and name in self._sdpa_phase1_sync:
                off, sz = self._sdpa_phase1_sync[name]
                self.device.sync_to_device(self.mem, offset=off, size=sz)

            self._sdpa_phase1_inputs_done.add(name)
            if self._sdpa_phase1_inputs_done >= set(self._sdpa_preprocess.keys()):
                self._sdpa_phase1_ready = True

    def execute(self):
        """Run NPU inference without scatter/gather.

        Assumes inputs are already in the DMA buffer (via write_input or
        a previous execution whose output feeds this model's input).
        Returns hw_elapsed_ns.
        """
        if self._closed:
            raise RuntimeError("CompiledModel is closed")

        # Sync input regions to device — skip if write_input() already did it
        if self._mem_cacheable and not self._inputs_synced:
            for off, sz in self._input_sync_regions:
                self.device.sync_to_device(self.mem, offset=off, size=sz)
        self._inputs_synced = False  # reset for next call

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
            cache_hit = self._cpu_cache_valid
            if cache_hit and self._cached_task_buf is not None:
                # Fast path: all DMA buffer contents are valid from previous
                # run.  Submit ALL NPU tasks as one PC-chained ioctl
                # using the combined regcmd buffer.
                hw_ns = self.device.submit(
                    self._cached_task_buf, core_mask=self._cached_core_mask,
                    num_tasks=1, task_start=0)
                total_hw_ns += hw_ns or 0
            else:
                # Use Phase 1-stripped segments when write_input() already
                # ran slice_q / pack_kv for all SDPA inputs.
                segments = (self._exec_segments_no_phase1
                            if self._sdpa_phase1_ready
                            else self._exec_segments)
                outputs = {}
                for seg in segments:
                    if seg[0] == 'npu':
                        _, seg_groups, sync_from = seg
                        for g_start, g_count, g_mask in seg_groups:
                            hw_ns = self.device.submit(
                                self.task_buf, core_mask=g_mask,
                                num_tasks=g_count, task_start=g_start)
                            total_hw_ns += hw_ns or 0
                        # Sync NPU outputs needed by CPU tasks
                        if self._mem_cacheable and sync_from:
                            off, sz = sync_from
                            self.device.sync_from_device(self.mem, offset=off, size=sz)
                    elif seg[0] == 'cpu_group':
                        _, task_list, sync_to = seg
                        for cpu_task, inp_names, out_names in task_list:
                            cpu_inputs = self._gather_cpu_inputs(cpu_task, inp_names, outputs)
                            cpu_results = CPU_OPS[cpu_task.cpu_op](cpu_inputs, cpu_task.op_params)
                            self._scatter_cpu_outputs(cpu_task, out_names, cpu_results, outputs)
                        # ONE sync for all CPU outputs in this phase
                        if self._mem_cacheable and sync_to:
                            off, sz = sync_to
                            self.device.sync_to_device(self.mem, offset=off, size=sz)
                self._cpu_cache_valid = True

        # Sync output regions from device (single range-based sync)
        if self._mem_cacheable and self._output_sync_range:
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
            out = self._tensor_np(name, np.float16)
            if _HAS_NEON:
                G = N_al // 8
                return gather_conv_output_neon(out, G, M, N, Mp)
            else:
                return gather_feature(out, M, N, N_al, Mp, C2)
        elif meta[0] == 'flat':
            _, shape = meta
            total = 1
            for d in shape:
                total *= d
            raw = self._tensor_np(name, np.float16)
            return raw[:total].reshape(shape)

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
                out = self._tensor_np(name, np.float16)
                if _HAS_NEON:
                    G = N_al // 8
                    outputs[name] = gather_conv_output_neon(out, G, M, N, Mp)
                else:
                    outputs[name] = gather_feature(out, M, N, N_al, Mp, C2)
            elif meta[0] == 'flat':
                _, shape = meta
                total = 1
                for d in shape:
                    total *= d
                raw = self._tensor_np(name, np.float16)
                outputs[name] = raw[:total].reshape(shape)

    def _gather_cpu_inputs(self, cpu_task, inp_names, outputs, dma_cache=None):
        """Gather inputs for a CPU task from DMA buffer or outputs dict.

        *dma_cache* is an optional dict for caching DMA buffer reads within
        a CPU group — avoids re-reading the same tensor (e.g. K read by 8
        pack_k tasks).
        """
        cpu_inputs = []
        for i, inp_name in enumerate(inp_names):
            if inp_name in outputs:
                # Input was already gathered as a graph output or CPU output
                cpu_inputs.append(outputs[inp_name].astype(np.float32))
            elif dma_cache is not None and inp_name in dma_cache:
                cpu_inputs.append(dma_cache[inp_name])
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
                            arr = gather_feature(out_data, M, N, N_al, Mp, C2)
                    else:
                        arr = npu_data.astype(np.float32)
                    if dma_cache is not None:
                        dma_cache[inp_name] = arr
                    cpu_inputs.append(arr)
                elif shape is not None:
                    total_elems = 1
                    for d in shape:
                        total_elems *= d
                    raw = self._tensor_np(inp_name, np.float16)[:total_elems]
                    arr = raw.reshape(shape).astype(np.float32)
                    if dma_cache is not None:
                        dma_cache[inp_name] = arr
                    cpu_inputs.append(arr)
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
                    if meta[0] == 'weight_pack':
                        _, K_wp, N_wp = meta
                        from .weight_pack import pack_weights_fp16
                        pack_weights_fp16(self._tensor_buf_view(out_name),
                                          result_fp16, K_wp, N_wp)
                    elif meta[0] == 'matmul':
                        buf = self._tensor_np(out_name, np.float16)
                        _, M, K, K_al, Mp = meta
                        if _HAS_NEON:
                            G = K_al // 8
                            result_neon = scatter_feature_neon(result_fp16, M, K, G, Mp)
                            np.copyto(buf[:result_neon.size], result_neon)
                        else:
                            scatter_feature(buf, result_fp16, M, K, K_al, Mp, 8)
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
        """Return a _BufferView (has .as_np()) for weight packing functions."""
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
            if self._mem_cacheable:
                self.device.sync_to_device(self.mem, offset=arena_off, size=arena_size)
            return

        if slot < 0 or slot >= num_slots:
            raise IndexError(f"KV slot {slot} out of range [0, {num_slots})")
        off = arena_off + slot * slot_size
        self.mem._mmap[off:off + slot_size] = bytes(slot_size)
        if self._mem_cacheable:
            self.device.sync_to_device(self.mem, offset=off, size=slot_size)

    # ------------------------------------------------------------------
    # Weight swapping
    # ------------------------------------------------------------------

    def repack_weights(self, weights):
        """Re-pack weights into existing DMA buffer and sync to device.

        Used for layer-wise weight swapping: all layers share the same
        CompiledModel (same graph shape), and weights are swapped before
        each layer's inference.

        Handles both directly-allocated weights (matmul B, conv2d weights) and
        derived weights (row_broadcast bias/LN weight/bias) whose source tensor
        is in *weights*.

        Args:
            weights: Dict mapping weight tensor name to numpy array.
        """
        synced = set()
        for wname, wdata in weights.items():
            if wname not in self.tensor_offsets:
                continue
            buf_view = self._tensor_buf_view(wname)
            info = self.tensor_infos[wname]
            from .weight_pack import pack_weight
            prec = self._matmul_weight_precision.get(wname, "float16")
            pack_weight(buf_view, wdata, wname,
                        self._conv2d_weight_meta, self._conv2d_bias_meta,
                        info.shape, precision=prec)
            synced.add(wname)

        # Recompute derived weights whose source tensor was repacked
        for dname, spec in self._derived_weights.items():
            if dname not in self.tensor_offsets:
                continue
            if not isinstance(spec, dict) or spec.get('op') != 'row_broadcast':
                continue
            source_name = spec['source']
            if source_name not in weights:
                continue
            M_bcast = spec['M']
            K_bcast = spec['K']
            src = weights[source_name].astype(np.float16).ravel()[:K_bcast]
            tiled = np.tile(src.reshape(1, -1), (M_bcast, 1))
            K_al = _align_up(K_bcast, 16)
            Mp = _pad_m(M_bcast)
            G = K_al // 8
            buf = self._tensor_np(dname, np.float16)
            if _HAS_NEON:
                result = scatter_feature_neon(tiled, M_bcast, K_bcast, G, Mp)
            else:
                result = scatter_feature(tiled, M_bcast, K_bcast, G, Mp)
            np.copyto(buf[:result.size], result)
            synced.add(dname)

        # Sync weight regions to device
        if self._mem_cacheable:
            for wname in synced:
                off = self.tensor_offsets[wname]
                sz = self.tensor_sizes[wname]
                self.device.sync_to_device(self.mem, offset=off, size=sz)
        self._cpu_cache_valid = False

    def snapshot_weights(self):
        """Snapshot current packed weights from DMA buffer.

        Returns a dict {weight_name: bytes} that can be passed to
        restore_weights() for fast weight swapping (memcpy, no repacking).
        """
        snap = {}
        for wname in self._weight_names:
            if wname not in self.tensor_offsets:
                continue
            off = self.tensor_offsets[wname]
            sz = self.tensor_sizes[wname]
            snap[wname] = bytes(self.mem._mmap[off:off + sz])
        return snap

    def restore_weights(self, snapshot):
        """Restore pre-packed weights via fast memcpy + sync.

        Args:
            snapshot: Dict from snapshot_weights().
        """
        lo = None
        hi = None
        for wname, data in snapshot.items():
            off = self.tensor_offsets[wname]
            sz = len(data)
            self.mem._mmap[off:off + sz] = data
            if lo is None or off < lo:
                lo = off
            end = off + sz
            if hi is None or end > hi:
                hi = end
        # Single contiguous sync for all weight regions
        if lo is not None and self._mem_cacheable:
            self.device.sync_to_device(self.mem, offset=lo, size=hi - lo)

    def snapshot_weight_region(self):
        """Snapshot the contiguous weight region as a single blob.

        More efficient than :meth:`snapshot_weights` — stores one ``bytes``
        object covering the entire weight region (including any inter-weight
        gaps) instead of per-weight dicts.

        Returns ``(lo_offset, blob_bytes)`` or ``None`` if no weights.
        """
        offsets = []
        for wname in self._weight_names:
            if wname in self.tensor_offsets:
                off = self.tensor_offsets[wname]
                sz = self.tensor_sizes[wname]
                offsets.append((off, sz))
        if not offsets:
            return None
        lo = min(o for o, _ in offsets)
        hi = max(o + s for o, s in offsets)
        return (lo, bytes(self.mem._mmap[lo:hi]))

    def restore_weight_region(self, region):
        """Restore a weight region snapshot via single memcpy.

        Args:
            region: Tuple from :meth:`snapshot_weight_region`.
        """
        if region is None:
            return
        lo, blob = region
        self.mem._mmap[lo:lo + len(blob)] = blob
        if self._mem_cacheable:
            self.device.sync_to_device(self.mem, offset=lo, size=len(blob))

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self):
        """Free device buffers and close device (if owned)."""
        if self._closed:
            return
        self._closed = True
        self.device.free(self.mem)
        self.device.free(self.regcmd_buf)
        for buf in self._lut_regcmd_bufs:
            self.device.free(buf)
        self.device.free(self.task_buf)
        if self._cached_task_buf is not None:
            self.device.free(self._cached_task_buf)
            self.device.free(self._cached_regcmd_buf)
        n_bufs = 3 + len(self._lut_regcmd_bufs)
        if self._owns_device:
            self.device.close()
            self._trace_log('CLOSE', f'freed {n_bufs} buffers, closed device')
        else:
            self._trace_log('CLOSE', f'freed {n_bufs} buffers (shared device kept open)')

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
