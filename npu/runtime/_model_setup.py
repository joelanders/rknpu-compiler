# SPDX-License-Identifier: GPL-3.0-or-later
"""CompiledModel setup helpers — extracted from CompiledModel.__init__.

These functions build submit groups, pack weights, compute scatter/gather
metadata, and build execution segments.  They are pure computation that
reads from the ExecPlan and writes into pre-allocated buffers.
"""

import warnings

import numpy as np

from ..backend.alignment import align_up as _align_up, pad_m as _pad_m
from .device import (CoreMaskWarning, SINGLE_CORE_MASKS, VALID_CORE_MASKS,
                     lowest_core)

# Weight packing
from .weight_pack import pack_weight
from .scatter_gather import scatter_conv2d_feature
from .npu_transpose import scatter_feature_neon
from .cpu_ops import CPU_OPS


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
    from ..backend.pc_chaining import (patch_pc_chain, patch_pc_chain_mode6,
                                      patch_pc_chain_task1, patch_pc_chain_ppu,
                                      patch_pc_chain_ew,
                                      patch_pc_chain_combined_lut)
    from ..backend.regcmd_gen import _REGCMD_COUNT_TASK1
    from ..hardware import (TASK_ENABLE_MASK_MODE6, TASK_PPU_ENABLE_MASK,
                            TASK_EW_ENABLE_MASK, REGCMD_COUNT_COMBINED_LUT)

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
            if n_cmds_i == REGCMD_COUNT_COMBINED_LUT:
                patch_pc_chain_combined_lut(task_ops, next_dma, next_n_cmds)
            else:
                patch_pc_chain_ew(task_ops, next_dma, next_n_cmds)
        elif task.enable_mask == TASK_ENABLE_MASK_MODE6:
            if n_cmds_i == _REGCMD_COUNT_TASK1:
                patch_pc_chain_task1(task_ops, next_dma, next_n_cmds)
            else:
                patch_pc_chain_mode6(task_ops, next_dma, next_n_cmds)
        else:
            patch_pc_chain(task_ops, next_dma, next_n_cmds)


def _apply_pc_chaining_separate(plan, regcmd_bufs, task_dma_addrs, start, count):
    """PC-chain tasks that live in separate DMA buffers.

    Like _apply_pc_chaining_range, but each task's regcmds are in their own
    DMA buffer (regcmd_bufs[i]).  The PC tail of task i is patched to point
    to regcmd_bufs[i+1].dma_addr.
    """
    from ..backend.pc_chaining import (patch_pc_chain, patch_pc_chain_mode6,
                                      patch_pc_chain_task1, patch_pc_chain_ppu,
                                      patch_pc_chain_ew,
                                      patch_pc_chain_combined_lut)
    from ..backend.regcmd_gen import _REGCMD_COUNT_TASK1
    from ..hardware import (TASK_ENABLE_MASK_MODE6, TASK_PPU_ENABLE_MASK,
                            TASK_EW_ENABLE_MASK, REGCMD_COUNT_COMBINED_LUT)

    for i in range(start, start + count - 1):
        n_cmds_i = len(plan.tasks[i].regcmds)
        task_ops = regcmd_bufs[i].as_np(np.uint64, count=n_cmds_i)

        next_dma = task_dma_addrs[i + 1]
        next_n_cmds = len(plan.tasks[i + 1].regcmds)

        task = plan.tasks[i]
        if task.enable_mask == TASK_PPU_ENABLE_MASK:
            patch_pc_chain_ppu(task_ops, next_dma, next_n_cmds)
        elif task.enable_mask == TASK_EW_ENABLE_MASK:
            if n_cmds_i == REGCMD_COUNT_COMBINED_LUT:
                patch_pc_chain_combined_lut(task_ops, next_dma, next_n_cmds)
            else:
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

    Implements the ``as_np()`` interface expected by weight packing
    functions (pack_weights_fp16, etc.).
    """
    __slots__ = ('_mmap', '_offset', 'size')

    def __init__(self, mmap_obj, offset, size):
        self._mmap = mmap_obj
        self._offset = offset
        self.size = size

    def as_np(self, dtype=np.uint8, count=-1):
        return np.frombuffer(self._mmap, dtype=dtype, count=count,
                             offset=self._offset)


def build_submit_groups(plan, num_tasks, core_mask, regcmd_array,
                        regcmd_buf_dma, lut_task_addrs, trace_fn):
    """Build submit groups from the execution plan.

    Returns (submit_groups, repeat_groups, lut_indices, cached_single_group).

    Every group returned here that holds more than one task is PC-chained by
    :func:`_apply_pc_chaining_range` below, i.e. it is a *dependency chain*.
    The RK3588 NPU runs all tasks of one job sequentially on one core, so such
    a group must be given a single-core mask: handing it 0x3/0x7 makes the
    driver split the chain over two cores, the consumer then reads the zeroed
    intermediate buffer and the model silently returns 0.0.  Parallelism has
    to come from independent submit groups, never from splitting a chain.
    """
    if core_mask not in VALID_CORE_MASKS:
        raise ValueError(
            f"core_mask=0x{core_mask:x} is not supported by the rknpu driver. "
            f"Valid masks are 0x1/0x2/0x4 (a single core), 0x3 (cores 0+1) and "
            f"0x7 (all three cores).  Non-contiguous masks such as 0x5 and 0x6 "
            f"are rejected by SUBMIT with a bare EINVAL."
        )

    # Detect LUT task boundaries
    lut_upload_indices = set()
    lut_execute_indices = set()
    for i in range(num_tasks):
        meta = plan.metadata.get(f'task_{i}', {})
        name = meta.get('name', '') if isinstance(meta, dict) else str(meta)
        if 'lut_upload' in name:
            lut_upload_indices.add(i)
        elif 'lut_exec' in name:
            lut_execute_indices.add(i)

    lut_indices = lut_upload_indices | lut_execute_indices

    cpu_break_positions = set(
        plan.metadata.get('cpu_task_positions', {}).values()
    )

    raw_groups = []
    group_start = 0
    for i in range(num_tasks):
        if i in lut_indices:
            if i > group_start:
                raw_groups.append((group_start, i - group_start))
            raw_groups.append((i, 1))
            group_start = i + 1
        elif i in cpu_break_positions:
            if i > group_start:
                raw_groups.append((group_start, i - group_start))
            group_start = i
    if group_start < num_tasks:
        raw_groups.append((group_start, num_tasks - group_start))

    # Every multi-task group below is a PC chain, so it has to be serialised
    # onto one core.  A single-task group cannot use more than one core
    # either -- the driver times out if a core named in the mask is idle --
    # so the whole plan collapses to one core.  This is not a workaround: with
    # the group structure this compiler builds there is no submit that could
    # legitimately occupy two cores at once.
    serial_mask = lowest_core(core_mask)
    chained_groups = sum(1 for _, g_count in raw_groups if g_count > 1)

    submit_groups = []
    for g_start, g_count in raw_groups:
        if g_count == 1 and g_start in lut_indices:
            submit_groups.append((g_start, g_count, 0x1))
        else:
            submit_groups.append((g_start, g_count, serial_mask))

    if core_mask not in SINGLE_CORE_MASKS:
        warnings.warn(
            f"core_mask 0x{core_mask:x} -> 0x{serial_mask:x} for this model: "
            f"{len(raw_groups)} submit group(s), {chained_groups} of them "
            f"PC-chained.  All tasks in one job execute sequentially on a "
            f"single core, so a chained group cannot be spread over cores "
            f"without the consumer racing the producer and returning zeros. "
            f"Multi-core execution needs independent submit groups issued as "
            f"separate jobs, which this plan does not have.",
            CoreMaskWarning, stacklevel=2)
        if trace_fn is not None:
            trace_fn('CORES', f"requested 0x{core_mask:x}, using "
                              f"0x{serial_mask:x} (chained groups must be "
                              f"single-core)")

    if num_tasks > 1:
        for g_start, g_count, _ in submit_groups:
            if g_count > 1:
                _apply_pc_chaining_range(
                    plan, regcmd_array, regcmd_buf_dma,
                    g_start, g_count)

    # Build repeat-run submit groups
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

    # Always include LUT uploads in repeat groups.  The DPU LUT SRAM is
    # shared across all models on the same NPU core, so another model's
    # execution can overwrite the tables between our runs.
    repeat_groups = list(submit_groups)

    # Build cached single-submit group: all repeat tasks in one chain.
    # When CPU cache is valid, we can submit ALL NPU tasks as one ioctl.
    cached_single_group = None
    if len(repeat_groups) > 1:
        # Check: all groups must share the same core_mask and be contiguous.
        masks = set(g[2] for g in repeat_groups)
        starts = [(g[0], g[1]) for g in repeat_groups]
        contiguous = all(
            starts[i][0] + starts[i][1] == starts[i + 1][0]
            for i in range(len(starts) - 1)
        )
        if len(masks) == 1 and contiguous:
            first = repeat_groups[0][0]
            total = sum(g[1] for g in repeat_groups)
            cached_single_group = (first, total, masks.pop())

    return submit_groups, repeat_groups, lut_indices, cached_single_group


def pack_model_weights(weights, npu_graph, tensor_offsets, tensor_infos,
                       tensor_np_fn, tensor_buf_view_fn,
                       matmul_weight_precision,
                       conv2d_weight_meta, conv2d_bias_meta, trace_fn,
                       mem_cacheable=True, mem_mmap=None, tensor_sizes=None):
    """Pack weights into the DMA buffer in-place.

    Processes derived weights from LayerNorm/etc decompositions, then
    packs all weight tensors using the appropriate layout.

    When *mem_cacheable* is False (write-combining DMA memory), fancy-indexed
    numpy writes cause SIGBUS.  In that case *mem_mmap* and *tensor_sizes*
    must be provided so we can shadow-pack each weight into a temp bytearray
    and memcpy into the DMA mmap.
    """
    # Process derived weights
    derived_weights = getattr(npu_graph, 'derived_weights', {})
    for dname, spec in derived_weights.items():
        if dname not in tensor_offsets:
            continue
        if isinstance(spec, np.ndarray):
            weights[dname] = spec
        elif isinstance(spec, dict) and 'data' in spec:
            weights[dname] = spec['data']
        elif isinstance(spec, dict) and spec.get('op') == 'row_broadcast':
            source_name = spec['source']
            M_bcast = spec['M']
            K_bcast = spec['K']
            if source_name in weights:
                src = weights[source_name].astype(np.float16).ravel()[:K_bcast]
                weights[dname] = np.tile(src.reshape(1, -1), (M_bcast, 1))

    # Identify feature-layout weights
    feature_weight_names = set()
    for dname, spec in derived_weights.items():
        if isinstance(spec, dict) and (
            spec.get('op') == 'row_broadcast' or spec.get('feature_layout')
        ):
            feature_weight_names.add(dname)
    # Also detect direct EW inputs that are weights (not derived).
    from npu.backend.abstract import AbstractElementwiseTask as _AEW
    _ew_input_names = set()
    for _t in npu_graph.tasks:
        if isinstance(_t, _AEW):
            for _ih in _t.inputs:
                _ew_input_names.add(_ih.name)
    for wname in weights:
        if wname in _ew_input_names and wname in tensor_offsets:
            feature_weight_names.add(wname)

    # A weight the graph does not know about is almost always a typo or a
    # rename, and silently dropping it produces a model whose weight buffer
    # keeps whatever the allocator left there — wrong numbers, no error.
    # The one legitimate exception is a weight that was *consumed* by a
    # derived weight (e.g. LayerNorm gamma folded into a row-broadcast
    # tensor): the original name no longer has a buffer of its own.
    _derived_sources = {
        spec['source'] for spec in derived_weights.values()
        if isinstance(spec, dict) and 'source' in spec
    }
    _unmatched = sorted(
        wname for wname in weights
        if wname not in tensor_offsets
        and wname not in _derived_sources
        and wname not in derived_weights
    )
    if _unmatched:
        _known = sorted(tensor_offsets)
        raise ValueError(
            f"pack_model_weights: {len(_unmatched)} weight(s) do not match any "
            f"tensor in the compiled graph and would be silently dropped, "
            f"leaving those weight buffers uninitialised: {_unmatched}.  "
            f"Graph tensors are: {_known}.  Check for a rename or a typo; if "
            f"the tensor really is unused, remove it from the weights dict."
        )

    # When uncacheable, pack_weight's fancy-indexed numpy writes cause
    # SIGBUS on WC memory.  Shadow each weight individually: pack into
    # a temp bytearray, then memcpy into the DMA mmap.
    _use_shadow = not mem_cacheable

    for wname, wdata in weights.items():
        if wname not in tensor_offsets:
            continue

        if wname in feature_weight_names:
            wdata_fp16 = wdata.astype(np.float16) if wdata.dtype != np.float16 else wdata
            if wdata_fp16.ndim == 1:
                wdata_fp16 = wdata_fp16.reshape(1, -1)
            M_fw, K_fw = wdata_fp16.shape
            K_al_fw = _align_up(K_fw, 16)
            Mp_fw = _pad_m(M_fw)
            G_fw = K_al_fw // 8
            buf = tensor_np_fn(wname, np.float16)
            result = scatter_feature_neon(wdata_fp16, M_fw, K_fw, G_fw, Mp_fw)
            # Feature scatter produces a contiguous result — safe for
            # sequential writes to uncacheable memory (no fancy indexing).
            np.copyto(buf[:result.size], result)
            trace_fn('PACK', f"'{wname}'  feature weight {M_fw}x{K_fw}")
            continue

        if _use_shadow and mem_mmap is not None and tensor_sizes is not None:
            # Pack into per-weight shadow buffer, then memcpy to mmap
            sz = tensor_sizes[wname]
            tmp = bytearray(sz)
            buf_view = _BufferView(tmp, 0, sz)
        else:
            buf_view = tensor_buf_view_fn(wname)
        info = tensor_infos[wname]
        prec = matmul_weight_precision.get(wname, "float16")
        desc = pack_weight(buf_view, wdata, wname,
                           conv2d_weight_meta, conv2d_bias_meta,
                           info.shape, precision=prec)
        if _use_shadow and mem_mmap is not None and tensor_sizes is not None:
            off = tensor_offsets[wname]
            sz = tensor_sizes[wname]
            mem_mmap[off:off + sz] = tmp
        if not desc and wname not in _derived_sources:
            # pack_weight matched no layout, so nothing was written into the
            # tensor's DMA buffer.  The tensor still has a buffer and the NPU
            # will still read it — of uninitialised memory.  Fail here rather
            # than at the numerics.  (A weight that is only *consumed* by a
            # derived tensor is exempt: its own buffer is never read.)
            raise ValueError(
                f"pack_model_weights: no packing layout matched weight "
                f"'{wname}' (shape={tuple(info.shape)}, precision={prec}).  "
                f"Its DMA buffer would be left uninitialised and the NPU "
                f"would read garbage from it.  pack_weight() handles conv2d "
                f"weights, conv2d biases and 2-D matmul weights."
            )
        trace_fn('PACK', f"'{wname}'  {desc}")


def build_io_metadata(plan, activation_names, output_names, input_infos,
                      output_infos, tensor_offsets, tensor_sizes,
                      conv2d_input_meta, conv2d_residual_meta,
                      pool_input_meta, pool_output_meta,
                      sigmoid_meta, rsqrt_meta,
                      conv2d_output_meta, matmul_outputs,
                      int8_matmul_inputs,
                      exp_meta=None):
    """Build scatter/gather metadata and sync regions.

    Returns (scatter_meta, gather_meta, input_sync_regions, output_sync_regions,
             output_sync_range).
    """
    scatter_meta = {}
    for name in activation_names:
        info = input_infos[name]
        if name in conv2d_residual_meta:
            N_r, H_out, W_out, N_al, M_pad = conv2d_residual_meta[name]
            scatter_meta[name] = ('conv2d_residual', N_r, H_out, W_out, N_al, M_pad)
        elif name in pool_input_meta:
            C_in, H_in, W_in, C_al = pool_input_meta[name]
            scatter_meta[name] = ('conv2d', C_in, H_in, W_in, C_al)
        elif name in conv2d_input_meta:
            C_in, H_in, W_in, C_al = conv2d_input_meta[name]
            scatter_meta[name] = ('conv2d', C_in, H_in, W_in, C_al)
        elif len(info.shape) == 2:
            if info.dtype == 'elementwise':
                H, C = info.shape
                C_al = _align_up(C, 16)
                Mp = _pad_m(H)
                scatter_meta[name] = ('matmul', H, C, C_al, Mp)
            else:
                M, K = info.shape
                if name in int8_matmul_inputs:
                    K_al = _align_up(K, 64)
                else:
                    K_al = _align_up(K, 32)
                Mp = _pad_m(M)
                scatter_meta[name] = ('matmul', M, K, K_al, Mp)
        else:
            # Flat input (e.g. 3D SDPA inputs processed by CPU tasks)
            scatter_meta[name] = ('flat', info.shape)

    gather_meta = {}
    for name in output_names:
        info = output_infos[name]
        if name in sigmoid_meta:
            C_sig, H_out, W_out, C_al, M_pad = sigmoid_meta[name]
            gather_meta[name] = ('conv2d', C_sig, H_out, W_out, C_al, M_pad)
        elif name in rsqrt_meta:
            C_rs, H_out, W_out, C_al, M_pad = rsqrt_meta[name]
            gather_meta[name] = ('conv2d', C_rs, H_out, W_out, C_al, M_pad)
        elif exp_meta and name in exp_meta:
            C_exp, H_out, W_out, C_al, M_pad = exp_meta[name]
            gather_meta[name] = ('conv2d', C_exp, H_out, W_out, C_al, M_pad)
        elif name in pool_output_meta:
            C_pool, H_out, W_out, C_al = pool_output_meta[name]
            gather_meta[name] = ('pool', C_pool, H_out, W_out, C_al)
        elif name in conv2d_output_meta:
            meta = conv2d_output_meta[name]
            N_conv, H_out, W_out, N_al, M_pad = meta[0], meta[1], meta[2], meta[3], meta[4]
            gather_meta[name] = ('conv2d', N_conv, H_out, W_out, N_al, M_pad)
        elif len(info.shape) == 2:
            if name in matmul_outputs:
                M, N = info.shape
                Mp = _pad_m(M)
                N_al = _align_up(N, 16)
                gather_meta[name] = ('matmul', M, N, N_al, Mp, 8)
            else:
                H, C = info.shape
                C_al = _align_up(C, 16)
                Mp = _pad_m(H)
                gather_meta[name] = ('matmul', H, C, C_al, Mp, 8)
        else:
            # Flat output (e.g. SDPA outputs written by CPU tasks)
            gather_meta[name] = ('flat', info.shape)

    input_sync_regions = []
    for name in activation_names:
        if name in tensor_offsets:
            off = tensor_offsets[name]
            sz = tensor_sizes[name]
            input_sync_regions.append((off, sz))

    output_sync_regions = []
    for name in output_names:
        if name in tensor_offsets:
            off = tensor_offsets[name]
            sz = tensor_sizes[name]
            output_sync_regions.append((off, sz))

    if output_sync_regions:
        lo = min(o for o, _ in output_sync_regions)
        hi = max(o + s for o, s in output_sync_regions)
        output_sync_range = (lo, hi - lo)
    else:
        output_sync_range = None

    return (scatter_meta, gather_meta, input_sync_regions,
            output_sync_regions, output_sync_range)


def build_exec_segments(plan, npu_graph, submit_groups, tensor_offsets,
                        tensor_sizes, gather_meta, int8_matmul_inputs,
                        trace_fn):
    """Build CPU scatter/gather metadata and execution segments.

    Returns (exec_segments, has_cpu_tasks, cpu_scatter_meta, cpu_gather_meta,
             cpu_tasks, cpu_task_details).
    """
    from npu.backend.abstract import (AbstractMatmulTask, AbstractElementwiseTask,
                                      AbstractConv2DTask, AbstractCpuTask,
                                      AbstractSoftmaxTask, AbstractLutExecuteTask)

    cpu_scatter_meta = {}
    for abstract_task in npu_graph.tasks:
        if isinstance(abstract_task, AbstractCpuTask):
            continue
        for inp_handle in abstract_task.inputs:
            name = inp_handle.name
            if name in cpu_scatter_meta:
                continue
            shape = inp_handle.shape
            if isinstance(abstract_task, AbstractMatmulTask) and len(shape) == 2:
                M, K = shape
                if name in int8_matmul_inputs:
                    K_al = _align_up(K, 64)
                else:
                    K_al = _align_up(K, 32)
                Mp = _pad_m(M)
                cpu_scatter_meta[name] = ('matmul', M, K, K_al, Mp)
            elif isinstance(abstract_task, AbstractElementwiseTask) and len(shape) == 2:
                H, C = shape
                C_al = _align_up(C, 16)
                Mp = _pad_m(H)
                cpu_scatter_meta[name] = ('matmul', H, C, C_al, Mp)
            elif isinstance(abstract_task, (AbstractSoftmaxTask, AbstractLutExecuteTask)) and len(shape) == 2:
                H, C = shape
                C_al = _align_up(C, 8)
                Mp = _pad_m(H)
                cpu_scatter_meta[name] = ('matmul', H, C, C_al, Mp)

    # Override scatter meta for CPU outputs that need weight-tiled layout
    for abstract_task in npu_graph.tasks:
        if not isinstance(abstract_task, AbstractCpuTask):
            continue
        if abstract_task.op_params.get('output_layout') == 'weight_pack':
            for out_handle in abstract_task.outputs:
                K_wp = abstract_task.op_params.get('K_wp', 0)
                N_wp = abstract_task.op_params.get('N_wp', 0)
                cpu_scatter_meta[out_handle.name] = ('weight_pack', K_wp, N_wp)

    cpu_gather_meta = {}
    for abstract_task in npu_graph.tasks:
        if isinstance(abstract_task, AbstractCpuTask):
            continue
        for out_handle in abstract_task.outputs:
            name = out_handle.name
            if name in cpu_gather_meta or name in gather_meta:
                continue
            shape = out_handle.shape
            if isinstance(abstract_task, AbstractMatmulTask) and len(shape) == 2:
                M_g, N_g = shape
                N_al = _align_up(N_g, 16)
                Mp_g = _pad_m(M_g)
                cpu_gather_meta[name] = ('matmul', M_g, N_g, N_al, Mp_g, 8)
            elif isinstance(abstract_task, AbstractElementwiseTask) and len(shape) == 2:
                H_g, C_g = shape
                C_al_g = _align_up(C_g, 16)
                Mp_g = _pad_m(H_g)
                cpu_gather_meta[name] = ('matmul', H_g, C_g, C_al_g, Mp_g, 8)
            elif isinstance(abstract_task, (AbstractSoftmaxTask, AbstractLutExecuteTask)) and len(shape) == 2:
                H_g, C_g = shape
                C_al_g = _align_up(C_g, 8)
                Mp_g = _pad_m(H_g)
                cpu_gather_meta[name] = ('matmul', H_g, C_g, C_al_g, Mp_g, 8)

    cpu_tasks = plan.metadata.get('cpu_tasks', {})
    has_cpu_tasks = len(cpu_tasks) > 0

    exec_segments = []
    cpu_task_details = []

    if has_cpu_tasks:
        cpu_positions = plan.metadata.get('cpu_task_positions', {})
        sg_idx = 0

        # Pre-group CPU tasks by hw_pos so we can collect sync regions
        # from ALL CPU tasks that follow a given NPU segment.
        from collections import defaultdict
        _cpu_by_hwpos = defaultdict(list)
        for idx, pos in cpu_positions.items():
            _cpu_by_hwpos[pos].append(idx)

        # Build raw segments (individual CPU tasks)
        raw_segments = []
        for npu_idx, hw_pos in sorted(cpu_positions.items()):
            npu_groups = []
            while sg_idx < len(submit_groups):
                g_start, g_count, g_mask = submit_groups[sg_idx]
                if g_start + g_count <= hw_pos:
                    npu_groups.append((g_start, g_count, g_mask))
                    sg_idx += 1
                else:
                    break

            if npu_groups:
                # Sync from ALL CPU tasks at this hw_pos, not just the first.
                sync_from_regions = []
                seen_sync = set()
                for cpu_idx in _cpu_by_hwpos[hw_pos]:
                    for h in cpu_tasks[cpu_idx].inputs:
                        if h.name in tensor_offsets and h.name not in seen_sync:
                            sync_from_regions.append((tensor_offsets[h.name],
                                              tensor_sizes[h.name]))
                            seen_sync.add(h.name)
                if sync_from_regions:
                    lo = min(o for o, _ in sync_from_regions)
                    hi = max(o + s for o, s in sync_from_regions)
                    sync_from_range = (lo, hi - lo)
                else:
                    sync_from_range = None
                raw_segments.append(('npu', npu_groups, sync_from_range))

            cpu_task = cpu_tasks[npu_idx]
            inp_names = [h.name for h in cpu_task.inputs]
            out_names = [h.name for h in cpu_task.outputs]
            sync_to_regions = []
            for h in cpu_task.outputs:
                if h.name in tensor_offsets:
                    sync_to_regions.append((tensor_offsets[h.name],
                                    tensor_sizes[h.name]))
            raw_segments.append(('cpu', cpu_task, inp_names, out_names,
                                 sync_to_regions))

        trailing_groups = submit_groups[sg_idx:]
        if trailing_groups:
            raw_segments.append(('npu', trailing_groups, None))

        # Group consecutive CPU segments into cpu_group with one batch sync
        pending_cpu = []       # [(cpu_task, inp_names, out_names), ...]
        pending_sync = []      # [(off, sz), ...]
        for seg in raw_segments:
            if seg[0] == 'cpu':
                _, cpu_task, inp_names, out_names, sync_regions = seg
                pending_cpu.append((cpu_task, inp_names, out_names))
                pending_sync.extend(sync_regions)
            else:
                # Flush pending CPU group before NPU segment
                if pending_cpu:
                    if pending_sync:
                        lo = min(o for o, _ in pending_sync)
                        hi = max(o + s for o, s in pending_sync)
                        group_sync = (lo, hi - lo)
                    else:
                        group_sync = None
                    exec_segments.append(('cpu_group', pending_cpu, group_sync))
                    pending_cpu = []
                    pending_sync = []
                exec_segments.append(seg)
        # Flush final CPU group
        if pending_cpu:
            if pending_sync:
                lo = min(o for o, _ in pending_sync)
                hi = max(o + s for o, s in pending_sync)
                group_sync = (lo, hi - lo)
            else:
                group_sync = None
            exec_segments.append(('cpu_group', pending_cpu, group_sync))

        for idx, cpu_task in sorted(cpu_tasks.items()):
            inp_names = [h.name for h in cpu_task.inputs]
            out_names = [h.name for h in cpu_task.outputs]
            cpu_task_details.append((cpu_task, inp_names, out_names))

        trace_fn('CPU', f"{len(cpu_tasks)} CPU tasks, "
                 f"{len(exec_segments)} execution segments")

    return (exec_segments, has_cpu_tasks, cpu_scatter_meta, cpu_gather_meta,
            cpu_tasks, cpu_task_details)
