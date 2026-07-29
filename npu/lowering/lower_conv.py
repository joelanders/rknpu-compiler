# SPDX-License-Identifier: GPL-3.0-or-later
"""Lowering function for Conv2DOp."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .dispatch import register
from npu.ir.ops import Conv2DOp

if TYPE_CHECKING:
    from npu.lowering.context import LoweringContext


def _attach_ir_tensors(op: Conv2DOp, task):
    """Wire IR tensor references onto an AbstractConv2DTask."""
    task._ir_inputs = [op.input, op.weight]
    if op.bias is not None:
        task._ir_inputs.append(op.bias)
    task._ir_outputs = [op.output]


def _residual_task(op: Conv2DOp, H_out: int, W_out: int, N: int):
    """Residual add as its own elementwise task, in place on the conv output.

    The DPU's fused residual path (ERDMA) reads its operand as 16-channel
    32-byte atoms, while conv outputs are written as 8-channel surfaces, so a
    fused residual coming from an earlier layer is read with the wrong
    layout.  The standalone EW Add reads the 8-channel layout correctly.
    """
    from npu.backend.abstract import AbstractElementwiseTask
    from npu.backend.alignment import align_up, pad_m
    t = AbstractElementwiseTask(
        op_name=f"{op.name}_residual",
        op_type="Add",
        n_inputs=2,
        shape=(H_out * W_out, N),
    )
    t._ir_inputs = [op.output, op.residual]
    t._ir_outputs = [op.output]
    t.conv_residual_meta = (N, H_out, W_out, align_up(N, 16), pad_m(H_out * W_out))
    return t


def _dw_bias_task(op: Conv2DOp, ctx, H_out: int, W_out: int, C: int,
                  clip_max: float):
    """Depthwise bias (+ activation) as a separate EW Add.

    In depthwise mode the DPU's per-channel operand readers (BS/BRDMA and
    BN/NRDMA alike) give channel c the value at index 32*(c//32) + c%16, so
    channels 16..31 of every 32-channel group get the bias of channels
    0..15.  The EW Add reads a full [H_out*W_out, C] bias tensor instead,
    and applies the activation after the add.
    """
    from npu.backend.abstract import AbstractElementwiseTask
    from npu.ir.tensors import Tensor as _Tensor
    M = H_out * W_out
    bias_full = _Tensor(f"{op.name}_bias_full", (M, C), "float16")
    ctx.npu_graph.derived_weights[bias_full.name] = {
        'source': op.bias.name, 'op': 'row_broadcast', 'M': M, 'K': C,
    }
    t = AbstractElementwiseTask(
        op_name=f"{op.name}_bias", op_type="Add", n_inputs=2, shape=(M, C))
    t._ir_inputs = [op.output, bias_full]
    t._ir_outputs = [op.output]
    t.relu = bool(op.relu or clip_max > 0)
    t.clip_max = clip_max
    return t


def _with_residual(op, compute_task, tasks, ctx=None, clip_max=0.0):
    """Finish a mode-0 lowering: wire tensors, split off DW bias and residual."""
    for t in tasks:
        if not hasattr(t, '_ir_inputs'):
            _attach_ir_tensors(op, t)
    tasks = list(tasks)
    if getattr(compute_task, 'is_depthwise', False) and op.bias is not None:
        for t in tasks:
            t.has_bias = False
            t.relu = False
            t.clip_max = 0.0
            t._ir_inputs = [op.input, op.weight]
        tasks.append(_dw_bias_task(op, ctx, compute_task.H_out,
                                   compute_task.W_out, compute_task.N, clip_max))
    if op.residual is not None:
        tasks.append(_residual_task(op, compute_task.H_out,
                                    compute_task.W_out, compute_task.N))
    return tasks if len(tasks) > 1 else tasks[0]


@register(Conv2DOp)
def lower_conv2d(op: Conv2DOp, ctx: LoweringContext):
    """Lower to AbstractConv2DTask, optionally followed by bias EW task."""
    from npu.backend.abstract import AbstractConv2DTask, AbstractElementwiseTask

    # Extract dimensions from tensor shapes
    # Input: [H, W, C]
    inp_shape = op.input.shape
    H, W, C = inp_shape

    # Weight: [N, C, kH, kW]
    w_shape = op.weight.shape
    N = w_shape[0]

    kH, kW = op.kernel_size
    stride = op.strides[0]  # must be equal

    pad_top, pad_bottom, pad_left, pad_right = op._compute_padding()

    # Conv2DOp._validate() already rejects grouped and dilated convolutions at
    # construction, but `groups` is a plain mutable field and other passes edit
    # ops in place, so re-check here: the descriptor builders accept `groups`
    # and never read it, and a grouped conv that slipped through would compile
    # to a dense one and return wrong numbers with no error.
    if op.groups != 1 and op.groups != C:
        raise NotImplementedError(
            f"lower_conv2d({op.name}): groups={op.groups} with C={C} is a "
            f"grouped convolution, which the backend does not implement — "
            f"fill_conv_mode0_descriptors() ignores its `groups` argument, so "
            f"this would silently become a dense convolution. Only groups=1 "
            f"and groups=C are supported."
        )
    if tuple(getattr(op, 'dilations', (1, 1))) != (1, 1):
        raise NotImplementedError(
            f"lower_conv2d({op.name}): dilations="
            f"{tuple(op.dilations)} is not supported anywhere in the backend."
        )

    is_depthwise = op.groups > 1 and op.groups == C
    # Faithful activation: `relu` says whether there is a clamp at 0, and
    # `clip_max` says whether there is an upper bound (6.0 for ReLU6, 0.0 for a
    # plain ReLU).  This used to be `6.0 if op.relu else 0.0`, which turned
    # every fused ReLU into a ReLU6 — correct for MobileNet, wrong for ResNet.
    clip_max = float(op.clip_max) if op.relu else 0.0

    if op.mode == 0:
        # Mode 0: general convolution via im2col + MAC
        conv_mode = getattr(op, '_force_conv_mode', 0)

        if conv_mode == 3 and op.relu and clip_max != 6.0:
            # _fill_conv_mode3_descriptors() passes force_clip6=True, hardwiring
            # bn_relux_cmp to float32(6.0).  Mode 3 therefore cannot express a
            # plain ReLU.  Reject rather than emit a clamp nobody asked for.
            raise NotImplementedError(
                f"lower_conv2d({op.name}): conv_mode=3 (CHANNEL_EXT) hardwires "
                f"the activation to Clip(0, 6) in "
                f"npu/backend/_cna_regcfg.py:_fill_conv_mode3_descriptors "
                f"(force_clip6=True), but this op asks for "
                f"{'ReLU' if clip_max == 0.0 else f'Clip(0, {clip_max})'}. "
                f"Fixing this needs force_clip6 replaced by the task's real "
                f"clip_max in the backend."
            )

        compute_task = AbstractConv2DTask(
            op_name=op.name,
            C=C,
            H=H,
            W=W,
            N=N,
            kH=kH,
            kW=kW,
            stride=stride,
            mode=0,
            groups=op.groups,
            conv_mode=conv_mode,
            pad_top=pad_top,
            pad_bottom=pad_bottom,
            pad_left=pad_left,
            pad_right=pad_right,
            relu=op.relu,
            has_bias=op.bias is not None,
            has_residual=False,
            clip_max=clip_max,
            is_depthwise=is_depthwise,
        )

        # Mode 3 (CHANNEL_EXT): generate N tasks, one per output channel
        if conv_mode == 3:
            tasks = []
            for n_idx in range(N):
                task = AbstractConv2DTask(
                    op_name=f"{op.name}_m3ch{n_idx}",
                    C=C, H=H, W=W, N=N,
                    kH=kH, kW=kW, stride=stride, mode=0,
                    conv_mode=3,
                    pad_top=pad_top, pad_bottom=pad_bottom,
                    pad_left=pad_left, pad_right=pad_right,
                    relu=op.relu,
                    has_bias=op.bias is not None,
                    has_residual=False,
                    clip_max=clip_max,
                    mode3_n_idx=n_idx,
                )
                _attach_ir_tensors(op, task)
                tasks.append(task)
            return _with_residual(op, compute_task, tasks, ctx, clip_max)

        # Check if M-tiling needed.
        M = compute_task.H_out * compute_task.W_out
        Mp = ((M + 3) // 4) * 4 if M > 1 else M
        max_m = 1020  # largest multiple of 4 where Mp + 1 <= 1023

        needs_m_tiling = False
        H_tile_max = 0
        if is_depthwise:
            from npu.hardware import NPU_CBUF_BANK_SIZE, NPU_CBUF_BANKS
            from npu.backend.alignment import align_up as _au
            C_al32 = _au(C, 32)
            fd_min = kH * W * C_al32 * 2  # minimum feature data (kH rows)
            wb_full = C_al32 * kH * kW * 2
            fdb_min = (fd_min + NPU_CBUF_BANK_SIZE - 1) // NPU_CBUF_BANK_SIZE
            wbb = (wb_full + NPU_CBUF_BANK_SIZE - 1) // NPU_CBUF_BANK_SIZE

            if fdb_min + wbb > NPU_CBUF_BANKS:
                # Channel tiling: find largest 32-aligned C_tile that fits
                C_tile = C_al32
                while C_tile > 32:
                    C_tile -= 32
                    fd_t = kH * W * C_tile * 2
                    wb_t = C_tile * kH * kW * 2
                    fd_b = (fd_t + NPU_CBUF_BANK_SIZE - 1) // NPU_CBUF_BANK_SIZE
                    wb_b = (wb_t + NPU_CBUF_BANK_SIZE - 1) // NPU_CBUF_BANK_SIZE
                    if fd_b + wb_b <= NPU_CBUF_BANKS:
                        break

                tasks = []
                c = 0
                while c < C:
                    ct = min(C_tile, C - c)
                    tile = AbstractConv2DTask(
                        op_name=f"{op.name}_ctile{len(tasks)}",
                        C=C, H=H, W=W, N=N,
                        kH=kH, kW=kW, stride=stride, mode=0,
                        groups=op.groups,
                        pad_top=pad_top, pad_bottom=pad_bottom,
                        pad_left=pad_left, pad_right=pad_right,
                        relu=op.relu,
                        has_bias=op.bias is not None,
                        clip_max=clip_max,
                        is_depthwise=True,
                        c_tile_offset=c,
                        c_tile_channels=ct,
                    )
                    _attach_ir_tensors(op, tile)
                    tasks.append(tile)
                    c += C_tile
                return _with_residual(op, compute_task, tasks, ctx, clip_max)

            # No channel tiling needed — check M-tiling
            fd_per_row = W * C_al32 * 2  # bytes per input row as buffered (C padded to 32)
            wb = max(1, wbb)
            db = NPU_CBUF_BANKS - wb
            max_h_input = db * NPU_CBUF_BANK_SIZE // fd_per_row if fd_per_row > 0 else H
            if H > max_h_input:
                needs_m_tiling = True
                H_tile_max = (max_h_input - kH) // stride + 1
                if H_tile_max < 1:
                    H_tile_max = 1
        else:
            if Mp + 1 > 1023:
                needs_m_tiling = True
                H_tile_max = max_m // compute_task.W_out
                if H_tile_max < 1:
                    raise ValueError(f"Single row W_out={compute_task.W_out} exceeds max M={max_m}")
            if kH == 1 and kW == 1:
                from npu.backend.tiling import compute_m_tile
                from npu.backend.alignment import align_up as _align_up
                K_eff = _align_up(C, 32)
                m_tile_cbuf = compute_m_tile(K_eff, Mp, N=N)
                if m_tile_cbuf < Mp:
                    needs_m_tiling = True
                    h_cbuf = m_tile_cbuf // compute_task.W_out
                    if h_cbuf < 1:
                        h_cbuf = 1
                    if H_tile_max == 0 or h_cbuf < H_tile_max:
                        H_tile_max = h_cbuf

        if kH > 1 or kW > 1:
            # Each tile's input rows must fit the CBUF data banks: the
            # descriptor's own H-tiling is skipped for M-tiled tasks.  At
            # stride 2 a 12-row tile reads 25 input rows, which would
            # overflow CBUF for C = 64 at W = 160 and corrupt the later rows
            # of every tile.
            from npu.hardware import NPU_CBUF_BANK_SIZE as _BANK, NPU_CBUF_BANKS as _NB
            from npu.backend.alignment import align_up as _au
            from npu.runtime.weight_pack import mode0_weight_channels as _cwt
            wbpk = _cwt(C) * kH * kW * 2
            wb = min(-(-N * wbpk // _BANK), _NB - 1)
            if wb < 3 and N * wbpk > wb * _BANK:
                wb = 3
            row_bytes = W * _au(C, 16) * 2
            max_rows_in = (_NB - wb) * _BANK // row_bytes
            h_fit = (max_rows_in - kH) // stride + 1
            if h_fit < 1:
                h_fit = 1
            if h_fit < compute_task.H_out and (not needs_m_tiling or h_fit < H_tile_max):
                # Also when M itself is small: the descriptor's internal
                # H-tiling (for an untiled conv whose input exceeds CBUF)
                # is wrong past the first H-tile at stride 2.
                needs_m_tiling = True
                H_tile_max = h_fit

        if needs_m_tiling:
            # Split along H_out rows
            W_out = compute_task.W_out
            H_out = compute_task.H_out

            tasks = []
            h = 0
            while h < H_out:
                h_tile = min(H_tile_max, H_out - h)
                tile = AbstractConv2DTask(
                    op_name=f"{op.name}_mtile{len(tasks)}",
                    C=C, H=H, W=W, N=N,
                    kH=kH, kW=kW, stride=stride, mode=0,
                    groups=op.groups,
                    pad_top=pad_top, pad_bottom=pad_bottom,
                    pad_left=pad_left, pad_right=pad_right,
                    relu=op.relu,
                    has_bias=op.bias is not None,
                    has_residual=False,
                    clip_max=clip_max,
                    is_depthwise=is_depthwise,
                    is_mtile=True,
                    m_offset=h * W_out,
                    H_tile_out=h_tile,
                )
                _attach_ir_tensors(op, tile)
                tasks.append(tile)
                h += h_tile
            return _with_residual(op, compute_task, tasks, ctx, clip_max)

        # Bias and activation run in the conv's DPU pipeline; a residual add
        # becomes a separate EW task (see _residual_task).
        return _with_residual(op, compute_task, [compute_task], ctx, clip_max)
    else:
        # Mode 6: legacy direct spatial convolution (C <= 32, no padding).
        # Mode 6 has no BN clip stage, so an upper bound cannot be honoured.
        if clip_max > 0.0:
            raise NotImplementedError(
                f"lower_conv2d({op.name}): mode 6 (direct spatial) cannot apply "
                f"an upper activation bound (asked for Clip(0, {clip_max})); it "
                f"only supports a plain ReLU. Use mode=0."
            )
        compute_task = AbstractConv2DTask(
            op_name=op.name,
            C=C,
            H=H,
            W=W,
            N=N,
            kH=kH,
            kW=kW,
            stride=stride,
            mode=6,
            padding=0,
            relu=op.relu,
        )

        if op.bias is None:
            return compute_task

        # Mode 6: Bias as separate EW Add task
        bias_task = AbstractElementwiseTask(
            op_name=f"{op.name}_bias",
            op_type="Add",
            n_inputs=2,
            shape=op.output.shape,
        )
        bias_task._ir_inputs = [op.output, op.bias]
        bias_task._ir_outputs = [op.output]
        return [compute_task, bias_task]
