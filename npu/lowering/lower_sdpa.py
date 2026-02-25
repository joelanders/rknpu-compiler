# SPDX-License-Identifier: GPL-3.0-or-later
"""Lowering function for SDPA (Scaled Dot-Product Attention) NPU acceleration.

Decomposes GroupQueryAttention into per-KV-head-group NPU matmuls + CPU softmax.
Pattern follows lower_norms.py: creates intermediate Tensor objects and returns
a mixed list of AbstractMatmulTask + AbstractCpuTask, wired with
_ir_inputs/_ir_outputs.

Math (per KV head group g, rep = num_heads / kv_num_heads):
  Q_g = Q[:, g*rep*D : (g+1)*rep*D]  reshaped to [S*rep, D]
  K_g = K[:, g*D : (g+1)*D]          shape [S_k, D]
  V_g = V[:, g*D : (g+1)*D]          transposed to [D, S_k]

  scores = Q_g @ K_g^T              NPU matmul [S*rep, D] @ [S_k, D]^T → [S*rep, S_k]
  attn   = softmax(scores * scale)   CPU
  out_g  = attn @ V_g               NPU matmul [S*rep, S_k] @ [D, S_k]^T → [S*rep, D]

  Reshape [S*rep, D] → [S, rep*D], concat across groups → [S, H*D]
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from npu.ir.tensors import Tensor
from npu.ir.ops import GroupQueryAttentionOp

if TYPE_CHECKING:
    from npu.lowering.context import LoweringContext


def _can_decompose_sdpa(op: GroupQueryAttentionOp) -> bool:
    """Guard: B=1, no KV cache, valid head config."""
    q_shape = op.query.shape
    B = q_shape[0] if len(q_shape) == 3 else 1
    return (B == 1
            and op.past_key is None and op.past_value is None
            and op.num_heads > 0 and op.kv_num_heads > 0
            and op.num_heads % op.kv_num_heads == 0)


def _lower_gqa_sdpa_npu(op: GroupQueryAttentionOp, ctx: LoweringContext):
    """Decompose GQA into per-KV-head-group NPU matmuls + CPU softmax.

    Returns a list of AbstractMatmulTask + AbstractCpuTask wired with
    _ir_inputs/_ir_outputs for the lowering pass.
    """
    from npu.backend.abstract import AbstractMatmulTask, AbstractCpuTask
    from .lower_norms import _make_matmul_tiles

    # --- Extract dimensions ---
    q_shape = op.query.shape
    if len(q_shape) == 3:
        # [B, S, H*D] — squeeze batch
        S = q_shape[1]
        q_hd = q_shape[2]
    else:
        # [S, H*D]
        S = q_shape[0]
        q_hd = q_shape[1]

    k_shape = op.key.shape
    if len(k_shape) == 3:
        S_k = k_shape[1]
    else:
        S_k = k_shape[0]

    num_heads = op.num_heads
    kv_num_heads = op.kv_num_heads
    D = q_hd // num_heads
    rep = num_heads // kv_num_heads
    scale = op.scale

    pfx = op.name

    # --- Handle rotary embeddings if present ---
    has_rotary = all(
        t is not None
        for t in (op.rotary_position_ids, op.rotary_cos_cache, op.rotary_sin_cache)
    )

    tasks = []

    # Current Q and K references (may be replaced by rotary output tensors)
    q_ref = op.query
    k_ref = op.key

    if has_rotary:
        # Prepend CPU rotary embedding tasks for Q and K
        q_rot_out = Tensor(f"{pfx}_q_rot", op.query.shape, "float16")
        k_rot_out = Tensor(f"{pfx}_k_rot", op.key.shape, "float16")

        t_rot_q = AbstractCpuTask(
            op_name=f"{pfx}_rotary_q",
            cpu_op='rotary_embedding',
            op_params={},
            input_shapes=[op.query.shape, op.rotary_position_ids.shape,
                          op.rotary_cos_cache.shape, op.rotary_sin_cache.shape],
            output_shapes=[op.query.shape],
        )
        t_rot_q._ir_inputs = [op.query, op.rotary_position_ids,
                              op.rotary_cos_cache, op.rotary_sin_cache]
        t_rot_q._ir_outputs = [q_rot_out]
        tasks.append(t_rot_q)

        t_rot_k = AbstractCpuTask(
            op_name=f"{pfx}_rotary_k",
            cpu_op='rotary_embedding',
            op_params={},
            input_shapes=[op.key.shape, op.rotary_position_ids.shape,
                          op.rotary_cos_cache.shape, op.rotary_sin_cache.shape],
            output_shapes=[op.key.shape],
        )
        t_rot_k._ir_inputs = [op.key, op.rotary_position_ids,
                              op.rotary_cos_cache, op.rotary_sin_cache]
        t_rot_k._ir_outputs = [k_rot_out]
        tasks.append(t_rot_k)

        q_ref = q_rot_out
        k_ref = k_rot_out

    # --- Per KV head group decomposition ---
    out_g_tensors = []

    for g in range(kv_num_heads):
        g_sfx = f"_g{g}"

        # 1. CPU: Slice+reshape Q_g  [S, H*D] → [S*rep, D]
        q_g = Tensor(f"{pfx}_q{g_sfx}", (S * rep, D), "float16")
        t_slice_q = AbstractCpuTask(
            op_name=f"{pfx}_slice_q{g_sfx}",
            cpu_op='sdpa_slice_q',
            op_params={
                'group': g, 'rep': rep, 'D': D,
                'S': S, 'num_heads': num_heads,
            },
            input_shapes=[q_ref.shape],
            output_shapes=[(S * rep, D)],
        )
        t_slice_q._ir_inputs = [q_ref]
        t_slice_q._ir_outputs = [q_g]
        tasks.append(t_slice_q)

        # 2. CPU: Slice K_g, transpose for weight layout  [S_k, kv_H*D] → [D, S_k]
        #    pack_weights_fp16 expects src in [K_matmul, N_matmul] = [D, S_k]
        k_packed_g = Tensor(f"{pfx}_k_packed{g_sfx}", (D, S_k), "float16")
        t_pack_k = AbstractCpuTask(
            op_name=f"{pfx}_pack_k{g_sfx}",
            cpu_op='sdpa_pack_kv',
            op_params={
                'group': g, 'D': D, 'kv_num_heads': kv_num_heads,
                'is_transpose': True,
                'output_layout': 'weight_pack',
                'K_wp': D, 'N_wp': S_k,
            },
            input_shapes=[k_ref.shape],
            output_shapes=[(D, S_k)],
        )
        t_pack_k._ir_inputs = [k_ref]
        t_pack_k._ir_outputs = [k_packed_g]
        tasks.append(t_pack_k)

        # 3. NPU: Q_g @ K_g^T  → [S*rep, S_k]
        scores_g = Tensor(f"{pfx}_scores{g_sfx}", (S * rep, S_k), "float16")
        tasks.extend(_make_matmul_tiles(
            f"{pfx}_qk{g_sfx}", S * rep, D, S_k,
            [q_g, k_packed_g], [scores_g]))

        # 4. CPU: scale + softmax  [S*rep, S_k] → [S*rep, S_k]
        attn_g = Tensor(f"{pfx}_attn{g_sfx}", (S * rep, S_k), "float16")
        t_softmax = AbstractCpuTask(
            op_name=f"{pfx}_softmax{g_sfx}",
            cpu_op='sdpa_scale_softmax',
            op_params={'scale': scale},
            input_shapes=[(S * rep, S_k)],
            output_shapes=[(S * rep, S_k)],
        )
        t_softmax._ir_inputs = [scores_g]
        t_softmax._ir_outputs = [attn_g]
        tasks.append(t_softmax)

        # 5. CPU: Slice V_g, keep as [S_k, D] for weight pack
        #    pack_weights_fp16 expects src in [K_matmul, N_matmul] = [S_k, D]
        v_packed_g = Tensor(f"{pfx}_v_packed{g_sfx}", (S_k, D), "float16")
        t_pack_v = AbstractCpuTask(
            op_name=f"{pfx}_pack_v{g_sfx}",
            cpu_op='sdpa_pack_kv',
            op_params={
                'group': g, 'D': D, 'kv_num_heads': kv_num_heads,
                'is_transpose': False,
                'output_layout': 'weight_pack',
                'K_wp': S_k, 'N_wp': D,
            },
            input_shapes=[op.value.shape],
            output_shapes=[(S_k, D)],
        )
        t_pack_v._ir_inputs = [op.value]
        t_pack_v._ir_outputs = [v_packed_g]
        tasks.append(t_pack_v)

        # 6. NPU: attn_g @ V_g  → [S*rep, D]
        out_g = Tensor(f"{pfx}_out{g_sfx}", (S * rep, D), "float16")
        tasks.extend(_make_matmul_tiles(
            f"{pfx}_av{g_sfx}", S * rep, S_k, D,
            [attn_g, v_packed_g], [out_g]))

        out_g_tensors.append(out_g)

    # 7. CPU: Concat+reshape all group outputs → [S, H*D]
    out_shape = op.output.shape
    if len(out_shape) == 3:
        # [B, S, H*D] — use the 2D inner shape for the gather, final reshape later
        gather_shape = (out_shape[1], out_shape[2])
    else:
        gather_shape = out_shape

    t_gather = AbstractCpuTask(
        op_name=f"{pfx}_gather_output",
        cpu_op='sdpa_gather_output',
        op_params={
            'kv_num_heads': kv_num_heads, 'rep': rep, 'D': D, 'S': S,
        },
        input_shapes=[(S * rep, D)] * kv_num_heads,
        output_shapes=[gather_shape],
    )
    t_gather._ir_inputs = out_g_tensors
    t_gather._ir_outputs = [op.output]
    tasks.append(t_gather)

    return tasks
