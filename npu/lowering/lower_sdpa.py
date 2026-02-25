# SPDX-License-Identifier: GPL-3.0-or-later
"""Lowering function for SDPA (Scaled Dot-Product Attention) NPU acceleration.

Decomposes GroupQueryAttention into per-KV-head-group NPU matmuls + CPU softmax.
Pattern follows lower_norms.py: creates intermediate Tensor objects and returns
a mixed list of AbstractMatmulTask + AbstractCpuTask, wired with
_ir_inputs/_ir_outputs.

Tasks are emitted in **batched phases** so that all Q@K^T matmuls form one
contiguous NPU submit group (PC-chained) and all attn@V matmuls form another:

  Phase 0 (CPU): rotary embeddings (if present)
  Phase 1 (CPU): all slice_q + pack_k for every KV head group
  Phase 2 (NPU): all Q@K^T matmuls — PC-chained in ONE submit
  Phase 3 (CPU): all scale+softmax + pack_v for every group
  Phase 4 (NPU): all attn@V matmuls — PC-chained in ONE submit
  Phase 5 (CPU): gather_output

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

    Tasks are ordered in batched phases so that all Q@K^T matmuls are
    contiguous (enabling PC-chaining into one NPU submit) and all attn@V
    matmuls are contiguous (another single NPU submit).  This gives 2 NPU
    submissions instead of 2*kv_num_heads.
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

    # Collect tasks in separate phase lists, then concatenate at the end
    phase0_rotary = []      # CPU: rotary embeddings
    phase1_prep_qk = []     # CPU: slice_q + pack_k for all groups
    phase2_qk_matmuls = []  # NPU: all Q@K^T matmuls (PC-chained)
    phase3_softmax_pv = []  # CPU: softmax + pack_v for all groups
    phase4_av_matmuls = []  # NPU: all attn@V matmuls (PC-chained)
    phase5_gather = []      # CPU: gather_output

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
        phase0_rotary.append(t_rot_q)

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
        phase0_rotary.append(t_rot_k)

        q_ref = q_rot_out
        k_ref = k_rot_out

    # --- Per KV head group: create all intermediates and tasks by phase ---
    scores_g_list = []  # scores tensors for phase 3 softmax inputs
    attn_g_list = []    # attn tensors for phase 4 matmul inputs
    v_packed_g_list = []  # packed V tensors for phase 4 matmul inputs
    out_g_tensors = []  # output tensors for final gather

    for g in range(kv_num_heads):
        g_sfx = f"_g{g}"

        # Phase 1: CPU slice_q + pack_k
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
        phase1_prep_qk.append(t_slice_q)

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
        phase1_prep_qk.append(t_pack_k)

        # Phase 2: NPU Q_g @ K_g^T → [S*rep, S_k]
        scores_g = Tensor(f"{pfx}_scores{g_sfx}", (S * rep, S_k), "float16")
        phase2_qk_matmuls.extend(_make_matmul_tiles(
            f"{pfx}_qk{g_sfx}", S * rep, D, S_k,
            [q_g, k_packed_g], [scores_g]))
        scores_g_list.append(scores_g)

        # Phase 3: CPU scale+softmax + pack_v (created after loop below)
        attn_g = Tensor(f"{pfx}_attn{g_sfx}", (S * rep, S_k), "float16")
        attn_g_list.append(attn_g)

        v_packed_g = Tensor(f"{pfx}_v_packed{g_sfx}", (S_k, D), "float16")
        v_packed_g_list.append(v_packed_g)

        # Phase 4: NPU attn_g @ V_g → [S*rep, D]
        out_g = Tensor(f"{pfx}_out{g_sfx}", (S * rep, D), "float16")
        phase4_av_matmuls.extend(_make_matmul_tiles(
            f"{pfx}_av{g_sfx}", S * rep, S_k, D,
            [attn_g, v_packed_g], [out_g]))
        out_g_tensors.append(out_g)

    # Phase 3: CPU softmax + pack_v tasks (must come after phase 2 NPU matmuls)
    for g in range(kv_num_heads):
        g_sfx = f"_g{g}"

        t_softmax = AbstractCpuTask(
            op_name=f"{pfx}_softmax{g_sfx}",
            cpu_op='sdpa_scale_softmax',
            op_params={'scale': scale},
            input_shapes=[(S * rep, S_k)],
            output_shapes=[(S * rep, S_k)],
        )
        t_softmax._ir_inputs = [scores_g_list[g]]
        t_softmax._ir_outputs = [attn_g_list[g]]
        phase3_softmax_pv.append(t_softmax)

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
        t_pack_v._ir_outputs = [v_packed_g_list[g]]
        phase3_softmax_pv.append(t_pack_v)

    # Phase 5: CPU gather_output
    out_shape = op.output.shape
    if len(out_shape) == 3:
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
    phase5_gather.append(t_gather)

    # Concatenate phases: CPU → NPU → CPU → NPU → CPU
    tasks = (phase0_rotary
             + phase1_prep_qk
             + phase2_qk_matmuls
             + phase3_softmax_pv
             + phase4_av_matmuls
             + phase5_gather)

    return tasks
