# SPDX-License-Identifier: GPL-3.0-or-later
"""Lowering function for SDPA (Scaled Dot-Product Attention) NPU acceleration.

Decomposes GroupQueryAttention into per-KV-head-group NPU matmuls + NPU exp()
LUT + NPU reciprocal LUT + EW MUL for full on-NPU softmax normalization.

Tasks are emitted in phases:

  Phase 0 (CPU): rotary embeddings (if present)
  Phase 1 (CPU): all slice_q + pack_k + pack_v for every KV head group
  Phase 2a (NPU): LUT upload + per-group Q@K^T matmul
  Phase 2b (CPU): per-group max-subtract for numerical stability
  Phase 2c (NPU): per-group exp() LUT → attn@V matmul → row_sum matmul
  Phase 2d (NPU): reciprocal LUT upload + per-group reciprocal(row_sums)
                   + per-group EW MUL (unnorm_out * inv_sums → out)
  Phase 3 (CPU): gather_output only

Math (per KV head group g, rep = num_heads / kv_num_heads):
  Q_g = Q[:, g*rep*D : (g+1)*rep*D]  reshaped to [S*rep, D]
  K_g = K[:, g*D : (g+1)*D]          transposed to [D, S_k] (weight-packed)
  V_g = V[:, g*D : (g+1)*D]          shape [S_k, D] (weight-packed)

  scores       = Q_g @ K_g^T              NPU matmul [S*rep, S_k]
  scores_shift = scores - max(scores)      CPU (numerical stability)
  exp_scores   = exp(scores_shift)         NPU DPU LUT
  unnorm_out   = exp_scores @ V_g          NPU matmul [S*rep, D]
  row_sums     = exp_scores @ ones_DxD     NPU matmul [S*rep, D]
  inv_sums     = reciprocal(row_sums)      NPU DPU LUT
  out_g        = unnorm_out * inv_sums     NPU EW MUL [S*rep, D]

  Reshape [S*rep, D] → [S, rep*D], concat across groups → [S, H*D]
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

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
    """Decompose GQA into NPU path: matmul + exp() LUT + matmul.

    Returns a list of AbstractMatmulTask + LUT upload/execute + AbstractCpuTask
    wired with _ir_inputs/_ir_outputs for the lowering pass.

    Tasks are ordered in 3 phases:
      Phase 1 (CPU): all data preparation (slice_q, pack_k, pack_v)
      Phase 2 (NPU): LUT upload + per-group QK matmul, exp LUT exec, AV matmul, row_sum matmul
      Phase 3 (CPU): post-processing (normalize, gather_output)
    """
    from npu.backend.abstract import (AbstractMatmulTask, AbstractCpuTask,
                                      AbstractLutUploadTask,
                                      AbstractLutExecuteTask,
                                      AbstractElementwiseTask)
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
    phase1_prep = []        # CPU: slice_q + pack_k + pack_v for all groups
    phase2a_npu = []        # NPU: LUT upload + all QK matmuls
    phase2b_cpu = []        # CPU: max-subtract scores for numerical stability
    phase2c_npu = []        # NPU: exp LUT + AV matmul + row_sum for all groups
    phase2d_npu = []        # NPU: reciprocal LUT + EW MUL for normalize
    phase3_post = []        # CPU: gather_output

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

    # --- Shared ones weight for row-sum matmul (exp_scores @ ones → row_sums) ---
    # Shape [S_k, D]: row_sums get D channels so reciprocal LUT + EW MUL
    # can normalize on NPU without needing broadcast (which doesn't work).
    ones_t = Tensor(f"{pfx}_ones", (S_k, D), "float16")
    ctx.npu_graph.derived_weights[ones_t.name] = np.ones((S_k, D), dtype=np.float16)


    # --- Exp LUT upload (once, at start of Phase 2a) ---
    t_lut_upload = AbstractLutUploadTask(
        op_name=f"{pfx}_exp_lut_upload", activation='exp_neg')
    phase2a_npu.append(t_lut_upload)

    # --- Per KV head group: create all intermediates and tasks by phase ---
    row_sums_g_list = []     # row_sums for Phase 3 normalize
    unnorm_out_g_list = []   # unnormalized attn@V for Phase 3 normalize
    out_g_tensors = []       # normalized outputs for final gather

    for g in range(kv_num_heads):
        g_sfx = f"_g{g}"

        # === Phase 1: CPU slice_q + pack_k + pack_v ===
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
        phase1_prep.append(t_slice_q)

        k_packed_g = Tensor(f"{pfx}_k_packed{g_sfx}", (D, S_k), "float16")
        t_pack_k = AbstractCpuTask(
            op_name=f"{pfx}_pack_k{g_sfx}",
            cpu_op='sdpa_pack_kv',
            op_params={
                'group': g, 'D': D, 'kv_num_heads': kv_num_heads,
                'is_transpose': True,
                'output_layout': 'weight_pack',
                'K_wp': D, 'N_wp': S_k,
                'scale': scale,  # bake attention scale into K weights
            },
            input_shapes=[k_ref.shape],
            output_shapes=[(D, S_k)],
        )
        t_pack_k._ir_inputs = [k_ref]
        t_pack_k._ir_outputs = [k_packed_g]
        phase1_prep.append(t_pack_k)

        # V packing moved UP from old Phase 3 — all CPU prep before NPU submit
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
        phase1_prep.append(t_pack_v)

        # === Phase 2a: NPU Q@K^T → scores ===

        # Q_g @ K_g^T → scores [S*rep, S_k]  (scale baked into K weights)
        scores_g = Tensor(f"{pfx}_scores{g_sfx}", (S * rep, S_k), "float16")
        phase2a_npu.extend(_make_matmul_tiles(
            f"{pfx}_qk{g_sfx}", S * rep, D, S_k,
            [q_g, k_packed_g], [scores_g]))

        # === Phase 2b: CPU max-subtract for numerical stability ===
        # scores_shifted = scores - max(scores)  → all values <= 0
        scores_shifted_g = Tensor(f"{pfx}_scores_shifted{g_sfx}",
                                  (S * rep, S_k), "float16")
        t_maxsub = AbstractCpuTask(
            op_name=f"{pfx}_max_subtract{g_sfx}",
            cpu_op='sdpa_max_subtract',
            op_params={},
            input_shapes=[(S * rep, S_k)],
            output_shapes=[(S * rep, S_k)],
        )
        t_maxsub._ir_inputs = [scores_g]
        t_maxsub._ir_outputs = [scores_shifted_g]
        phase2b_cpu.append(t_maxsub)

        # === Phase 2c: NPU exp() → attn@V + row_sum ===

        # exp(scores_shifted) via LUT execute
        exp_scores_g = Tensor(f"{pfx}_exp{g_sfx}", (S * rep, S_k), "float16")
        t_exp = AbstractLutExecuteTask(
            op_name=f"{pfx}_exp_lut_exec{g_sfx}",
            C=S_k, H=S * rep, W=1, activation='exp_neg',   # inputs are max-subtracted
        )
        t_exp._ir_inputs = [scores_shifted_g]
        t_exp._ir_outputs = [exp_scores_g]
        phase2c_npu.append(t_exp)

        # exp_scores @ V_g → unnorm_out [S*rep, D]
        unnorm_out_g = Tensor(f"{pfx}_unnorm{g_sfx}", (S * rep, D), "float16")
        phase2c_npu.extend(_make_matmul_tiles(
            f"{pfx}_av{g_sfx}", S * rep, S_k, D,
            [exp_scores_g, v_packed_g], [unnorm_out_g]))
        unnorm_out_g_list.append(unnorm_out_g)

        # exp_scores @ ones → row_sums [S*rep, D] (D channels for NPU normalize)
        row_sums_g = Tensor(f"{pfx}_rowsum{g_sfx}", (S * rep, D), "float16")
        phase2c_npu.extend(_make_matmul_tiles(
            f"{pfx}_rowsum{g_sfx}", S * rep, S_k, D,
            [exp_scores_g, ones_t], [row_sums_g]))
        row_sums_g_list.append(row_sums_g)

    # === Phase 2d: NPU normalize via reciprocal LUT ===
    # Row sums after exp + max-subtract are in [1, S_k].  Domain covers
    # all practical row sums.  The LE table provides fine resolution for
    # small row sums [0, domain/4] (step=domain/(4*512)), while LO covers
    # the rest [domain/4, domain].  BN ALU offset shifts the LUT input
    # so both tables are utilized (without offset, LE is wasted since
    # reciprocal inputs are always positive).
    recip_domain = min(float(S_k), 512.0)
    t_recip_upload = AbstractLutUploadTask(
        op_name=f"{pfx}_recip_lut_upload", activation='reciprocal')
    t_recip_upload.max_domain = recip_domain
    phase2d_npu.append(t_recip_upload)

    # First: all reciprocal LUT executes (batched for fewer submit groups)
    inv_sums_g_list = []
    for g in range(kv_num_heads):
        g_sfx = f"_g{g}"
        inv_sums_g = Tensor(f"{pfx}_inv_sums{g_sfx}", (S * rep, D), "float16")
        t_recip = AbstractLutExecuteTask(
            op_name=f"{pfx}_recip_lut_exec{g_sfx}",
            C=D, H=S * rep, W=1, activation='reciprocal',
        )
        t_recip.max_domain = recip_domain
        t_recip._ir_inputs = [row_sums_g_list[g]]
        t_recip._ir_outputs = [inv_sums_g]
        phase2d_npu.append(t_recip)
        inv_sums_g_list.append(inv_sums_g)

    # One Newton step on the LUT reciprocal: r <- r * (2 - s * r).  The
    # reciprocal LUT alone is off by up to ~13% for row sums near 1 (its
    # entries are spread over the whole domain), and that error scales the
    # attention output directly; one step squares the relative error.
    two_t = Tensor(f"{pfx}_two", (S * rep, D), "float16")
    ctx.npu_graph.derived_weights[two_t.name] = {
        'data': np.full((S * rep, D), 2.0, dtype=np.float16),
        'feature_layout': True,
    }
    for g in range(kv_num_heads):
        g_sfx = f"_g{g}"
        sr = Tensor(f"{pfx}_nr_sr{g_sfx}", (S * rep, D), "float16")
        corr = Tensor(f"{pfx}_nr_corr{g_sfx}", (S * rep, D), "float16")
        refined = Tensor(f"{pfx}_inv_refined{g_sfx}", (S * rep, D), "float16")
        for name, op_type, ins, out in (
                ('nr_mul1', 'mul', [row_sums_g_list[g], inv_sums_g_list[g]], sr),
                ('nr_sub', 'sub', [two_t, sr], corr),
                ('nr_mul2', 'mul', [inv_sums_g_list[g], corr], refined)):
            t = AbstractElementwiseTask(op_name=f"{pfx}_{name}{g_sfx}",
                                        op_type=op_type, n_inputs=2,
                                        shape=(S * rep, D))
            t._ir_inputs = ins
            t._ir_outputs = [out]
            phase2d_npu.append(t)
        inv_sums_g_list[g] = refined

    # Then: all EW MULs to normalize (can be PC-chained in one submit group)
    for g in range(kv_num_heads):
        g_sfx = f"_g{g}"
        out_g = Tensor(f"{pfx}_out{g_sfx}", (S * rep, D), "float16")
        t_mul = AbstractElementwiseTask(
            op_name=f"{pfx}_ew_mul{g_sfx}",
            op_type='mul',
            n_inputs=2,
            shape=(S * rep, D),
        )
        t_mul._ir_inputs = [unnorm_out_g_list[g], inv_sums_g_list[g]]
        t_mul._ir_outputs = [out_g]
        phase2d_npu.append(t_mul)
        out_g_tensors.append(out_g)

    # Gather all group outputs → [S, H*D]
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
    phase3_post.append(t_gather)

    # Concatenate phases: CPU → NPU → CPU → NPU → NPU → CPU
    # Phase 2a (NPU): LUT upload + QK matmuls
    # Phase 2b (CPU): max-subtract for numerical stability
    # Phase 2c (NPU): exp LUT + AV matmul + row_sum
    # Phase 2d (NPU): reciprocal LUT + EW MUL normalize
    tasks = (phase0_rotary
             + phase1_prep
             + phase2a_npu
             + phase2b_cpu
             + phase2c_npu
             + phase2d_npu
             + phase3_post)

    return tasks
