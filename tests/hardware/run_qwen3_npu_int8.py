#!/usr/bin/env python3
"""Qwen3-4B-Instruct-2507 INT8 end-to-end text generation on RK3588 NPU.

144 persistent CompiledModels (4 per layer x 36 layers) with INT8 weights
that fit entirely in the 4.29GB NPU IOMMU.  Zero weight swapping per token.

INT8 matmul: W8A8 with per-channel weight scales + per-tensor activation scales.
Dequantization done on CPU after each NPU matmul.

NPU handles: all 7 matmul projections (INT8xINT8->INT32).
CPU handles: RMSNorm, QK head norms, GQA attention, RoPE, embedding, lm_head,
             SiLU*up, residual adds, quantize/dequantize.

Usage:
    python3 tests/hardware/run_qwen3_npu_int8.py
    python3 tests/hardware/run_qwen3_npu_int8.py --prompt "What is 2+2?"
    python3 tests/hardware/run_qwen3_npu_int8.py --max-tokens 100
"""
import argparse
import json
import os
import struct
import sys
import time

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

# ── Model path ────────────────────────────────────────────────────────────────
MODEL_DIR = os.path.expanduser("~/code/Qwen3-4B-Instruct-2507")


# ══════════════════════════════════════════════════════════════════════════════
# Safetensors loading (no torch dependency)
# ══════════════════════════════════════════════════════════════════════════════

def _load_safetensors_tensor(path, name):
    """Load a single tensor from a safetensors file."""
    with open(path, 'rb') as f:
        header_size = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(header_size))
        data_offset = 8 + header_size
        info = header[name]
        dtype_str, shape = info['dtype'], info['shape']
        start, end = info['data_offsets']
        dtype_map = {'F16': np.float16, 'F32': np.float32, 'BF16': None}
        f.seek(data_offset + start)
        raw = f.read(end - start)
        if dtype_str == 'BF16':
            bf16 = np.frombuffer(raw, dtype=np.uint16)
            return (bf16.astype(np.uint32) << 16).view(np.float32).reshape(shape)
        return np.frombuffer(raw, dtype=dtype_map[dtype_str]).reshape(shape)


def _build_weight_index(model_dir):
    """Map tensor names -> safetensors file paths."""
    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    with open(index_path) as f:
        index = json.load(f)
    return {name: os.path.join(model_dir, fname)
            for name, fname in index['weight_map'].items()}


# ══════════════════════════════════════════════════════════════════════════════
# RoPE (Rotary Position Embeddings)
# ══════════════════════════════════════════════════════════════════════════════

def _build_rope_cache(max_seq_len, head_dim, rope_theta=5000000.0):
    """Pre-compute cos/sin tables for RoPE."""
    dim = head_dim
    freqs = 1.0 / (rope_theta ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
    t = np.arange(max_seq_len, dtype=np.float32)
    angles = np.outer(t, freqs)  # [max_seq, dim//2]
    cos = np.cos(angles).astype(np.float32)  # [max_seq, dim//2]
    sin = np.sin(angles).astype(np.float32)
    return cos, sin


def _apply_rope(x, cos, sin, position):
    """Apply rotary embeddings to x at given position.

    x: [n_heads, 1, head_dim] or [n_heads, seq_len, head_dim]
    Returns same shape.
    """
    d2 = x.shape[-1] // 2
    x1 = x[..., :d2]
    x2 = x[..., d2:]
    if np.isscalar(position):
        c = cos[position]  # [dim//2]
        s = sin[position]
    else:
        c = cos[position]  # [seq_len, dim//2]
        s = sin[position]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)


# ══════════════════════════════════════════════════════════════════════════════
# CPU helpers
# ══════════════════════════════════════════════════════════════════════════════

def _cpu_rmsnorm(x_fp16, w_fp16, eps=1e-6):
    """RMSNorm on CPU in FP32. Returns FP16."""
    x = x_fp16.astype(np.float32)
    w = w_fp16.astype(np.float32)
    var = np.mean(x ** 2, axis=-1, keepdims=True)
    return ((x / np.sqrt(var + eps)) * w).astype(np.float16)


def _cpu_head_rmsnorm(x, weight, eps=1e-6):
    """Per-head RMSNorm for Qwen3 Q/K norms.

    x: [n_heads, 1, head_dim] (FP32)
    weight: [head_dim] (FP16 -> promoted to FP32)
    Returns: [n_heads, 1, head_dim] FP32
    """
    w = weight.astype(np.float32)
    var = np.mean(x ** 2, axis=-1, keepdims=True)  # [n_heads, 1, 1]
    return (x / np.sqrt(var + eps)) * w


def _cpu_silu_mul(gate_fp16, up_fp16):
    """SiLU(gate) * up on CPU. Returns FP16."""
    gate = gate_fp16.astype(np.float32)
    up = up_fp16.astype(np.float32)
    return (gate * (1.0 / (1.0 + np.exp(-gate))) * up).astype(np.float16)


def _cpu_gqa_attention(q, k_cache, v_cache, n_kv_heads):
    """GQA attention on CPU.

    q: [n_q_heads, 1, head_dim] (FP32)
    k_cache: [n_kv_heads, seq_len, head_dim] (FP32)
    v_cache: [n_kv_heads, seq_len, head_dim] (FP32)
    Returns: [1, n_q_heads * head_dim] (FP32)
    """
    n_q_heads = q.shape[0]
    head_dim = q.shape[-1]
    groups = n_q_heads // n_kv_heads  # 4 for Qwen3-4B

    # Expand KV heads to match Q heads
    k_exp = np.repeat(k_cache, groups, axis=0)  # [n_q_heads, seq_len, head_dim]
    v_exp = np.repeat(v_cache, groups, axis=0)  # [n_q_heads, seq_len, head_dim]

    scale = 1.0 / np.sqrt(np.float32(head_dim))

    # Q x K^T: [n_q_heads, 1, head_dim] x [n_q_heads, head_dim, seq_len]
    scores = np.matmul(q, k_exp.transpose(0, 2, 1)) * scale  # [n_q_heads, 1, seq_len]

    # Softmax
    scores_max = scores.max(axis=-1, keepdims=True)
    exp_scores = np.exp(scores - scores_max)
    attn_weights = exp_scores / exp_scores.sum(axis=-1, keepdims=True)

    # Weighted sum: [n_q_heads, 1, seq_len] x [n_q_heads, seq_len, head_dim]
    context = np.matmul(attn_weights, v_exp)  # [n_q_heads, 1, head_dim]

    # Concatenate heads: [1, n_q_heads * head_dim]
    return context.transpose(1, 0, 2).reshape(1, n_q_heads * head_dim)


# ══════════════════════════════════════════════════════════════════════════════
# INT8 quantization helpers
# ══════════════════════════════════════════════════════════════════════════════

def quantize_weights_per_channel(w_fp16):
    """Quantize weight matrix to INT8 with per-output-channel scales.

    w_fp16: [K, N] float16 -> (w_int8 [K, N] int8, scale_w [N] float32)
    """
    w = w_fp16.astype(np.float32)
    scale = np.max(np.abs(w), axis=0) / 127.0  # per output channel
    scale = np.maximum(scale, 1e-10)
    w_int8 = np.clip(np.round(w / scale), -128, 127).astype(np.int8)
    return w_int8, scale.astype(np.float32)


def quantize_activation(x_fp16):
    """Quantize activation to INT8 with per-tensor scale.

    x_fp16: [1, K] float16 -> (x_int8 [1, K] int8, scale_a float32 scalar)
    """
    amax = np.max(np.abs(x_fp16.astype(np.float32)))
    scale = max(float(amax) / 127.0, 1e-10)
    x_int8 = np.clip(np.round(x_fp16.astype(np.float32) / scale),
                      -128, 127).astype(np.int8)
    return x_int8, np.float32(scale)


def dequantize_output(out_fp32, scale_a, scale_w):
    """Dequantize INT32 matmul output (gathered as FP32) back to FP16.

    out_fp32: [1, N] float32 (INT32 values cast to float32 by gather)
    scale_a: float32 scalar (activation scale)
    scale_w: [N] float32 (per-channel weight scales)
    Returns: [1, N] float16
    """
    return (out_fp32 * (scale_a * scale_w)).astype(np.float16)


# ══════════════════════════════════════════════════════════════════════════════
# NPU Graph builders (INT8)
# ══════════════════════════════════════════════════════════════════════════════

NPU_MAX_N = 8192  # Max output channels per NPU matmul submit


def build_qkv_graph_int8(hidden, q_dim, kv_dim):
    """QKV matmuls with INT8 precision.

    Inputs:  h [1, hidden] (int8)
    Weights: W_q [hidden, q_dim], W_k [hidden, kv_dim], W_v [hidden, kv_dim] (int8)
    Outputs: q [1, q_dim], k [1, kv_dim], v [1, kv_dim] (int32 -> gathered as fp32)
    """
    from npu.ir.tensors import Tensor
    from npu.ir.graph import OpGraph
    from npu.ir import MatmulOp

    t_h  = Tensor("h",   (1, hidden), "int8")
    t_Wq = Tensor("W_q", (hidden, q_dim), "int8")
    t_Wk = Tensor("W_k", (hidden, kv_dim), "int8")
    t_Wv = Tensor("W_v", (hidden, kv_dim), "int8")
    t_q  = Tensor("q",   (1, q_dim), "float16")
    t_k  = Tensor("k",   (1, kv_dim), "float16")
    t_v  = Tensor("v",   (1, kv_dim), "float16")

    g = OpGraph()
    for tensor in [t_h, t_Wq, t_Wk, t_Wv]:
        g.add_tensor(tensor)

    g.add_op(MatmulOp(name="q_proj", A=t_h, B=t_Wq, C=t_q, precision="int8"))
    g.add_op(MatmulOp(name="k_proj", A=t_h, B=t_Wk, C=t_k, precision="int8"))
    g.add_op(MatmulOp(name="v_proj", A=t_h, B=t_Wv, C=t_v, precision="int8"))

    g.set_inputs(["h", "W_q", "W_k", "W_v"])
    g.set_outputs(["q", "k", "v"])
    return g


def build_o_proj_graph_int8(q_dim, hidden):
    """O projection matmul with INT8 precision.

    Inputs:  attn_out [1, q_dim] (int8)
    Weights: W_o [q_dim, hidden] (int8)
    Outputs: o [1, hidden] (int32 -> gathered as fp32)
    """
    from npu.ir.tensors import Tensor
    from npu.ir.graph import OpGraph
    from npu.ir import MatmulOp

    t_attn_out = Tensor("attn_out", (1, q_dim), "int8")
    t_Wo       = Tensor("W_o",      (q_dim, hidden), "int8")
    t_o        = Tensor("o",         (1, hidden), "float16")

    g = OpGraph()
    for tensor in [t_attn_out, t_Wo]:
        g.add_tensor(tensor)

    g.add_op(MatmulOp(name="o_proj", A=t_attn_out, B=t_Wo, C=t_o,
                       precision="int8"))

    g.set_inputs(["attn_out", "W_o"])
    g.set_outputs(["o"])
    return g


def build_mlp_gateup_graph_int8(hidden, mlp_dim):
    """Gate + Up matmuls with INT8 precision, N-tiled.

    mlp_dim=9728 > NPU_MAX_N=8192, so split along N.

    Inputs:  h2 [1, hidden] (int8)
    Outputs: gate_lo, gate_hi, up_lo, up_hi (int32 -> gathered as fp32)
    """
    from npu.ir.tensors import Tensor
    from npu.ir.graph import OpGraph
    from npu.ir import MatmulOp

    N_lo = min(mlp_dim, NPU_MAX_N)  # 8192
    N_hi = mlp_dim - N_lo            # 1536

    t_h2 = Tensor("h2", (1, hidden), "int8")

    t_Wg_lo = Tensor("W_gate_lo", (hidden, N_lo), "int8")
    t_Wg_hi = Tensor("W_gate_hi", (hidden, N_hi), "int8")
    t_Wu_lo = Tensor("W_up_lo",   (hidden, N_lo), "int8")
    t_Wu_hi = Tensor("W_up_hi",   (hidden, N_hi), "int8")

    t_g_lo = Tensor("gate_lo", (1, N_lo), "float16")
    t_g_hi = Tensor("gate_hi", (1, N_hi), "float16")
    t_u_lo = Tensor("up_lo",   (1, N_lo), "float16")
    t_u_hi = Tensor("up_hi",   (1, N_hi), "float16")

    g = OpGraph()
    for tensor in [t_h2, t_Wg_lo, t_Wg_hi, t_Wu_lo, t_Wu_hi]:
        g.add_tensor(tensor)

    g.add_op(MatmulOp(name="gate_lo", A=t_h2, B=t_Wg_lo, C=t_g_lo, precision="int8"))
    g.add_op(MatmulOp(name="gate_hi", A=t_h2, B=t_Wg_hi, C=t_g_hi, precision="int8"))
    g.add_op(MatmulOp(name="up_lo",   A=t_h2, B=t_Wu_lo, C=t_u_lo, precision="int8"))
    g.add_op(MatmulOp(name="up_hi",   A=t_h2, B=t_Wu_hi, C=t_u_hi, precision="int8"))

    g.set_inputs(["h2", "W_gate_lo", "W_gate_hi", "W_up_lo", "W_up_hi"])
    g.set_outputs(["gate_lo", "gate_hi", "up_lo", "up_hi"])
    return g


def build_mlp_down_graph_int8(mlp_dim, hidden):
    """Down projection matmul with INT8 precision.

    NO residual_add — INT8 matmul outputs INT32, can't add FP16 on NPU.
    Residual add done on CPU.

    Inputs:  h_mlp [1, mlp_dim] (int8)
    Weights: W_down [mlp_dim, hidden] (int8)
    Outputs: down [1, hidden] (int32 -> gathered as fp32)
    """
    from npu.ir.tensors import Tensor
    from npu.ir.graph import OpGraph
    from npu.ir import MatmulOp

    t_h_mlp = Tensor("h_mlp", (1, mlp_dim), "int8")
    t_Wdown = Tensor("W_down", (mlp_dim, hidden), "int8")
    t_down  = Tensor("down",   (1, hidden), "float16")

    g = OpGraph()
    for tensor in [t_h_mlp, t_Wdown]:
        g.add_tensor(tensor)

    g.add_op(MatmulOp(name="down_proj", A=t_h_mlp, B=t_Wdown, C=t_down,
                       precision="int8"))

    g.set_inputs(["h_mlp", "W_down"])
    g.set_outputs(["down"])
    return g


def build_lm_head_graph_int8(hidden, vocab_size):
    """LM head matmul with INT8 precision, N-tiled.

    vocab_size=151936 >> NPU_MAX_N=8192, so split into 19 tiles
    (18 x 8192 + 1 x 4480).

    Inputs:  h [1, hidden] (int8)
    Outputs: tile_0..tile_18 (int32 -> gathered as fp32)
    """
    from npu.ir.tensors import Tensor
    from npu.ir.graph import OpGraph
    from npu.ir import MatmulOp

    t_h = Tensor("h", (1, hidden), "int8")

    n_full = vocab_size // NPU_MAX_N
    remainder = vocab_size % NPU_MAX_N
    n_tiles = n_full + (1 if remainder else 0)

    weight_tensors = []
    output_tensors = []
    for i in range(n_tiles):
        N_tile = NPU_MAX_N if i < n_full else remainder
        t_w = Tensor(f"W_{i}", (hidden, N_tile), "int8")
        t_o = Tensor(f"out_{i}", (1, N_tile), "float16")
        weight_tensors.append(t_w)
        output_tensors.append(t_o)

    g = OpGraph()
    g.add_tensor(t_h)
    for t_w in weight_tensors:
        g.add_tensor(t_w)

    for i in range(n_tiles):
        g.add_op(MatmulOp(name=f"lm_tile_{i}", A=t_h,
                           B=weight_tensors[i], C=output_tensors[i],
                           precision="int8"))

    g.set_inputs(["h"] + [f"W_{i}" for i in range(n_tiles)])
    g.set_outputs([f"out_{i}" for i in range(n_tiles)])
    return g, n_tiles


# ══════════════════════════════════════════════════════════════════════════════
# Model class
# ══════════════════════════════════════════════════════════════════════════════

class Qwen3NPU_INT8:
    """Qwen3-4B-Instruct decoder running on RK3588 NPU with INT8 weights.

    145 persistent CompiledModels (4 per layer x 36 layers + 1 lm_head).
    Zero weight swapping per token.

    NPU handles: all 7 matmul projections + lm_head (INT8xINT8->INT32).
    CPU handles: RMSNorm, QK head norms, GQA attention, RoPE, embedding,
                 lm_head, SiLU*up, residual adds, quantize/dequantize.
    """

    def __init__(self, model_dir=MODEL_DIR, max_seq_len=512):
        from npu.runtime.compiled import CompiledModel
        from npu.runtime.device import Device, MEM_DEFAULT, MEM_CACHEABLE
        from pathlib import Path
        from npu.runtime.qwen3_cli import (
            load_qwen_tokenizer, load_qwen_eos_ids,
        )

        # Single shared NPU device fd for all 144 CompiledModels
        self._device = Device()
        UNCACHEABLE = MEM_DEFAULT & ~MEM_CACHEABLE

        # Config
        with open(os.path.join(model_dir, "config.json")) as f:
            config = json.load(f)
        self.hidden = config['hidden_size']             # 2560
        self.mlp_dim = config['intermediate_size']      # 9728
        self.n_layers = config['num_hidden_layers']     # 36
        self.head_dim = config['head_dim']              # 128
        self.n_q_heads = config['num_attention_heads']  # 32
        self.n_kv_heads = config['num_key_value_heads'] # 8
        self.q_dim = self.n_q_heads * self.head_dim     # 4096
        self.kv_dim = self.n_kv_heads * self.head_dim   # 1024
        self.vocab_size = config['vocab_size']          # 151936
        self.rope_theta = config.get('rope_theta', 5000000.0)
        self.rms_norm_eps = config.get('rms_norm_eps', 1e-6)

        print(f"  Architecture: hidden={self.hidden}, MLP={self.mlp_dim}, "
              f"layers={self.n_layers}, Q_heads={self.n_q_heads}, "
              f"KV_heads={self.n_kv_heads}, head_dim={self.head_dim}")
        print(f"  GQA: q_dim={self.q_dim}, kv_dim={self.kv_dim}, "
              f"groups={self.n_q_heads // self.n_kv_heads}")
        print(f"  Mode: INT8 (W8A8) — 145 persistent CompiledModels")

        # Tokenizer
        self.tokenizer = load_qwen_tokenizer(Path(model_dir))
        self.eos_ids = set(load_qwen_eos_ids(Path(model_dir)))

        # RoPE cache
        self.rope_cos, self.rope_sin = _build_rope_cache(
            max_seq_len, self.head_dim, self.rope_theta)

        # Build weight index
        weight_index = _build_weight_index(model_dir)

        def load(name):
            path = weight_index[name]
            w = _load_safetensors_tensor(path, name)
            return w.astype(np.float16) if w.dtype != np.float16 else w

        # Embedding table [vocab_size, hidden] — keep in CPU memory for lookup
        print(f"  Loading embeddings...")
        self.embed_weight = load("model.embed_tokens.weight")
        self.final_norm_weight = load("model.norm.weight")

        # ── Load CPU weights (norms) ──
        self.norm1_weights = []
        self.norm2_weights = []
        self.q_norm_weights = []
        self.k_norm_weights = []
        for i in range(self.n_layers):
            prefix = f"model.layers.{i}"
            self.norm1_weights.append(load(f"{prefix}.input_layernorm.weight"))
            self.norm2_weights.append(load(f"{prefix}.post_attention_layernorm.weight"))
            self.q_norm_weights.append(load(f"{prefix}.self_attn.q_norm.weight"))
            self.k_norm_weights.append(load(f"{prefix}.self_attn.k_norm.weight"))

        # ── Compile 144 persistent NPU models (4 per layer) ──
        N_lo = min(self.mlp_dim, NPU_MAX_N)

        # Build the 4 graph types once (shape is the same for all layers)
        qkv_graph = build_qkv_graph_int8(self.hidden, self.q_dim, self.kv_dim)
        o_graph = build_o_proj_graph_int8(self.q_dim, self.hidden)
        gateup_graph = build_mlp_gateup_graph_int8(self.hidden, self.mlp_dim)
        down_graph = build_mlp_down_graph_int8(self.mlp_dim, self.hidden)

        self.qkv_models = []    # 36 CompiledModels
        self.o_models = []      # 36
        self.gateup_models = [] # 36
        self.down_models = []   # 36
        self.layer_scales = []  # 36 dicts of per-channel scales

        print(f"  Compiling 144 persistent INT8 NPU models...")
        t0 = time.perf_counter()

        for i in range(self.n_layers):
            prefix = f"model.layers.{i}"
            t_layer = time.perf_counter()

            # Load FP16 weights and quantize to INT8
            w_q_fp16 = load(f"{prefix}.self_attn.q_proj.weight").T.copy()
            w_k_fp16 = load(f"{prefix}.self_attn.k_proj.weight").T.copy()
            w_v_fp16 = load(f"{prefix}.self_attn.v_proj.weight").T.copy()
            w_o_fp16 = load(f"{prefix}.self_attn.o_proj.weight").T.copy()
            w_gate_fp16 = load(f"{prefix}.mlp.gate_proj.weight").T.copy()
            w_up_fp16 = load(f"{prefix}.mlp.up_proj.weight").T.copy()
            w_down_fp16 = load(f"{prefix}.mlp.down_proj.weight").T.copy()

            # Quantize all weights per-channel
            w_q_i8, s_q = quantize_weights_per_channel(w_q_fp16)
            w_k_i8, s_k = quantize_weights_per_channel(w_k_fp16)
            w_v_i8, s_v = quantize_weights_per_channel(w_v_fp16)
            w_o_i8, s_o = quantize_weights_per_channel(w_o_fp16)
            w_gate_i8, s_gate = quantize_weights_per_channel(w_gate_fp16)
            w_up_i8, s_up = quantize_weights_per_channel(w_up_fp16)
            w_down_i8, s_down = quantize_weights_per_channel(w_down_fp16)

            # Store per-channel scales for dequantization
            self.layer_scales.append({
                'q': s_q, 'k': s_k, 'v': s_v,
                'o': s_o,
                'gate': s_gate, 'up': s_up, 'down': s_down,
            })

            # Free FP16 originals
            del w_q_fp16, w_k_fp16, w_v_fp16, w_o_fp16
            del w_gate_fp16, w_up_fp16, w_down_fp16

            # Create CompiledModels with INT8 weights
            # Each gets its own graph instance (graphs are cheap, it's the
            # compiler IR — the graph object is consumed during compilation)
            qkv_m = CompiledModel(
                build_qkv_graph_int8(self.hidden, self.q_dim, self.kv_dim),
                weights={'W_q': w_q_i8, 'W_k': w_k_i8, 'W_v': w_v_i8},
                core_mask=0x7, device=self._device, mem_flags=UNCACHEABLE)
            self.qkv_models.append(qkv_m)
            del w_q_i8, w_k_i8, w_v_i8

            o_m = CompiledModel(
                build_o_proj_graph_int8(self.q_dim, self.hidden),
                weights={'W_o': w_o_i8},
                core_mask=0x7, device=self._device, mem_flags=UNCACHEABLE)
            self.o_models.append(o_m)
            del w_o_i8

            gateup_m = CompiledModel(
                build_mlp_gateup_graph_int8(self.hidden, self.mlp_dim),
                weights={
                    'W_gate_lo': w_gate_i8[:, :N_lo].copy(),
                    'W_gate_hi': w_gate_i8[:, N_lo:].copy(),
                    'W_up_lo': w_up_i8[:, :N_lo].copy(),
                    'W_up_hi': w_up_i8[:, N_lo:].copy(),
                },
                core_mask=0x7, device=self._device, mem_flags=UNCACHEABLE)
            self.gateup_models.append(gateup_m)
            del w_gate_i8, w_up_i8

            down_m = CompiledModel(
                build_mlp_down_graph_int8(self.mlp_dim, self.hidden),
                weights={'W_down': w_down_i8},
                core_mask=0x7, device=self._device, mem_flags=UNCACHEABLE)
            self.down_models.append(down_m)
            del w_down_i8

            layer_ms = (time.perf_counter() - t_layer) * 1000
            if (i + 1) % 6 == 0 or i == self.n_layers - 1:
                print(f"    Layer {i+1}/{self.n_layers} ({layer_ms:.0f}ms)")

        compile_ms = (time.perf_counter() - t0) * 1000
        print(f"  Compiled {self.n_layers * 4} layer models in {compile_ms:.0f}ms")

        # ── Compile lm_head NPU model (INT8, N-tiled) ──
        print(f"  Compiling lm_head NPU model (INT8, {self.vocab_size} outputs)...")
        t0 = time.perf_counter()

        # lm_head weight = embed_weight^T: [hidden, vocab] = [2560, 151936]
        # embed_weight is [vocab, hidden], we need [hidden, vocab] for A @ B
        lm_w_fp16 = self.embed_weight.T.copy()  # [2560, 151936]
        lm_w_i8, self._lm_scale = quantize_weights_per_channel(lm_w_fp16)
        del lm_w_fp16

        lm_graph, self._lm_n_tiles = build_lm_head_graph_int8(
            self.hidden, self.vocab_size)

        n_full = self.vocab_size // NPU_MAX_N
        remainder = self.vocab_size % NPU_MAX_N
        lm_weights = {}
        for i in range(self._lm_n_tiles):
            col_start = i * NPU_MAX_N
            col_end = col_start + (NPU_MAX_N if i < n_full else remainder)
            lm_weights[f"W_{i}"] = lm_w_i8[:, col_start:col_end].copy()
        del lm_w_i8

        self.lm_head_model = CompiledModel(
            lm_graph, weights=lm_weights,
            core_mask=0x7, device=self._device, mem_flags=UNCACHEABLE)
        del lm_weights

        lm_ms = (time.perf_counter() - t0) * 1000
        print(f"  lm_head compiled in {lm_ms:.0f}ms "
              f"({self._lm_n_tiles} tiles, buf={self.lm_head_model.mem.size/1e6:.0f}MB)")

    def _embed(self, token_id):
        """Lookup token embedding. Returns [1, hidden] FP16."""
        return self.embed_weight[token_id:token_id+1].copy()

    def _lm_head(self, hidden_state):
        """Project hidden state to vocab logits on NPU (INT8). Returns [vocab_size]."""
        h_int8, scale_a = quantize_activation(hidden_state)
        result = self.lm_head_model(h=h_int8)

        # Gather and dequantize all tiles, concatenate
        n_full = self.vocab_size // NPU_MAX_N
        remainder = self.vocab_size % NPU_MAX_N
        tiles = []
        for i in range(self._lm_n_tiles):
            col_start = i * NPU_MAX_N
            N_tile = NPU_MAX_N if i < n_full else remainder
            col_end = col_start + N_tile
            tile_fp16 = dequantize_output(
                result[f"out_{i}"], scale_a, self._lm_scale[col_start:col_end])
            tiles.append(tile_fp16)

        logits = np.concatenate(tiles, axis=-1)  # [1, vocab_size]
        return logits.astype(np.float32)[0]  # [vocab_size]

    def _run_layer(self, layer_idx, x, kv_cache, position):
        """Run one decoder layer with INT8 NPU matmuls.

        Flow:
        1.  CPU RMSNorm -> h_fp16
        2.  CPU quantize(h) -> h_int8, scale_h
        3.  NPU QKV matmul (INT8xINT8->INT32)
        4.  CPU dequant(q,k,v) -> fp16
        5.  CPU Q/K head norms, RoPE
        6.  CPU KV cache, GQA attention -> attn_out_fp16
        7.  CPU quantize(attn_out) -> int8, scale_attn
        8.  NPU O matmul -> o_int32
        9.  CPU dequant(o) -> fp16; residual: res2 = o + x
        10. CPU RMSNorm -> h2_fp16
        11. CPU quantize(h2) -> int8, scale_h2
        12. NPU GateUp matmul -> gate_int32, up_int32
        13. CPU dequant + concat + SiLU*up -> h_mlp_fp16
        14. CPU quantize(h_mlp) -> int8, scale_mlp
        15. NPU Down matmul -> down_int32
        16. CPU dequant + residual: x_out = down + res2
        """
        eps = self.rms_norm_eps
        scales = self.layer_scales[layer_idx]

        # ── Step 1: CPU RMSNorm1 ──
        h = _cpu_rmsnorm(x, self.norm1_weights[layer_idx], eps=eps)

        # ── Step 2: Quantize activation for QKV ──
        h_int8, scale_h = quantize_activation(h)

        # ── Step 3: NPU QKV matmul (INT8) ──
        qkv = self.qkv_models[layer_idx](h=h_int8)
        q_raw = qkv["q"]   # [1, q_dim] fp32 (gathered from int32)
        k_raw = qkv["k"]   # [1, kv_dim] fp32
        v_raw = qkv["v"]   # [1, kv_dim] fp32

        # ── Step 4: Dequantize Q/K/V ──
        q_fp16 = dequantize_output(q_raw, scale_h, scales['q'])
        k_fp16 = dequantize_output(k_raw, scale_h, scales['k'])
        v_fp16 = dequantize_output(v_raw, scale_h, scales['v'])

        # Reshape to [n_heads, 1, head_dim]
        q = q_fp16.reshape(self.n_q_heads, 1, self.head_dim).astype(np.float32)
        k = k_fp16.reshape(self.n_kv_heads, 1, self.head_dim).astype(np.float32)
        v = v_fp16.reshape(self.n_kv_heads, 1, self.head_dim).astype(np.float32)

        # ── Step 5: CPU Q/K head norms (Qwen3-specific) + RoPE ──
        q = _cpu_head_rmsnorm(q, self.q_norm_weights[layer_idx], eps=eps)
        k = _cpu_head_rmsnorm(k, self.k_norm_weights[layer_idx], eps=eps)
        q = _apply_rope(q, self.rope_cos, self.rope_sin, position)
        k = _apply_rope(k, self.rope_cos, self.rope_sin, position)

        # ── Step 6: KV cache update ──
        k_cache, v_cache = kv_cache[layer_idx]
        if k_cache is None:
            k_cache = k
            v_cache = v
        else:
            k_cache = np.concatenate([k_cache, k], axis=1)
            v_cache = np.concatenate([v_cache, v], axis=1)
        kv_cache[layer_idx] = (k_cache, v_cache)

        # ── Step 6b: CPU GQA attention ──
        attn_out = _cpu_gqa_attention(
            q, k_cache, v_cache, self.n_kv_heads)  # [1, q_dim] FP32
        attn_out_fp16 = attn_out.astype(np.float16)

        # ── Step 7: Quantize activation for O proj ──
        attn_int8, scale_attn = quantize_activation(attn_out_fp16)

        # ── Step 8: NPU O matmul (INT8) ──
        o_result = self.o_models[layer_idx](attn_out=attn_int8)
        o_raw = o_result["o"]  # [1, hidden] fp32

        # ── Step 9: Dequantize O + residual ──
        o_fp16 = dequantize_output(o_raw, scale_attn, scales['o'])
        res2 = (o_fp16.astype(np.float32) + x.astype(np.float32)).astype(np.float16)

        # ── Step 10: CPU RMSNorm2 ──
        h2 = _cpu_rmsnorm(res2, self.norm2_weights[layer_idx], eps=eps)

        # ── Step 11: Quantize activation for GateUp ──
        h2_int8, scale_h2 = quantize_activation(h2)

        # ── Step 12: NPU GateUp matmul (INT8, N-tiled) ──
        gu = self.gateup_models[layer_idx](h2=h2_int8)
        gate_lo_raw = gu["gate_lo"]  # fp32
        gate_hi_raw = gu["gate_hi"]  # fp32
        up_lo_raw   = gu["up_lo"]    # fp32
        up_hi_raw   = gu["up_hi"]    # fp32

        # ── Step 13: Dequantize gate/up, concat, SiLU*up ──
        N_lo = min(self.mlp_dim, NPU_MAX_N)
        gate_lo = dequantize_output(gate_lo_raw, scale_h2, scales['gate'][:N_lo])
        gate_hi = dequantize_output(gate_hi_raw, scale_h2, scales['gate'][N_lo:])
        up_lo   = dequantize_output(up_lo_raw, scale_h2, scales['up'][:N_lo])
        up_hi   = dequantize_output(up_hi_raw, scale_h2, scales['up'][N_lo:])

        gate = np.concatenate([gate_lo, gate_hi], axis=-1)
        up   = np.concatenate([up_lo, up_hi], axis=-1)
        h_mlp = _cpu_silu_mul(gate, up)

        # ── Step 14: Quantize activation for Down proj ──
        h_mlp_int8, scale_mlp = quantize_activation(h_mlp)

        # ── Step 15: NPU Down matmul (INT8) ──
        down_result = self.down_models[layer_idx](h_mlp=h_mlp_int8)
        down_raw = down_result["down"]  # [1, hidden] fp32

        # ── Step 16: Dequantize down + residual ──
        down_fp16 = dequantize_output(down_raw, scale_mlp, scales['down'])
        x_out = (down_fp16.astype(np.float32) + res2.astype(np.float32)).astype(np.float16)

        return x_out

    def generate(self, prompt, max_tokens=50):
        """Generate text from a prompt."""
        # Tokenize
        input_ids = self.tokenizer.encode(prompt)

        print(f"  Input: {len(input_ids)} tokens")

        # Prefill: process all input tokens
        kv_cache = [(None, None)] * self.n_layers
        x = None

        t_prefill_start = time.perf_counter()
        for pos, token_id in enumerate(input_ids):
            x = self._embed(token_id)
            for layer_idx in range(self.n_layers):
                x = self._run_layer(layer_idx, x, kv_cache, pos)

        # Final norm (CPU) + lm_head for last position
        h_final = _cpu_rmsnorm(x, self.final_norm_weight, eps=self.rms_norm_eps)
        logits = self._lm_head(h_final)
        next_token = int(np.argmax(logits))
        t_prefill = time.perf_counter() - t_prefill_start
        print(f"  Prefill: {t_prefill*1000:.0f}ms ({len(input_ids)} tokens, "
              f"{t_prefill*1000/len(input_ids):.0f}ms/tok)")

        # Decode loop
        generated = [next_token]
        decode_times = []

        for step in range(max_tokens - 1):
            if next_token in self.eos_ids:
                break

            t0 = time.perf_counter()
            pos = len(input_ids) + step

            x = self._embed(next_token)
            for layer_idx in range(self.n_layers):
                x = self._run_layer(layer_idx, x, kv_cache, pos)

            h_final = _cpu_rmsnorm(x, self.final_norm_weight,
                                   eps=self.rms_norm_eps)
            logits = self._lm_head(h_final)
            next_token = int(np.argmax(logits))
            generated.append(next_token)

            dt = (time.perf_counter() - t0) * 1000
            decode_times.append(dt)

            # Progress
            text = self.tokenizer.decode(generated)
            sys.stdout.write(f"\r  [{len(generated)} tok, {dt:.0f}ms/tok] {text[:70]}")
            sys.stdout.flush()

        print()
        return {
            'token_ids': generated,
            'text': self.tokenizer.decode(generated),
            'prefill_ms': t_prefill * 1000,
            'decode_times_ms': decode_times,
        }

    def close(self):
        """Release all NPU resources."""
        for m in self.qkv_models:
            m.close()
        for m in self.o_models:
            m.close()
        for m in self.gateup_models:
            m.close()
        for m in self.down_models:
            m.close()
        self.lm_head_model.close()
        self._device.close()


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Qwen3-4B-Instruct INT8 NPU Inference")
    parser.add_argument("--prompt",
                        default="Explain what a transformer is in three sentences.")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--model-dir", default=MODEL_DIR)
    args = parser.parse_args()

    # Format prompt with chat template
    from pathlib import Path
    from npu.runtime.qwen3_cli import qwen_chat_prompt
    chat_prompt = qwen_chat_prompt(args.prompt)

    print("=" * 60)
    print("  Qwen3-4B-Instruct — INT8 NPU End-to-End Inference")
    print("=" * 60)
    print(f"  Prompt: {args.prompt}")
    print()

    print("[1/2] Loading model (INT8, 145 persistent models)...")
    t0 = time.perf_counter()
    model = Qwen3NPU_INT8(model_dir=args.model_dir)
    load_ms = (time.perf_counter() - t0) * 1000
    print(f"  Model ready in {load_ms:.0f}ms")

    print()
    print("[2/2] Generating...")
    result = model.generate(chat_prompt, max_tokens=args.max_tokens)

    print()
    print("=" * 60)
    print("  Output")
    print("=" * 60)
    print()
    print(result['text'])
    print()
    print("=" * 60)
    print("  Timing")
    print("=" * 60)
    prefill_ms = result['prefill_ms']
    dt = result['decode_times_ms']
    n = len(result['token_ids'])
    if dt:
        dt_arr = np.array(dt)
        print(f"  Prefill:    {prefill_ms:.0f} ms")
        print(f"  Decode:     {dt_arr.sum():.0f} ms  ({n} tokens)")
        print(f"  Per-token:  {dt_arr.mean():.1f} ms  (P50: {np.median(dt_arr):.1f})")
        print(f"  Throughput: {1000.0/dt_arr.mean():.1f} tok/s")

    model.close()


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
