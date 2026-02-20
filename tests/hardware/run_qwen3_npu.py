#!/usr/bin/env python3
"""Qwen3-4B-Instruct-2507 end-to-end text generation on RK3588 NPU.

Runs the full Qwen3-4B decoder (36 layers, GQA 32Q/8KV) using our NPU compiler
with real weights loaded from HuggingFace safetensors.

NPU handles: all 7 matmul projections, SiLU, elementwise ops.
CPU handles: RMSNorm (FP32), QK head norms, GQA attention, RoPE, embedding, lm_head.

Each decoder layer = 3 NPU submissions:
  Graph A: Q/K/V matmuls (multi-core)
  Graph B: O matmul (multi-core)
  Graph C: gate/up + SiLU + mul + down + residual_add (single-core, has SiLU LUT)

Usage:
    python3 tests/hardware/run_qwen3_npu.py
    python3 tests/hardware/run_qwen3_npu.py --prompt "What is 2+2?"
    python3 tests/hardware/run_qwen3_npu.py --max-tokens 100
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
# NPU Graph builders
# ══════════════════════════════════════════════════════════════════════════════

def build_qkv_graph(hidden, q_dim, kv_dim):
    """Graph A: Q/K/V matmuls only (RMSNorm done on CPU).

    Inputs:  h [1, hidden]
    Outputs: q [1, q_dim], k [1, kv_dim], v [1, kv_dim]
    """
    from npu.ir.tensors import Tensor
    from npu.ir.graph import OpGraph
    from npu.ir import MatmulOp

    t = lambda name, shape: Tensor(name, shape, "float16")

    t_h  = t("h",   (1, hidden))
    t_Wq = t("W_q", (hidden, q_dim))
    t_Wk = t("W_k", (hidden, kv_dim))
    t_Wv = t("W_v", (hidden, kv_dim))
    t_q  = t("q",   (1, q_dim))
    t_k  = t("k",   (1, kv_dim))
    t_v  = t("v",   (1, kv_dim))

    g = OpGraph()
    for tensor in [t_h, t_Wq, t_Wk, t_Wv]:
        g.add_tensor(tensor)

    g.add_op(MatmulOp(name="q_proj", A=t_h, B=t_Wq, C=t_q, precision="float16"))
    g.add_op(MatmulOp(name="k_proj", A=t_h, B=t_Wk, C=t_k, precision="float16"))
    g.add_op(MatmulOp(name="v_proj", A=t_h, B=t_Wv, C=t_v, precision="float16"))

    g.set_inputs(["h", "W_q", "W_k", "W_v"])
    g.set_outputs(["q", "k", "v"])
    return g


def build_o_proj_graph(q_dim, hidden):
    """Graph B: O projection matmul only.

    Inputs:  attn_out [1, q_dim]
    Outputs: o [1, hidden]
    """
    from npu.ir.tensors import Tensor
    from npu.ir.graph import OpGraph
    from npu.ir import MatmulOp

    t = lambda name, shape: Tensor(name, shape, "float16")

    t_attn_out = t("attn_out", (1, q_dim))
    t_Wo       = t("W_o",      (q_dim, hidden))
    t_o        = t("o",         (1, hidden))

    g = OpGraph()
    for tensor in [t_attn_out, t_Wo]:
        g.add_tensor(tensor)

    g.add_op(MatmulOp(name="o_proj", A=t_attn_out, B=t_Wo, C=t_o,
                       precision="float16"))

    g.set_inputs(["attn_out", "W_o"])
    g.set_outputs(["o"])
    return g


def build_mlp_graph(hidden, mlp_dim):
    """Graph C: gate/up -> SiLU -> mul -> down -> residual_add.

    RMSNorm already done on CPU. Takes normalized h2 and residual res2.

    Inputs:  h2 [1, hidden], res2 [1, hidden]
    Outputs: x_out [1, hidden]
    """
    from npu.ir.tensors import Tensor
    from npu.ir.graph import OpGraph
    from npu.ir import MatmulOp, SiLUOp, ElementwiseOp

    t = lambda name, shape: Tensor(name, shape, "float16")

    # Inputs (activations from CPU)
    t_h2   = t("h2",   (1, hidden))
    t_res2 = t("res2", (1, hidden))

    # Weights
    t_Wgate = t("W_gate", (hidden, mlp_dim))
    t_Wup   = t("W_up",   (hidden, mlp_dim))
    t_Wdown = t("W_down", (mlp_dim, hidden))

    # Intermediates
    t_gate   = t("gate",      (1, mlp_dim))
    t_up     = t("up",        (1, mlp_dim))
    t_silu_g = t("silu_gate", (1, mlp_dim))
    t_h_mlp  = t("h_mlp",    (1, mlp_dim))
    t_down   = t("down",      (1, hidden))

    # Output
    t_x_out = t("x_out", (1, hidden))

    g = OpGraph()
    for tensor in [t_h2, t_res2, t_Wgate, t_Wup, t_Wdown]:
        g.add_tensor(tensor)

    g.add_op(MatmulOp(name="gate_proj", A=t_h2, B=t_Wgate, C=t_gate,
                       precision="float16"))
    g.add_op(MatmulOp(name="up_proj", A=t_h2, B=t_Wup, C=t_up,
                       precision="float16"))
    g.add_op(SiLUOp(name="silu", input=t_gate, output=t_silu_g))
    g.add_op(ElementwiseOp(name="mul_gate_up", op_type="Mul",
                            inputs=[t_silu_g, t_up], output=t_h_mlp))
    g.add_op(MatmulOp(name="down_proj", A=t_h_mlp, B=t_Wdown, C=t_down,
                       precision="float16"))
    g.add_op(ElementwiseOp(name="residual_add", op_type="Add",
                            inputs=[t_down, t_res2], output=t_x_out))

    g.set_inputs(["h2", "res2", "W_gate", "W_up", "W_down"])
    g.set_outputs(["x_out"])
    return g


# ══════════════════════════════════════════════════════════════════════════════
# Model class
# ══════════════════════════════════════════════════════════════════════════════

class Qwen3NPU:
    """Qwen3-4B-Instruct decoder running on RK3588 NPU with real weights.

    NPU handles: all 7 matmul projections, SiLU, elementwise ops.
    CPU handles: RMSNorm, QK head norms, GQA attention, RoPE, embedding, lm_head.

    Each layer = 3 NPU submissions:
      Graph A: Q/K/V matmuls (multi-core)
      Graph B: O matmul (multi-core)
      Graph C: gate/up + SiLU + mul + down + residual_add (single-core)
    """

    def __init__(self, model_dir=MODEL_DIR, max_seq_len=512):
        from npu.runtime.compiled import CompiledModel
        from pathlib import Path
        from npu.runtime.qwen3_cli import (
            load_qwen_tokenizer, load_qwen_eos_ids,
        )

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

        # Tokenizer
        self.tokenizer = load_qwen_tokenizer(Path(model_dir))
        self.eos_ids = set(load_qwen_eos_ids(Path(model_dir)))

        # RoPE cache
        self.rope_cos, self.rope_sin = _build_rope_cache(
            max_seq_len, self.head_dim, self.rope_theta)

        # Load weights
        print(f"  Loading weights from safetensors...")
        t0 = time.perf_counter()
        weight_index = _build_weight_index(model_dir)
        self._load_weights(weight_index)
        print(f"  Weights loaded in {(time.perf_counter()-t0)*1000:.0f}ms")

        # Keep norm weights on CPU (FP32 norms needed for numerical stability)
        self.norm1_weights = []   # input_layernorm per layer
        self.norm2_weights = []   # post_attention_layernorm per layer
        self.q_norm_weights = []  # per-head Q norm per layer
        self.k_norm_weights = []  # per-head K norm per layer

        # Compile NPU models (3 graphs per layer)
        print(f"  Compiling {self.n_layers} decoder layers (3 NPU models each)...")
        t0 = time.perf_counter()
        self.qkv_models = []    # Graph A: Q/K/V matmuls
        self.o_models = []      # Graph B: O matmul
        self.mlp_models = []    # Graph C: MLP + residual

        for i in range(self.n_layers):
            lw = self.layer_weights[i]

            # Save norm weights for CPU execution
            self.norm1_weights.append(lw['input_layernorm'])
            self.norm2_weights.append(lw['post_attention_layernorm'])
            self.q_norm_weights.append(lw['q_norm'])
            self.k_norm_weights.append(lw['k_norm'])

            # Graph A: Q/K/V matmuls (multi-core, no LUT)
            g_a = build_qkv_graph(self.hidden, self.q_dim, self.kv_dim)
            self.qkv_models.append(CompiledModel(
                g_a,
                weights={
                    'W_q': lw['q_proj'],
                    'W_k': lw['k_proj'],
                    'W_v': lw['v_proj'],
                },
                core_mask=0x7))

            # Graph B: O matmul (multi-core, no LUT)
            g_b = build_o_proj_graph(self.q_dim, self.hidden)
            self.o_models.append(CompiledModel(
                g_b,
                weights={'W_o': lw['o_proj']},
                core_mask=0x7))

            # Graph C: MLP + residual (single-core due to SiLU LUT)
            g_c = build_mlp_graph(self.hidden, self.mlp_dim)
            self.mlp_models.append(CompiledModel(
                g_c,
                weights={
                    'W_gate': lw['gate_proj'],
                    'W_up': lw['up_proj'],
                    'W_down': lw['down_proj'],
                },
                core_mask=0x7))

            # Free numpy weight arrays — data is now in DMA buffers
            self.layer_weights[i] = None

            if (i + 1) % 6 == 0 or i == self.n_layers - 1:
                print(f"    Compiled layer {i+1}/{self.n_layers}")

        compile_ms = (time.perf_counter() - t0) * 1000
        print(f"  Compiled in {compile_ms:.0f}ms "
              f"({3*self.n_layers} NPU models)")

    def _load_weights(self, weight_index):
        """Load all weights from safetensors into numpy arrays."""
        def load(name):
            path = weight_index[name]
            w = _load_safetensors_tensor(path, name)
            return w.astype(np.float16) if w.dtype != np.float16 else w

        # Embedding table [vocab_size, hidden]
        self.embed_weight = load("model.embed_tokens.weight")

        # LM head — tied to embed_tokens in Qwen3
        self.lm_head_weight = self.embed_weight

        # Per-layer weights
        self.layer_weights = []
        for i in range(self.n_layers):
            prefix = f"model.layers.{i}"
            lw = {
                'input_layernorm': load(f"{prefix}.input_layernorm.weight"),
                'post_attention_layernorm': load(f"{prefix}.post_attention_layernorm.weight"),
                # Q/K head norms (Qwen3-specific)
                'q_norm': load(f"{prefix}.self_attn.q_norm.weight"),
                'k_norm': load(f"{prefix}.self_attn.k_norm.weight"),
                # Matmul weights: HF stores [out, in], we need [in, out] = transposed
                'q_proj': load(f"{prefix}.self_attn.q_proj.weight").T.copy(),
                'k_proj': load(f"{prefix}.self_attn.k_proj.weight").T.copy(),
                'v_proj': load(f"{prefix}.self_attn.v_proj.weight").T.copy(),
                'o_proj': load(f"{prefix}.self_attn.o_proj.weight").T.copy(),
                'gate_proj': load(f"{prefix}.mlp.gate_proj.weight").T.copy(),
                'up_proj': load(f"{prefix}.mlp.up_proj.weight").T.copy(),
                'down_proj': load(f"{prefix}.mlp.down_proj.weight").T.copy(),
            }
            self.layer_weights.append(lw)

        # Final norm
        self.final_norm_weight = load("model.norm.weight")

    def _embed(self, token_id):
        """Lookup token embedding. Returns [1, hidden] FP16."""
        return self.embed_weight[token_id:token_id+1].copy()

    def _lm_head(self, hidden_state):
        """Project hidden state to vocab logits on CPU. Returns [vocab_size]."""
        h = hidden_state.astype(np.float32)
        w = self.lm_head_weight.astype(np.float32)
        logits = h @ w.T  # [1, vocab]
        return logits[0]  # [vocab]

    def _run_layer(self, layer_idx, x, kv_cache, position):
        """Run one decoder layer. Returns next x [1, hidden] FP16."""
        eps = self.rms_norm_eps

        # ── Step 1: CPU RMSNorm1 ──
        h = _cpu_rmsnorm(x, self.norm1_weights[layer_idx], eps=eps)

        # ── Step 2: NPU Graph A: Q/K/V matmuls ──
        qkv = self.qkv_models[layer_idx](h=h)
        q_flat = qkv["q"]  # [1, q_dim=4096]
        k_flat = qkv["k"]  # [1, kv_dim=1024]
        v_flat = qkv["v"]  # [1, kv_dim=1024]

        # Reshape to [n_heads, 1, head_dim]
        q = q_flat.reshape(self.n_q_heads, 1, self.head_dim).astype(np.float32)
        k = k_flat.reshape(self.n_kv_heads, 1, self.head_dim).astype(np.float32)
        v = v_flat.reshape(self.n_kv_heads, 1, self.head_dim).astype(np.float32)

        # ── Step 3: CPU Q/K head norms (Qwen3-specific) ──
        q = _cpu_head_rmsnorm(q, self.q_norm_weights[layer_idx], eps=eps)
        k = _cpu_head_rmsnorm(k, self.k_norm_weights[layer_idx], eps=eps)

        # ── Step 4: CPU RoPE ──
        q = _apply_rope(q, self.rope_cos, self.rope_sin, position)
        k = _apply_rope(k, self.rope_cos, self.rope_sin, position)

        # ── Step 5: KV cache update (8 KV heads only) ──
        k_cache, v_cache = kv_cache[layer_idx]
        if k_cache is None:
            k_cache = k
            v_cache = v
        else:
            k_cache = np.concatenate([k_cache, k], axis=1)
            v_cache = np.concatenate([v_cache, v], axis=1)
        kv_cache[layer_idx] = (k_cache, v_cache)

        # ── Step 6: CPU GQA attention ──
        attn_out = _cpu_gqa_attention(
            q, k_cache, v_cache, self.n_kv_heads)  # [1, q_dim] FP32
        attn_out_fp16 = attn_out.astype(np.float16)

        # ── Step 7: NPU Graph B: O proj [1, q_dim] -> [1, hidden] ──
        o_result = self.o_models[layer_idx](attn_out=attn_out_fp16)
        o = o_result["o"]

        # ── Step 8: CPU residual + RMSNorm2 ──
        res2 = (o.astype(np.float32) + x.astype(np.float32)).astype(np.float16)
        h2 = _cpu_rmsnorm(res2, self.norm2_weights[layer_idx], eps=eps)

        # ── Step 9: NPU Graph C: MLP + residual ──
        result = self.mlp_models[layer_idx](h2=h2, res2=res2)
        return result["x_out"]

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
        for m in self.mlp_models:
            m.close()


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Qwen3-4B-Instruct NPU Inference")
    parser.add_argument("--prompt", default="Hello! What is 2 + 2?")
    parser.add_argument("--max-tokens", type=int, default=50)
    parser.add_argument("--model-dir", default=MODEL_DIR)
    args = parser.parse_args()

    # Format prompt with chat template
    from pathlib import Path
    from npu.runtime.qwen3_cli import qwen_chat_prompt
    chat_prompt = qwen_chat_prompt(args.prompt)

    print("=" * 60)
    print("  Qwen3-4B-Instruct — NPU End-to-End Inference")
    print("=" * 60)
    print(f"  Prompt: {args.prompt}")
    print()

    print("[1/2] Loading model...")
    t0 = time.perf_counter()
    model = Qwen3NPU(model_dir=args.model_dir)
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
