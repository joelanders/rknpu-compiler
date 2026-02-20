#!/usr/bin/env python3
"""SmolVLM2-2.2B end-to-end text generation on RK3588 NPU.

Runs the full SmolLM2-1.7B decoder (24 layers) using our NPU compiler
with real weights loaded from HuggingFace safetensors.

NPU handles: all 7 matmul projections, SiLU, elementwise ops.
CPU handles: RMSNorm (FP32), attention, RoPE, embedding, lm_head.

Each decoder layer = 3 NPU submissions:
  Graph A: Q/K/V matmuls (multi-core)
  Graph B: O matmul (multi-core)
  Graph C: gate/up + SiLU + mul + down + residual_add (single-core, has SiLU LUT)

Usage:
    python3 tests/hardware/run_smolvlm2_npu.py
    python3 tests/hardware/run_smolvlm2_npu.py --prompt "What is 2+2?"
    python3 tests/hardware/run_smolvlm2_npu.py --max-tokens 100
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
MODEL_DIR = os.path.expanduser("~/code/SmolVLM2-2.2B-Instruct")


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
    """Map tensor names → safetensors file paths."""
    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    with open(index_path) as f:
        index = json.load(f)
    return {name: os.path.join(model_dir, fname)
            for name, fname in index['weight_map'].items()}


# ══════════════════════════════════════════════════════════════════════════════
# RoPE (Rotary Position Embeddings)
# ══════════════════════════════════════════════════════════════════════════════

def _build_rope_cache(max_seq_len, head_dim, rope_theta=130000.0):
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
    # cos/sin are [seq_len, dim//2], index by position
    if np.isscalar(position):
        c = cos[position]  # [dim//2]
        s = sin[position]
    else:
        c = cos[position]  # [seq_len, dim//2]
        s = sin[position]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)


# ══════════════════════════════════════════════════════════════════════════════
# CPU attention
# ══════════════════════════════════════════════════════════════════════════════

def _cpu_attention(q, k_cache, v_cache):
    """Standard MHA attention on CPU.

    q: [n_heads, 1, head_dim]
    k_cache: [n_heads, seq_len, head_dim]
    v_cache: [n_heads, seq_len, head_dim]
    Returns: [1, hidden_size]
    """
    n_heads, _, head_dim = q.shape
    scale = 1.0 / np.sqrt(head_dim).astype(np.float32)

    # Q × K^T: [n_heads, 1, head_dim] × [n_heads, head_dim, seq_len]
    scores = np.matmul(q, k_cache.transpose(0, 2, 1)) * scale  # [n_heads, 1, seq_len]

    # Softmax
    scores_max = scores.max(axis=-1, keepdims=True)
    exp_scores = np.exp(scores - scores_max)
    attn_weights = exp_scores / exp_scores.sum(axis=-1, keepdims=True)

    # Weighted sum: [n_heads, 1, seq_len] × [n_heads, seq_len, head_dim]
    context = np.matmul(attn_weights, v_cache)  # [n_heads, 1, head_dim]

    # Concatenate heads: [1, n_heads * head_dim]
    return context.transpose(1, 0, 2).reshape(1, n_heads * head_dim)


# ══════════════════════════════════════════════════════════════════════════════
# NPU Graph builders
# ══════════════════════════════════════════════════════════════════════════════

def build_qkv_graph(hidden):
    """Graph A: Q/K/V matmuls only (RMSNorm done on CPU).

    Inputs:  h [1, hidden] (already normalized)
    Outputs: q, k, v [1, hidden]
    """
    from npu.ir.tensors import Tensor
    from npu.ir.graph import OpGraph
    from npu.ir import MatmulOp

    t = lambda name, shape: Tensor(name, shape, "float16")

    t_h  = t("h",   (1, hidden))
    t_Wq = t("W_q", (hidden, hidden))
    t_Wk = t("W_k", (hidden, hidden))
    t_Wv = t("W_v", (hidden, hidden))
    t_q  = t("q",   (1, hidden))
    t_k  = t("k",   (1, hidden))
    t_v  = t("v",   (1, hidden))

    g = OpGraph()
    for tensor in [t_h, t_Wq, t_Wk, t_Wv]:
        g.add_tensor(tensor)

    g.add_op(MatmulOp(name="q_proj", A=t_h, B=t_Wq, C=t_q, precision="float16"))
    g.add_op(MatmulOp(name="k_proj", A=t_h, B=t_Wk, C=t_k, precision="float16"))
    g.add_op(MatmulOp(name="v_proj", A=t_h, B=t_Wv, C=t_v, precision="float16"))

    g.set_inputs(["h", "W_q", "W_k", "W_v"])
    g.set_outputs(["q", "k", "v"])
    return g


def build_o_proj_graph(hidden):
    """Graph B: O projection matmul only.

    Inputs:  attn_out [1, hidden]
    Outputs: o [1, hidden]
    """
    from npu.ir.tensors import Tensor
    from npu.ir.graph import OpGraph
    from npu.ir import MatmulOp

    t = lambda name, shape: Tensor(name, shape, "float16")

    t_attn_out = t("attn_out", (1, hidden))
    t_Wo       = t("W_o",      (hidden, hidden))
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
    """Graph C: gate/up → SiLU → mul → down → residual_add.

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


# ── CPU helpers ───────────────────────────────────────────────────────────────

def _cpu_rmsnorm(x_fp16, w_fp16, eps=1e-5):
    """RMSNorm on CPU in FP32. Returns FP16."""
    x = x_fp16.astype(np.float32)
    w = w_fp16.astype(np.float32)
    var = np.mean(x ** 2, axis=-1, keepdims=True)
    return ((x / np.sqrt(var + eps)) * w).astype(np.float16)


# ══════════════════════════════════════════════════════════════════════════════
# Model class
# ══════════════════════════════════════════════════════════════════════════════

class SmolVLM2NPU:
    """SmolVLM2-2.2B decoder running on RK3588 NPU with real weights.

    NPU handles: all 7 matmul projections, SiLU, elementwise ops.
    CPU handles: RMSNorm (FP32), attention, RoPE, embedding, lm_head.

    Each layer = 3 NPU submissions:
      Graph A: Q/K/V matmuls (multi-core)
      Graph B: O matmul (multi-core)
      Graph C: gate/up + SiLU + mul + down + residual_add (single-core)
    """

    def __init__(self, model_dir=MODEL_DIR, max_seq_len=512):
        from npu.runtime.compiled import CompiledModel

        # Config
        with open(os.path.join(model_dir, "config.json")) as f:
            config = json.load(f)
        tc = config['text_config']
        self.hidden = tc['hidden_size']           # 2048
        self.mlp_dim = tc['intermediate_size']    # 8192
        self.n_layers = tc['num_hidden_layers']   # 24
        self.head_dim = tc['head_dim']            # 64
        self.n_heads = self.hidden // self.head_dim  # 32
        self.vocab_size = tc['vocab_size']        # 49280
        self.rope_theta = tc.get('rope_theta', 130000.0)
        self.eos_token_id = config.get('pad_token_id', 128002)

        print(f"  Architecture: hidden={self.hidden}, MLP={self.mlp_dim}, "
              f"layers={self.n_layers}, heads={self.n_heads}, head_dim={self.head_dim}")

        # Tokenizer
        from tokenizers import Tokenizer
        self.tokenizer = Tokenizer.from_file(
            os.path.join(model_dir, "tokenizer.json"))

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
        self.norm1_weights = []  # input_layernorm per layer
        self.norm2_weights = []  # post_attention_layernorm per layer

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

            # Graph A: Q/K/V matmuls (multi-core, no LUT)
            g_a = build_qkv_graph(self.hidden)
            self.qkv_models.append(CompiledModel(
                g_a,
                weights={
                    'W_q': lw['q_proj'],
                    'W_k': lw['k_proj'],
                    'W_v': lw['v_proj'],
                },
                core_mask=0x7))

            # Graph B: O matmul (multi-core, no LUT)
            g_b = build_o_proj_graph(self.hidden)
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
        self.embed_weight = load("model.text_model.embed_tokens.weight")

        # Per-layer weights
        self.layer_weights = []
        for i in range(24):
            prefix = f"model.text_model.layers.{i}"
            lw = {
                'input_layernorm': load(f"{prefix}.input_layernorm.weight"),
                'post_attention_layernorm': load(f"{prefix}.post_attention_layernorm.weight"),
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
        self.final_norm_weight = load("model.text_model.norm.weight") if \
            "model.text_model.norm.weight" in weight_index else \
            load("model.norm.weight") if "model.norm.weight" in weight_index else \
            np.ones(self.hidden, dtype=np.float16)

        # LM head [vocab, hidden] — keep as-is for CPU matmul (y = x @ W^T)
        self.lm_head_weight = load("lm_head.weight")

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
        # ── CPU: RMSNorm1 (FP32 for numerical stability) ──
        h = _cpu_rmsnorm(x, self.norm1_weights[layer_idx])

        # ── NPU Graph A: Q/K/V matmuls (multi-core) ──
        qkv = self.qkv_models[layer_idx](h=h)
        q_flat = qkv["q"]
        k_flat = qkv["k"]
        v_flat = qkv["v"]

        # Reshape to [n_heads, 1, head_dim]
        q = q_flat.reshape(self.n_heads, 1, self.head_dim).astype(np.float32)
        k = k_flat.reshape(self.n_heads, 1, self.head_dim).astype(np.float32)
        v = v_flat.reshape(self.n_heads, 1, self.head_dim).astype(np.float32)

        # ── CPU: RoPE ──
        q = _apply_rope(q, self.rope_cos, self.rope_sin, position)
        k = _apply_rope(k, self.rope_cos, self.rope_sin, position)

        # ── CPU: KV cache update ──
        k_cache, v_cache = kv_cache[layer_idx]
        if k_cache is None:
            k_cache = k
            v_cache = v
        else:
            k_cache = np.concatenate([k_cache, k], axis=1)
            v_cache = np.concatenate([v_cache, v], axis=1)
        kv_cache[layer_idx] = (k_cache, v_cache)

        # ── CPU: Attention ──
        attn_out = _cpu_attention(q, k_cache, v_cache)  # [1, hidden] FP32
        attn_out_fp16 = attn_out.astype(np.float16)

        # ── NPU Graph B: O matmul (multi-core) ──
        o_result = self.o_models[layer_idx](attn_out=attn_out_fp16)
        o = o_result["o"]

        # ── CPU: Residual add + RMSNorm2 (FP32 for stability) ──
        res2 = (o.astype(np.float32) + x.astype(np.float32)).astype(np.float16)
        h2 = _cpu_rmsnorm(res2, self.norm2_weights[layer_idx])

        # ── NPU Graph C: MLP + residual (single-core due to SiLU LUT) ──
        result = self.mlp_models[layer_idx](h2=h2, res2=res2)
        return result["x_out"]

    def generate(self, prompt, max_tokens=50):
        """Generate text from a prompt."""
        # Tokenize
        enc = self.tokenizer.encode(prompt)
        input_ids = enc.ids

        # Find EOS tokens
        eos_ids = set()
        # Common EOS tokens for SmolVLM2
        for tid in [128001, 128008, 128009, self.eos_token_id]:
            if tid < self.vocab_size:
                eos_ids.add(tid)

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
        h_final = _cpu_rmsnorm(x, self.final_norm_weight)
        logits = self._lm_head(h_final)
        next_token = int(np.argmax(logits))
        t_prefill = time.perf_counter() - t_prefill_start
        print(f"  Prefill: {t_prefill*1000:.0f}ms ({len(input_ids)} tokens, "
              f"{t_prefill*1000/len(input_ids):.0f}ms/tok)")

        # Decode loop
        generated = [next_token]
        decode_times = []

        for step in range(max_tokens - 1):
            if next_token in eos_ids:
                break

            t0 = time.perf_counter()
            pos = len(input_ids) + step

            x = self._embed(next_token)
            for layer_idx in range(self.n_layers):
                x = self._run_layer(layer_idx, x, kv_cache, pos)

            h_final = _cpu_rmsnorm(x, self.final_norm_weight)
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
        description="SmolVLM2-2.2B NPU Inference")
    parser.add_argument("--prompt", default="Hello! What is 2 + 2?")
    parser.add_argument("--max-tokens", type=int, default=50)
    parser.add_argument("--model-dir", default=MODEL_DIR)
    args = parser.parse_args()

    print("=" * 60)
    print("  SmolVLM2-2.2B — NPU End-to-End Inference")
    print("=" * 60)
    print(f"  Prompt: {args.prompt}")
    print()

    print("[1/2] Loading model...")
    t0 = time.perf_counter()
    model = SmolVLM2NPU(model_dir=args.model_dir)
    load_ms = (time.perf_counter() - t0) * 1000
    print(f"  Model ready in {load_ms:.0f}ms")

    print()
    print("[2/2] Generating...")
    result = model.generate(args.prompt, max_tokens=args.max_tokens)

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
