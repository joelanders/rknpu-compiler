#!/usr/bin/env python3
"""Qwen3-4B-Instruct-2507 end-to-end text generation on RK3588 NPU.

Runs the full Qwen3-4B decoder (36 layers, GQA 32Q/8KV) using our NPU compiler
with real weights loaded from HuggingFace safetensors.

NPU handles: all 7 matmul projections, SiLU, elementwise ops.
CPU handles: RMSNorm (FP32), QK head norms, GQA attention, RoPE, embedding, lm_head.

Each decoder layer = 4 NPU submissions:
  Graph A:  Q/K/V matmuls (multi-core)
  Graph B:  O matmul (multi-core)
  Graph C1: gate/up matmuls (multi-core)
  Graph C2: down + residual_add (multi-core)

With --attention npu, attention is also run on NPU via SDPA (1-submit path).

Usage:
    python3 tests/hardware/run_qwen3_npu.py
    python3 tests/hardware/run_qwen3_npu.py --prompt "What is 2+2?"
    python3 tests/hardware/run_qwen3_npu.py --max-tokens 100
    python3 tests/hardware/run_qwen3_npu.py --attention npu   # NPU SDPA attention
"""
import argparse
import hashlib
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


NPU_MAX_N = 8192  # Max output channels per NPU matmul submit


def build_mlp_gateup_graph(hidden, mlp_dim):
    """Graph C1: gate_proj + up_proj, manually N-tiled.

    mlp_dim=9728 > NPU_MAX_N=8192, so we split each weight along N:
      gate = concat(gate_lo[8192], gate_hi[1536])
      up   = concat(up_lo[8192],   up_hi[1536])

    SiLU+Mul done on CPU afterwards.

    Inputs:  h2 [1, hidden]
    Outputs: gate_lo [1, N_lo], gate_hi [1, N_hi],
             up_lo [1, N_lo], up_hi [1, N_hi]
    """
    from npu.ir.tensors import Tensor
    from npu.ir.graph import OpGraph
    from npu.ir import MatmulOp

    N_lo = min(mlp_dim, NPU_MAX_N)  # 8192
    N_hi = mlp_dim - N_lo            # 1536

    t = lambda name, shape: Tensor(name, shape, "float16")

    t_h2 = t("h2", (1, hidden))

    t_Wg_lo = t("W_gate_lo", (hidden, N_lo))
    t_Wg_hi = t("W_gate_hi", (hidden, N_hi))
    t_Wu_lo = t("W_up_lo",   (hidden, N_lo))
    t_Wu_hi = t("W_up_hi",   (hidden, N_hi))

    t_g_lo = t("gate_lo", (1, N_lo))
    t_g_hi = t("gate_hi", (1, N_hi))
    t_u_lo = t("up_lo",   (1, N_lo))
    t_u_hi = t("up_hi",   (1, N_hi))

    g = OpGraph()
    for tensor in [t_h2, t_Wg_lo, t_Wg_hi, t_Wu_lo, t_Wu_hi]:
        g.add_tensor(tensor)

    g.add_op(MatmulOp(name="gate_lo", A=t_h2, B=t_Wg_lo, C=t_g_lo, precision="float16"))
    g.add_op(MatmulOp(name="gate_hi", A=t_h2, B=t_Wg_hi, C=t_g_hi, precision="float16"))
    g.add_op(MatmulOp(name="up_lo",   A=t_h2, B=t_Wu_lo, C=t_u_lo, precision="float16"))
    g.add_op(MatmulOp(name="up_hi",   A=t_h2, B=t_Wu_hi, C=t_u_hi, precision="float16"))

    g.set_inputs(["h2", "W_gate_lo", "W_gate_hi", "W_up_lo", "W_up_hi"])
    g.set_outputs(["gate_lo", "gate_hi", "up_lo", "up_hi"])
    return g


def build_mlp_down_graph(mlp_dim, hidden):
    """Graph C2: down_proj + residual_add.

    Inputs:  h_mlp [1, mlp_dim], res2 [1, hidden]
    Outputs: x_out [1, hidden]
    """
    from npu.ir.tensors import Tensor
    from npu.ir.graph import OpGraph
    from npu.ir import MatmulOp, ElementwiseOp

    t = lambda name, shape: Tensor(name, shape, "float16")

    t_h_mlp = t("h_mlp", (1, mlp_dim))
    t_res2  = t("res2",  (1, hidden))
    t_Wdown = t("W_down", (mlp_dim, hidden))
    t_down  = t("down",   (1, hidden))
    t_x_out = t("x_out",  (1, hidden))

    g = OpGraph()
    for tensor in [t_h_mlp, t_res2, t_Wdown]:
        g.add_tensor(tensor)

    g.add_op(MatmulOp(name="down_proj", A=t_h_mlp, B=t_Wdown, C=t_down,
                       precision="float16"))
    g.add_op(ElementwiseOp(name="residual_add", op_type="Add",
                            inputs=[t_down, t_res2], output=t_x_out))

    g.set_inputs(["h_mlp", "res2", "W_down"])
    g.set_outputs(["x_out"])
    return g


# ══════════════════════════════════════════════════════════════════════════════
# Weight cache — pack once, reload instantly
# ══════════════════════════════════════════════════════════════════════════════

_CACHE_MAGIC = b"NPUW"
_CACHE_VERSION = 2  # v2: layer-ordered for streaming write + mmap read


def _build_snap_cache(cache_file, models, n_layers, load_fn, N_lo):
    """Pack all layers' weights and write to cache file.

    Writes one layer at a time so only ~200MB of snapshot data lives in
    Python heap at any moment.  The cache file can then be mmap'd for
    zero-copy reads.

    Format: NPUW(4) | ver(4) | n_layers(4) |
      For each layer:
        For each of 4 models (qkv, o, gateup, down):
          lo(4) | blob_size(4) | blob_data(blob_size)
    """
    qkv_model, o_model, gateup_model, down_model = models
    os.makedirs(os.path.dirname(cache_file), exist_ok=True)

    with open(cache_file, 'wb') as f:
        f.write(_CACHE_MAGIC)
        f.write(struct.pack('<II', _CACHE_VERSION, n_layers))

        for i in range(n_layers):
            prefix = f"model.layers.{i}"

            if i == 0:
                # Layer 0 is already packed from compilation
                for m in models:
                    snap = m.snapshot_weight_region()
                    f.write(struct.pack('<II', snap[0], len(snap[1])))
                    f.write(snap[1])
            else:
                # QKV
                w_q = load_fn(f"{prefix}.self_attn.q_proj.weight").T.copy()
                w_k = load_fn(f"{prefix}.self_attn.k_proj.weight").T.copy()
                w_v = load_fn(f"{prefix}.self_attn.v_proj.weight").T.copy()
                qkv_model.repack_weights(
                    {'W_q': w_q, 'W_k': w_k, 'W_v': w_v})
                snap = qkv_model.snapshot_weight_region()
                f.write(struct.pack('<II', snap[0], len(snap[1])))
                f.write(snap[1])
                del w_q, w_k, w_v, snap

                # O
                w_o = load_fn(f"{prefix}.self_attn.o_proj.weight").T.copy()
                o_model.repack_weights({'W_o': w_o})
                snap = o_model.snapshot_weight_region()
                f.write(struct.pack('<II', snap[0], len(snap[1])))
                f.write(snap[1])
                del w_o, snap

                # GateUp (N-tiled)
                w_gate = load_fn(
                    f"{prefix}.mlp.gate_proj.weight").T.copy()
                w_up = load_fn(f"{prefix}.mlp.up_proj.weight").T.copy()
                gateup_model.repack_weights({
                    'W_gate_lo': w_gate[:, :N_lo].copy(),
                    'W_gate_hi': w_gate[:, N_lo:].copy(),
                    'W_up_lo': w_up[:, :N_lo].copy(),
                    'W_up_hi': w_up[:, N_lo:].copy(),
                })
                snap = gateup_model.snapshot_weight_region()
                f.write(struct.pack('<II', snap[0], len(snap[1])))
                f.write(snap[1])
                del w_gate, w_up, snap

                # Down
                w_down = load_fn(
                    f"{prefix}.mlp.down_proj.weight").T.copy()
                down_model.repack_weights({'W_down': w_down})
                snap = down_model.snapshot_weight_region()
                f.write(struct.pack('<II', snap[0], len(snap[1])))
                f.write(snap[1])
                del w_down, snap

            if (i + 1) % 6 == 0 or i == n_layers - 1:
                print(f"    Layer {i+1}/{n_layers}")


def _load_snap_cache(cache_file):
    """Read cache file into memory → 4 lists of (lo, bytes).

    Pre-reads all snapshot data into Python heap (~7GB) so that
    restore_weight_region never triggers page faults from disk.
    This avoids the eMMC I/O bottleneck that makes mmap unusable
    when the page cache can't hold the full file.

    Returns snap_lists (no handles needed — data lives in heap).
    """
    with open(cache_file, 'rb') as f:
        magic = f.read(4)
        if magic != _CACHE_MAGIC:
            return None
        ver, n_layers = struct.unpack('<II', f.read(8))
        if ver != _CACHE_VERSION:
            return None

        snaps = [[] for _ in range(4)]  # qkv, o, gateup, down
        for layer in range(n_layers):
            for m in range(4):
                lo, bsz = struct.unpack('<II', f.read(8))
                blob = f.read(bsz)
                snaps[m].append((lo, blob))
            if (layer + 1) % 12 == 0:
                print(f"      {layer+1}/{n_layers} layers loaded")

    return snaps


# ══════════════════════════════════════════════════════════════════════════════
# SDPA model cache — lazily compile per S_k
# ══════════════════════════════════════════════════════════════════════════════

class SDPAModelCache:
    """Cache of compiled SDPA models keyed by KV sequence length.

    Each model handles GroupQueryAttention for (S=1, S_k) with the same
    head configuration.  No per-layer weights — one model per S_k serves
    all 36 layers.
    """

    def __init__(self, device, num_heads, kv_num_heads, head_dim):
        self._device = device
        self._num_heads = num_heads
        self._kv_num_heads = kv_num_heads
        self._head_dim = head_dim
        self._q_dim = num_heads * head_dim
        self._kv_dim = kv_num_heads * head_dim
        self._scale = 1.0 / np.sqrt(float(head_dim))
        self._cache = {}  # S_k -> CompiledModel

    def get(self, S_k):
        """Get or compile a model for the given S_k."""
        if S_k not in self._cache:
            self._cache[S_k] = self._compile(S_k)
        return self._cache[S_k]

    def _compile(self, S_k):
        from npu.ir.tensors import Tensor
        from npu.ir.ops import GroupQueryAttentionOp
        from npu.ir.graph import OpGraph
        from npu.runtime.compiled import CompiledModel

        B, S = 1, 1
        q_t = Tensor(name="q", shape=(B, S, self._q_dim), dtype="float16")
        k_t = Tensor(name="k", shape=(B, S_k, self._kv_dim), dtype="float16")
        v_t = Tensor(name="v", shape=(B, S_k, self._kv_dim), dtype="float16")
        out_t = Tensor(name="out", shape=(B, S, self._q_dim), dtype="float16")

        graph = OpGraph()
        for t in (q_t, k_t, v_t, out_t):
            graph.add_tensor(t)
        graph.add_op(GroupQueryAttentionOp(
            name="gqa", query=q_t, key=k_t, value=v_t, output=out_t,
            num_heads=self._num_heads, kv_num_heads=self._kv_num_heads,
            scale=self._scale,
        ))
        graph.set_inputs(["q", "k", "v"])
        graph.set_outputs(["out"])

        return CompiledModel(graph, weights={},
                             config={'enable_sdpa_npu': True},
                             device=self._device)

    def close(self):
        for m in self._cache.values():
            m.close()
        self._cache.clear()


# ══════════════════════════════════════════════════════════════════════════════
# Model class
# ══════════════════════════════════════════════════════════════════════════════

class Qwen3NPU:
    """Qwen3-4B-Instruct decoder running on RK3588 NPU with real weights.

    NPU handles: all 7 matmul projections, SiLU, elementwise ops.
    CPU handles: RMSNorm, QK head norms, GQA attention, RoPE, embedding, lm_head.

    Each layer = 4 NPU submissions:
      Graph A:  Q/K/V matmuls (multi-core)
      Graph B:  O matmul (multi-core)
      Graph C1: gate/up matmuls (multi-core)
      Graph C2: down matmul + residual_add (multi-core)
    """

    def __init__(self, model_dir=MODEL_DIR, max_seq_len=512,
                 use_npu_sdpa=False):
        from npu.runtime.compiled import CompiledModel
        from npu.runtime.device import Device, MEM_DEFAULT
        from pathlib import Path
        from npu.runtime.qwen3_cli import (
            load_qwen_tokenizer, load_qwen_eos_ids,
        )

        self._use_npu_sdpa = use_npu_sdpa

        # Single shared NPU device fd for all CompiledModels
        self._device = Device()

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

        # Build weight index
        weight_index = _build_weight_index(model_dir)

        def load(name):
            path = weight_index[name]
            w = _load_safetensors_tensor(path, name)
            return w.astype(np.float16) if w.dtype != np.float16 else w

        # Embedding table [vocab_size, hidden] — keep in memory
        print(f"  Loading embeddings...")
        self.embed_weight = load("model.embed_tokens.weight")
        self.lm_head_weight = self.embed_weight  # tied weights
        self.final_norm_weight = load("model.norm.weight")

        # Compile 4 shared NPU models (one per graph type) and load all
        # layer weights.  The IOMMU only has 4 GB of address space, so we
        # can't allocate DMA for all 36 layers.  Instead we keep 4 models
        # and swap weights before each layer via repack_weights().
        N_lo = min(self.mlp_dim, NPU_MAX_N)
        print(f"  Compiling 4 shared NPU models...")
        t0 = time.perf_counter()

        # Compile with layer-0 weights (shapes are identical across layers)
        prefix0 = "model.layers.0"
        w_q0 = load(f"{prefix0}.self_attn.q_proj.weight").T.copy()
        w_k0 = load(f"{prefix0}.self_attn.k_proj.weight").T.copy()
        w_v0 = load(f"{prefix0}.self_attn.v_proj.weight").T.copy()
        self.qkv_model = CompiledModel(
            build_qkv_graph(self.hidden, self.q_dim, self.kv_dim),
            weights={'W_q': w_q0, 'W_k': w_k0, 'W_v': w_v0},
            core_mask=0x7, device=self._device, mem_flags=MEM_DEFAULT)

        w_o0 = load(f"{prefix0}.self_attn.o_proj.weight").T.copy()
        self.o_model = CompiledModel(
            build_o_proj_graph(self.q_dim, self.hidden),
            weights={'W_o': w_o0},
            core_mask=0x7, device=self._device, mem_flags=MEM_DEFAULT)

        w_gate0 = load(f"{prefix0}.mlp.gate_proj.weight").T.copy()
        w_up0 = load(f"{prefix0}.mlp.up_proj.weight").T.copy()
        self.gateup_model = CompiledModel(
            build_mlp_gateup_graph(self.hidden, self.mlp_dim),
            weights={
                'W_gate_lo': w_gate0[:, :N_lo].copy(),
                'W_gate_hi': w_gate0[:, N_lo:].copy(),
                'W_up_lo': w_up0[:, :N_lo].copy(),
                'W_up_hi': w_up0[:, N_lo:].copy(),
            },
            core_mask=0x7, device=self._device, mem_flags=MEM_DEFAULT)

        w_down0 = load(f"{prefix0}.mlp.down_proj.weight").T.copy()
        self.down_model = CompiledModel(
            build_mlp_down_graph(self.mlp_dim, self.hidden),
            weights={'W_down': w_down0},
            core_mask=0x7, device=self._device, mem_flags=MEM_DEFAULT)

        compile_ms = (time.perf_counter() - t0) * 1000
        print(f"  Compiled in {compile_ms:.0f}ms (4 shared NPU models)")

        # Free layer-0 raw weights used for compilation
        del w_q0, w_k0, w_v0, w_o0, w_gate0, w_up0, w_down0

        # ── Load CPU weights (norms) — always from safetensors (tiny) ──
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

        # ── Pre-packed weight snapshots: mmap from cache or pack fresh ──
        cache_dir = os.path.join(model_dir, ".npu_cache")
        cache_file = os.path.join(cache_dir, "packed_weights.bin")

        snap_lists = None

        if os.path.exists(cache_file):
            print(f"  Loading pre-packed weights from cache...")
            t0 = time.perf_counter()
            snap_lists = _load_snap_cache(cache_file)
            if snap_lists and len(snap_lists) == 4 and all(
                    len(s) == self.n_layers for s in snap_lists):
                self._qkv_snaps, self._o_snaps, self._gateup_snaps, \
                    self._down_snaps = snap_lists
                load_ms = (time.perf_counter() - t0) * 1000
                total_mb = sum(len(b) for sl in snap_lists for _, b in sl) / 1e6
                print(f"  Loaded {self.n_layers} layers from cache "
                      f"in {load_ms:.0f}ms ({total_mb:.0f} MB in heap)")
            else:
                print(f"  Cache invalid, rebuilding...")
                os.remove(cache_file)
                snap_lists = None

        if snap_lists is None:
            print(f"  Pre-packing {self.n_layers} layers' weights "
                  f"(first run, will cache)...")
            t0 = time.perf_counter()
            _build_snap_cache(
                cache_file,
                [self.qkv_model, self.o_model,
                 self.gateup_model, self.down_model],
                self.n_layers, load, N_lo)
            pack_ms = (time.perf_counter() - t0) * 1000
            cache_mb = os.path.getsize(cache_file) / 1e6
            print(f"  Weights cached in {pack_ms:.0f}ms "
                  f"({cache_mb:.0f} MB on disk)")

            # Load the cache we just wrote
            snap_lists = _load_snap_cache(cache_file)
            self._qkv_snaps, self._o_snaps, self._gateup_snaps, \
                self._down_snaps = snap_lists

        # ── SDPA model cache (optional) ──
        self.sdpa_cache = None
        if self._use_npu_sdpa:
            self.sdpa_cache = SDPAModelCache(
                self._device, self.n_q_heads, self.n_kv_heads, self.head_dim)
            print(f"  NPU SDPA attention enabled (compiled lazily per S_k)")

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

        # ── Step 2: NPU Graph A: Q/K/V matmuls (swap weights first) ──
        self.qkv_model.restore_weight_region(self._qkv_snaps[layer_idx])
        qkv = self.qkv_model(h=h)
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

        # ── Step 6: Attention (CPU or NPU SDPA) ──
        if self._use_npu_sdpa:
            S_k = k_cache.shape[1]
            sdpa = self.sdpa_cache.get(S_k)

            # q: [n_q_heads, 1, D] FP32 -> [1, 1, q_dim] FP16
            q_sdpa = q.transpose(1, 0, 2).reshape(
                1, 1, self.q_dim).astype(np.float16)
            # k_cache: [n_kv_heads, S_k, D] FP32 -> [1, S_k, kv_dim] FP16
            k_sdpa = k_cache.transpose(1, 0, 2).reshape(
                1, S_k, self.kv_dim).astype(np.float16)
            v_sdpa = v_cache.transpose(1, 0, 2).reshape(
                1, S_k, self.kv_dim).astype(np.float16)

            sdpa.write_input("q", q_sdpa)
            sdpa.write_input("k", k_sdpa)
            sdpa.write_input("v", v_sdpa)
            sdpa.execute()
            attn_out = sdpa.read_output("out").reshape(
                1, self.q_dim).astype(np.float32)
            attn_out_fp16 = attn_out.astype(np.float16)
        else:
            attn_out = _cpu_gqa_attention(
                q, k_cache, v_cache, self.n_kv_heads)  # [1, q_dim] FP32
            attn_out_fp16 = attn_out.astype(np.float16)

        # ── Step 7: NPU Graph B: O proj [1, q_dim] -> [1, hidden] ──
        self.o_model.restore_weight_region(self._o_snaps[layer_idx])
        o_result = self.o_model(attn_out=attn_out_fp16)
        o = o_result["o"]

        # ── Step 8: CPU residual + RMSNorm2 ──
        res2 = (o.astype(np.float32) + x.astype(np.float32)).astype(np.float16)
        h2 = _cpu_rmsnorm(res2, self.norm2_weights[layer_idx], eps=eps)

        # ── Step 9a: NPU Graph C1: gate/up matmuls (N-tiled, swap weights) ──
        self.gateup_model.restore_weight_region(self._gateup_snaps[layer_idx])
        gu = self.gateup_model(h2=h2)
        gate = np.concatenate([gu["gate_lo"], gu["gate_hi"]], axis=-1)
        up = np.concatenate([gu["up_lo"], gu["up_hi"]], axis=-1)

        # ── Step 9b: CPU SiLU + Mul (mlp_dim=9728 exceeds NPU elementwise limit) ──
        h_mlp = _cpu_silu_mul(gate, up)

        # ── Step 9c: NPU Graph C2: down + residual (swap weights) ──
        self.down_model.restore_weight_region(self._down_snaps[layer_idx])
        result = self.down_model(h_mlp=h_mlp, res2=res2)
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
        if self.sdpa_cache is not None:
            self.sdpa_cache.close()
        self.qkv_model.close()
        self.o_model.close()
        self.gateup_model.close()
        self.down_model.close()
        self._device.close()


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Qwen3-4B-Instruct NPU Inference")
    parser.add_argument("--prompt",
                        default="Explain what a transformer is in three sentences.")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--model-dir", default=MODEL_DIR)
    parser.add_argument("--attention", choices=["cpu", "npu"], default="cpu",
                        help="Attention backend: cpu (default) or npu (SDPA on NPU)")
    args = parser.parse_args()

    # Format prompt with chat template
    from pathlib import Path
    from npu.runtime.qwen3_cli import qwen_chat_prompt
    chat_prompt = qwen_chat_prompt(args.prompt)

    use_npu_sdpa = args.attention == "npu"
    attn_label = "NPU SDPA" if use_npu_sdpa else "CPU"

    print("=" * 60)
    print("  Qwen3-4B-Instruct — NPU End-to-End Inference")
    print("=" * 60)
    print(f"  Prompt: {args.prompt}")
    print(f"  Attention: {attn_label}")
    print()

    print("[1/2] Loading model...")
    t0 = time.perf_counter()
    model = Qwen3NPU(model_dir=args.model_dir, use_npu_sdpa=use_npu_sdpa)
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
