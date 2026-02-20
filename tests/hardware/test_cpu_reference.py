#!/usr/bin/env python3
"""CPU-only reference for first few layers to check if blowup is inherent."""
import os, sys, json, struct
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

MODEL_DIR = os.path.expanduser("~/code/SmolVLM2-2.2B-Instruct")


def load_safetensors_tensor(path, name):
    with open(path, 'rb') as f:
        header_size = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(header_size))
        data_offset = 8 + header_size
        info = header[name]
        dtype_str, shape = info['dtype'], info['shape']
        start, end = info['data_offsets']
        f.seek(data_offset + start)
        raw = f.read(end - start)
        if dtype_str == 'BF16':
            bf16 = np.frombuffer(raw, dtype=np.uint16)
            return (bf16.astype(np.uint32) << 16).view(np.float32).reshape(shape)
        dtype_map = {'F16': np.float16, 'F32': np.float32}
        return np.frombuffer(raw, dtype=dtype_map[dtype_str]).reshape(shape)


def cpu_rmsnorm(x_fp16, w_fp16, eps=1e-5):
    x = x_fp16.astype(np.float32)
    w = w_fp16.astype(np.float32)
    var = np.mean(x ** 2, axis=-1, keepdims=True)
    return ((x / np.sqrt(var + eps)) * w).astype(np.float16)


def cpu_silu(x):
    return x / (1.0 + np.exp(-x))


# Load index
index_path = os.path.join(MODEL_DIR, "model.safetensors.index.json")
with open(index_path) as f:
    index = json.load(f)
weight_map = {n: os.path.join(MODEL_DIR, f) for n, f in index['weight_map'].items()}

# Embedding
embed_weight = load_safetensors_tensor(
    weight_map["model.text_model.embed_tokens.weight"],
    "model.text_model.embed_tokens.weight").astype(np.float16)

# Simple tokenization: use tokenizers
from tokenizers import Tokenizer
tokenizer = Tokenizer.from_file(os.path.join(MODEL_DIR, "tokenizer.json"))
enc = tokenizer.encode("Hello! What is 2 + 2?")
input_ids = enc.ids
print(f"Input: {len(input_ids)} tokens: {input_ids[:5]}...")

# Process token 0 through first 10 layers
token_id = input_ids[0]
x = embed_weight[token_id:token_id+1].copy()  # [1, 2048]
print(f"embed: absmax={np.abs(x).max():.4f}")

for i in range(10):
    prefix = f"model.text_model.layers.{i}"

    # Load layer weights
    norm1_w = load_safetensors_tensor(weight_map[f"{prefix}.input_layernorm.weight"],
                                       f"{prefix}.input_layernorm.weight").astype(np.float16)
    norm2_w = load_safetensors_tensor(weight_map[f"{prefix}.post_attention_layernorm.weight"],
                                       f"{prefix}.post_attention_layernorm.weight").astype(np.float16)
    q_proj = load_safetensors_tensor(weight_map[f"{prefix}.self_attn.q_proj.weight"],
                                      f"{prefix}.self_attn.q_proj.weight").astype(np.float16)
    k_proj = load_safetensors_tensor(weight_map[f"{prefix}.self_attn.k_proj.weight"],
                                      f"{prefix}.self_attn.k_proj.weight").astype(np.float16)
    v_proj = load_safetensors_tensor(weight_map[f"{prefix}.self_attn.v_proj.weight"],
                                      f"{prefix}.self_attn.v_proj.weight").astype(np.float16)
    o_proj = load_safetensors_tensor(weight_map[f"{prefix}.self_attn.o_proj.weight"],
                                      f"{prefix}.self_attn.o_proj.weight").astype(np.float16)
    gate = load_safetensors_tensor(weight_map[f"{prefix}.mlp.gate_proj.weight"],
                                    f"{prefix}.mlp.gate_proj.weight").astype(np.float16)
    up = load_safetensors_tensor(weight_map[f"{prefix}.mlp.up_proj.weight"],
                                  f"{prefix}.mlp.up_proj.weight").astype(np.float16)
    down = load_safetensors_tensor(weight_map[f"{prefix}.mlp.down_proj.weight"],
                                    f"{prefix}.mlp.down_proj.weight").astype(np.float16)

    # Forward pass (all FP32 except where noted)
    # 1. RMSNorm
    h = cpu_rmsnorm(x, norm1_w)  # returns FP16

    # 2. QKV (simplified: no RoPE, no attention, just v passthrough for single token)
    h32 = h.astype(np.float32)
    v_out = h32 @ v_proj.astype(np.float32).T  # [1, 2048]
    attn_out = v_out.astype(np.float16)  # simplified: attention = v for single token

    # 3. O projection
    o = attn_out.astype(np.float32) @ o_proj.astype(np.float32).T

    # 4. Residual + RMSNorm2
    res2 = o + x.astype(np.float32)
    h2 = cpu_rmsnorm(res2.astype(np.float16), norm2_w)

    # 5. MLP
    h2_32 = h2.astype(np.float32)
    gate_out = h2_32 @ gate.astype(np.float32).T
    up_out = h2_32 @ up.astype(np.float32).T
    mlp_out = cpu_silu(gate_out) * up_out
    down_out = mlp_out.astype(np.float16).astype(np.float32) @ down.astype(np.float32).T

    # 6. Final residual
    x_out = (down_out + res2).astype(np.float16)
    print(f"L{i} CPU: x_in absmax={np.abs(x).max():.2f}, x_out absmax={np.abs(x_out).max():.2f}")

    x = x_out
