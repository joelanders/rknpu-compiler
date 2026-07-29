#!/usr/bin/env python3
"""CPU-only reference for first few layers to check if blowup is inherent."""
import os, sys, json
import numpy as np

if "pytest" in sys.modules:  # pragma: no cover - collection guard
    # This module does model loading and NPU work at import time, so pytest
    # would run it during *collection*.  Skip loudly instead of silently
    # driving the hardware.  Run it directly:
    #     python tests/hardware/test_cpu_reference.py
    import pytest
    pytest.skip(
        "tests/hardware/test_cpu_reference.py is a debug script: it executes "
        "at import time and needs the SmolVLM2-2.2B checkout. Run it "
        "directly, not under pytest.",
        allow_module_level=True)

from conftest import cpu_rmsnorm, cpu_silu
from npu.utils.safetensors import load_safetensors_tensor

MODEL_DIR = os.path.expanduser("~/code/SmolVLM2-2.2B-Instruct")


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
    h = cpu_rmsnorm(x, norm1_w)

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
