#!/usr/bin/env python3
"""Debug Graph A (RMSNorm → QKV) in isolation."""
import os, sys
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

sys.path.insert(0, os.path.join(ROOT, "tests/hardware"))
from run_smolvlm2_npu import build_decoder_layer_graph, _cpu_rmsnorm

from npu.runtime.compiled import CompiledModel


def cpu_rmsnorm_ref(x, w, eps=1e-5):
    x32 = x.astype(np.float32)
    w32 = w.astype(np.float32)
    rms = np.sqrt((x32 ** 2).mean(axis=-1, keepdims=True) + eps)
    return (x32 / rms * w32).astype(np.float32)


H = 2048
np.random.seed(42)
x = np.random.randn(1, H).astype(np.float16)
rms_w = np.random.randn(H).astype(np.float16) * 0.1 + 1.0
W_q = np.random.randn(H, H).astype(np.float16) * 0.02
W_k = np.random.randn(H, H).astype(np.float16) * 0.02
W_v = np.random.randn(H, H).astype(np.float16) * 0.02

# CPU reference
h_ref = cpu_rmsnorm_ref(x, rms_w)
q_ref = (h_ref.astype(np.float16).astype(np.float32) @ W_q.astype(np.float32))
k_ref = (h_ref.astype(np.float16).astype(np.float32) @ W_k.astype(np.float32))
v_ref = (h_ref.astype(np.float16).astype(np.float32) @ W_v.astype(np.float32))

print(f"CPU h  range: [{h_ref.min():.4f}, {h_ref.max():.4f}]")
print(f"CPU q  range: [{q_ref.min():.4f}, {q_ref.max():.4f}]")
print(f"CPU k  range: [{k_ref.min():.4f}, {k_ref.max():.4f}]")
print(f"CPU v  range: [{v_ref.min():.4f}, {v_ref.max():.4f}]")

# Build and compile full decoder layer graph (we only test QKV part via 1st execute)
MLP_DIM = 8192
g = build_decoder_layer_graph(H, MLP_DIM)
# Need all weights for the full graph — use random for non-QKV weights
W_o = np.random.randn(H, H).astype(np.float16) * 0.02
rms2_w = np.random.randn(H).astype(np.float16) * 0.1 + 1.0
W_gate = np.random.randn(H, MLP_DIM).astype(np.float16) * 0.02
W_up = np.random.randn(H, MLP_DIM).astype(np.float16) * 0.02
W_down = np.random.randn(MLP_DIM, H).astype(np.float16) * 0.02
model = CompiledModel(g, weights={
    'rms1_w': rms_w, 'W_q': W_q, 'W_k': W_k, 'W_v': W_v,
    'W_o': W_o, 'rms2_w': rms2_w,
    'W_gate': W_gate, 'W_up': W_up, 'W_down': W_down,
}, core_mask=0x7, trace=True)

print(f"\nactivation_names: {model._activation_names}")
print(f"output_names: {model._output_names}")
print(f"weight_names: {model._weight_names}")

# Check scatter/gather metadata
for name, meta in model._scatter_meta.items():
    print(f"scatter[{name}]: {meta}")
for name, meta in model._gather_meta.items():
    print(f"gather[{name}]: {meta}")

# Run (1st execute: x valid → QKV correct)
model.write_input("x", x)
model.write_input("h_attn", np.zeros((1, H), dtype=np.float16))
model.execute()
q = model.read_output("q")
k = model.read_output("k")
v = model.read_output("v")

print(f"\nNPU q: nonzero={np.count_nonzero(q)}/{q.size}, "
      f"range=[{q.min():.4f}, {q.max():.4f}]")
print(f"NPU k: nonzero={np.count_nonzero(k)}/{k.size}, "
      f"range=[{k.min():.4f}, {k.max():.4f}]")
print(f"NPU v: nonzero={np.count_nonzero(v)}/{v.size}, "
      f"range=[{v.min():.4f}, {v.max():.4f}]")

# Check for NaN/Inf
for name, arr in [("q", q), ("k", k), ("v", v)]:
    has_nan = np.any(np.isnan(arr))
    has_inf = np.any(np.isinf(arr))
    if has_nan or has_inf:
        print(f"  WARNING: {name} has nan={has_nan} inf={has_inf}")

# Error analysis
for name, npu, ref in [("q", q, q_ref), ("k", k, k_ref), ("v", v, v_ref)]:
    abs_err = np.abs(npu.astype(np.float32) - ref)
    print(f"  {name} max_err={abs_err.max():.4f}, mean_err={abs_err.mean():.4f}")

model.close()
