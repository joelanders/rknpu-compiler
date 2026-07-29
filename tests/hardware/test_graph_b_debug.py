#!/usr/bin/env python3
"""Debug Graph B (O → SkipRMS → MLP → residual) in isolation."""
import os, sys
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests/hardware"))

import pytest

# STALE SCRIPT — see the note in test_graph_a_debug.py.  build_mlp_block_graph
# was replaced by build_mlp_graph(hidden, mlp_dim), which no longer contains
# the O-projection or the SkipRMSNorm this script feeds it.
pytest.skip(
    "STALE: tests/hardware/test_graph_b_debug.py targets the removed "
    "run_smolvlm2_npu.build_mlp_block_graph API (O-proj + SkipRMS + MLP). "
    "Port it to build_mlp_graph or delete it -- see AUDIT-2026-07-29-BUGS.md A7.",
    allow_module_level=True)

from conftest import cpu_rmsnorm, cpu_silu
from run_smolvlm2_npu import build_mlp_block_graph

from npu.runtime.compiled import CompiledModel


H = 2048
MLP = 8192
np.random.seed(42)

# Realistic-scale inputs
attn_out = np.random.randn(1, H).astype(np.float16) * 0.3
residual = np.random.randn(1, H).astype(np.float16) * 0.3
rms2_w = np.random.randn(H).astype(np.float16) * 0.1 + 1.0
W_o = np.random.randn(H, H).astype(np.float16) * 0.02
W_gate = np.random.randn(H, MLP).astype(np.float16) * 0.02
W_up = np.random.randn(H, MLP).astype(np.float16) * 0.02
W_down = np.random.randn(MLP, H).astype(np.float16) * 0.02

# CPU reference
o_ref = attn_out.astype(np.float32) @ W_o.astype(np.float32)
res2_ref = o_ref + residual.astype(np.float32)
h2_ref = cpu_rmsnorm(res2_ref.astype(np.float16), rms2_w)
gate_ref = h2_ref.astype(np.float16).astype(np.float32) @ W_gate.astype(np.float32)
up_ref = h2_ref.astype(np.float16).astype(np.float32) @ W_up.astype(np.float32)
silu_gate_ref = cpu_silu(gate_ref)
h_mlp_ref = silu_gate_ref * up_ref
down_ref = h_mlp_ref.astype(np.float16).astype(np.float32) @ W_down.astype(np.float32)
x_out_ref = down_ref + res2_ref

print(f"CPU o:     absmax={np.abs(o_ref).max():.4f}")
print(f"CPU res2:  absmax={np.abs(res2_ref).max():.4f}")
print(f"CPU h2:    absmax={np.abs(h2_ref).max():.4f}")
print(f"CPU gate:  absmax={np.abs(gate_ref).max():.4f}")
print(f"CPU up:    absmax={np.abs(up_ref).max():.4f}")
print(f"CPU silu*up: absmax={np.abs(h_mlp_ref).max():.4f}")
print(f"CPU down:  absmax={np.abs(down_ref).max():.4f}")
print(f"CPU x_out: absmax={np.abs(x_out_ref).max():.4f}")

# NPU
g = build_mlp_block_graph(H, MLP)
model = CompiledModel(g, weights={
    'rms2_w': rms2_w, 'W_o': W_o, 'W_gate': W_gate, 'W_up': W_up, 'W_down': W_down,
}, core_mask=0x7)

print(f"\nNPU submit_core_mask=0x{model._submit_core_mask:x}")
print(f"  activation_names: {model._activation_names}")

result = model(attn_out=attn_out, residual=residual)
x_out = result["x_out"]

print(f"\nNPU x_out: absmax={np.abs(x_out).max():.4f}")
abs_err = np.abs(x_out.astype(np.float32) - x_out_ref.astype(np.float32))
print(f"  max_err={abs_err.max():.4f}, mean_err={abs_err.mean():.4f}")
print(f"  nan={np.any(np.isnan(x_out))}, inf={np.any(np.isinf(x_out))}")

# Check residual output if available
if "res2" in result:
    res2 = result["res2"]
    res2_err = np.abs(res2.astype(np.float32) - res2_ref.astype(np.float32))
    print(f"  res2 max_err={res2_err.max():.4f}")

model.close()
print("\nDone.")
