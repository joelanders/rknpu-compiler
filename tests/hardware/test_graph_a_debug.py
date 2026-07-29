#!/usr/bin/env python3
"""Debug Graph A (RMSNorm → QKV) in isolation."""
import os, sys
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests/hardware"))

import pytest

# STALE SCRIPT — kept for its reference computation, but it cannot run.
# run_smolvlm2_npu no longer exports build_attn_input_graph; the nearest
# current builder, build_qkv_graph(hidden), has *different* semantics (it
# expects an already-normalised input because RMSNorm moved to the CPU), so
# this cannot be ported by renaming.  Skipping loudly at module level rather
# than letting the ImportError abort collection of the whole hardware suite,
# and rather than letting the module body drive the NPU at import time.
# See AUDIT-2026-07-29-BUGS.md A7 / A12.
pytest.skip(
    "STALE: tests/hardware/test_graph_a_debug.py targets the removed "
    "run_smolvlm2_npu.build_attn_input_graph API (RMSNorm+QKV in one graph). "
    "Port it to build_qkv_graph or delete it -- see AUDIT-2026-07-29-BUGS.md A7.",
    allow_module_level=True)

from conftest import cpu_rmsnorm
from run_smolvlm2_npu import build_attn_input_graph, _cpu_rmsnorm

from npu.runtime.compiled import CompiledModel


H = 2048
np.random.seed(42)
x = np.random.randn(1, H).astype(np.float16)
rms_w = np.random.randn(H).astype(np.float16) * 0.1 + 1.0
W_q = np.random.randn(H, H).astype(np.float16) * 0.02
W_k = np.random.randn(H, H).astype(np.float16) * 0.02
W_v = np.random.randn(H, H).astype(np.float16) * 0.02

# CPU reference
h_ref = cpu_rmsnorm(x, rms_w)
q_ref = (h_ref.astype(np.float16).astype(np.float32) @ W_q.astype(np.float32))
k_ref = (h_ref.astype(np.float16).astype(np.float32) @ W_k.astype(np.float32))
v_ref = (h_ref.astype(np.float16).astype(np.float32) @ W_v.astype(np.float32))

print(f"CPU h  range: [{h_ref.min():.4f}, {h_ref.max():.4f}]")
print(f"CPU q  range: [{q_ref.min():.4f}, {q_ref.max():.4f}]")
print(f"CPU k  range: [{k_ref.min():.4f}, {k_ref.max():.4f}]")
print(f"CPU v  range: [{v_ref.min():.4f}, {v_ref.max():.4f}]")

# Build and compile Graph A
g = build_attn_input_graph(H)
model = CompiledModel(g, weights={
    'rms_w': rms_w, 'W_q': W_q, 'W_k': W_k, 'W_v': W_v,
}, core_mask=0x7, trace=True)

print(f"\nsubmit_core_mask=0x{model._submit_core_mask:x}")
print(f"activation_names: {model._activation_names}")
print(f"output_names: {model._output_names}")
print(f"weight_names: {model._weight_names}")

# Check scatter/gather metadata
for name, meta in model._scatter_meta.items():
    print(f"scatter[{name}]: {meta}")
for name, meta in model._gather_meta.items():
    print(f"gather[{name}]: {meta}")

# Run
result = model(x=x)
q = result.get("q")
k = result.get("k")
v = result.get("v")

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
