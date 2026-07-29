#!/usr/bin/env python3
"""Tests for Qwen3 attention ONNX exporter helpers."""

import numpy as np
import onnx

import pytest

# The `tools/` package this module tests does not exist anywhere in the tree,
# tracked or untracked: tools/export_qwen3_attn_onnx.py was never committed.
# Left as an explicit, reported skip rather than an ImportError that aborts
# collection of the entire suite, and rather than a silent importorskip that
# would hide the fact that the Qwen3 export path has no home in this repo.
# Decide deliberately: restore the exporter, or delete this file.
# See AUDIT-2026-07-29-BUGS.md A6.
pytest.skip(
    "MISSING SOURCE: tools/export_qwen3_attn_onnx.py does not exist in this "
    "repository, so these tests cannot run. Restore the exporter or delete "
    "this file -- see AUDIT-2026-07-29-BUGS.md A6.",
    allow_module_level=True)

from tools.export_qwen3_attn_onnx import parse_layers, build_attn_onnx


def test_parse_layers_ok_attn():
    assert parse_layers('0,1') == [0, 1]


def test_build_attn_onnx_smoke():
    hidden = 8
    num_heads = 2
    kv_heads = 1
    head_dim = 4
    w = {
        'q_w_t': np.ones((hidden, hidden), dtype=np.float16),
        'k_w_t': np.ones((hidden, kv_heads * head_dim), dtype=np.float16),
        'v_w_t': np.ones((hidden, kv_heads * head_dim), dtype=np.float16),
        'o_w_t': np.ones((hidden, hidden), dtype=np.float16),
    }

    m = build_attn_onnx(
        w,
        hidden=hidden,
        num_heads=num_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        scale=0.5,
        model_name='attn_smoke',
        opset=13,
    )

    onnx.checker.check_model(m)
    node_types = [n.op_type for n in m.graph.node]
    assert node_types.count('MatMul') == 4
    assert 'GroupQueryAttention' in node_types
    assert [o.name for o in m.graph.output] == ['output', 'present_key', 'present_value']
