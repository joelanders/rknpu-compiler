#!/usr/bin/env python3
"""Tests for Qwen3 MLP ONNX exporter helpers."""

import numpy as np
import onnx
import pytest

import pytest

# The `tools/` package this module tests does not exist anywhere in the tree,
# tracked or untracked: tools/export_qwen3_mlp_onnx.py was never committed.
# Left as an explicit, reported skip rather than an ImportError that aborts
# collection of the entire suite, and rather than a silent importorskip that
# would hide the fact that the Qwen3 export path has no home in this repo.
# Decide deliberately: restore the exporter, or delete this file.
# See AUDIT-2026-07-29-BUGS.md A6.
pytest.skip(
    "MISSING SOURCE: tools/export_qwen3_mlp_onnx.py does not exist in this "
    "repository, so these tests cannot run. Restore the exporter or delete "
    "this file -- see AUDIT-2026-07-29-BUGS.md A6.",
    allow_module_level=True)

from tools.export_qwen3_mlp_onnx import parse_layers, build_mlp_onnx


def test_parse_layers_ok():
    assert parse_layers('0,1,2') == [0, 1, 2]
    assert parse_layers(' 3 ') == [3]


def test_parse_layers_empty():
    with pytest.raises(ValueError):
        parse_layers(' , , ')


def test_build_mlp_onnx_smoke():
    hidden = 8
    inter = 16
    w = {
        'rms_weight': np.ones((hidden,), dtype=np.float16),
        'gate_w_t': np.ones((hidden, inter), dtype=np.float16),
        'up_w_t': np.ones((hidden, inter), dtype=np.float16),
        'down_w_t': np.ones((inter, hidden), dtype=np.float16),
    }
    m = build_mlp_onnx(w, eps=1e-6, with_residual=True, model_name='smoke', opset=13)

    onnx.checker.check_model(m)
    node_types = [n.op_type for n in m.graph.node]
    assert node_types.count('MatMul') == 3
    assert 'Sigmoid' in node_types
    assert node_types[-1] == 'Add'
