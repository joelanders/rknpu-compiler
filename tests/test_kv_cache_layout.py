#!/usr/bin/env python3
"""Unit tests for KV cache layout helpers."""

import pytest

from npu.runtime.compiled import _compute_kv_arena_layout


def test_kv_layout_disabled():
    meta = _compute_kv_arena_layout(0, 0)
    assert meta['enabled'] is False
    assert meta['arena_size_bytes'] == 0
    assert meta['slot_size_bytes'] == 0
    assert meta['num_slots'] == 0


def test_kv_layout_basic_alignment():
    meta = _compute_kv_arena_layout(1000, 3, alignment=16)
    assert meta['enabled'] is True
    assert meta['slot_size_bytes'] == 1008
    assert meta['num_slots'] == 3
    assert meta['arena_size_bytes'] == 3024


def test_kv_layout_default_one_slot():
    meta = _compute_kv_arena_layout(512, 0)
    assert meta['enabled'] is True
    assert meta['num_slots'] == 1
    assert meta['slot_size_bytes'] == 512
    assert meta['arena_size_bytes'] == 512


@pytest.mark.parametrize("bytes_,slots", [(-1, 1), (1, -2)])
def test_kv_layout_invalid(bytes_, slots):
    with pytest.raises(ValueError):
        _compute_kv_arena_layout(bytes_, slots)
