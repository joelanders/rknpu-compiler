#!/usr/bin/env python3
"""Tests for Qwen3 CLI helpers."""

import json

from npu.runtime.qwen3_cli import qwen_chat_prompt, load_qwen_eos_ids


def test_qwen_chat_prompt_format():
    p = qwen_chat_prompt("hello", system_prompt="sys")
    assert p.startswith("<|im_start|>system\nsys<|im_end|>\n")
    assert "<|im_start|>user\nhello<|im_end|>\n" in p
    assert p.endswith("<|im_start|>assistant\n")


def test_qwen_eos_ids_prefers_generation_config(tmp_path):
    (tmp_path / 'generation_config.json').write_text(json.dumps({'eos_token_id': [10, 11]}))
    (tmp_path / 'config.json').write_text(json.dumps({'eos_token_id': 12}))
    assert load_qwen_eos_ids(tmp_path) == [10, 11]


def test_qwen_eos_ids_fallback_config(tmp_path):
    (tmp_path / 'config.json').write_text(json.dumps({'eos_token_id': 12}))
    assert load_qwen_eos_ids(tmp_path) == [12]
