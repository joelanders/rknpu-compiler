#!/usr/bin/env python3
"""Tests for LLM CLI helpers."""

import numpy as np
import pytest

from npu.runtime.llm_cli import parse_token_ids


def test_parse_tokens_csv_to_batch1():
    out = parse_token_ids("1, 2,3")
    assert out.shape == (1, 3)
    np.testing.assert_array_equal(out, np.array([[1, 2, 3]], dtype=np.int64))


def test_parse_tokens_json_2d():
    out = parse_token_ids("[[4,5,6],[7,8,9]]")
    assert out.shape == (2, 3)
    np.testing.assert_array_equal(out, np.array([[4, 5, 6], [7, 8, 9]], dtype=np.int64))


@pytest.mark.parametrize("bad", ["", "[]", "[[]]"])
def test_parse_tokens_invalid(bad):
    with pytest.raises(ValueError):
        parse_token_ids(bad)
