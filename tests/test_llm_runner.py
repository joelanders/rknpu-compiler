#!/usr/bin/env python3
"""Tests for runtime LLM decode helpers."""

import numpy as np

from npu.runtime.llm import LLMIO, LLMRunner


class _StubModel:
    def __init__(self):
        self._activation_names = ["input_ids", "past_key", "past_value", "position_ids"]
        self._output_names = ["logits", "present_key", "present_value"]
        self.calls = []
        self.step_id = 0

    def __call__(self, **inputs):
        self.calls.append(inputs)
        tokens = np.asarray(inputs["input_ids"], dtype=np.int64)
        bsz, seqlen = tokens.shape
        vocab = 8

        logits = np.full((bsz, seqlen, vocab), -10.0, dtype=np.float32)
        next_id = (self.step_id + 1) % vocab
        logits[:, -1, next_id] = 10.0

        new_k = np.full((bsz, 2, seqlen, 4), self.step_id + 1, dtype=np.float32)
        new_v = np.full((bsz, 2, seqlen, 4), self.step_id + 1, dtype=np.float32)

        past_k = inputs.get("past_key")
        past_v = inputs.get("past_value")
        if past_k is not None and past_v is not None:
            present_k = np.concatenate([past_k, new_k], axis=2)
            present_v = np.concatenate([past_v, new_v], axis=2)
        else:
            present_k = new_k
            present_v = new_v

        self.step_id += 1
        return {
            "logits": logits,
            "present_key": present_k,
            "present_value": present_v,
        }


def test_infer_io_and_past_present_mapping():
    model = _StubModel()
    io = LLMRunner.infer_io(model)

    assert io.token_input == "input_ids"
    assert io.logits_output == "logits"
    assert io.position_input == "position_ids"
    assert io.past_to_present == {
        "past_key": "present_key",
        "past_value": "present_value",
    }


def test_prefill_then_step_carries_kv_state():
    model = _StubModel()
    io = LLMIO(
        token_input="input_ids",
        logits_output="logits",
        past_to_present={"past_key": "present_key", "past_value": "present_value"},
        position_input="position_ids",
    )
    runner = LLMRunner(model, io)

    prompt = np.array([[10, 11, 12]], dtype=np.int64)
    out0 = runner.prefill(input_ids=prompt, position_ids=np.array([[0, 1, 2]], dtype=np.int64))
    assert out0["present_key"].shape == (1, 2, 3, 4)
    assert out0["present_value"].shape == (1, 2, 3, 4)

    step = runner.step(np.array([[13]], dtype=np.int64), position_ids=np.array([[3]], dtype=np.int64))
    assert step.next_token.shape == (1,)

    # Verify past tensors were fed into second call.
    assert "past_key" in model.calls[1]
    assert "past_value" in model.calls[1]
    assert model.calls[1]["past_key"].shape == (1, 2, 3, 4)

    # Verify cached present tensors grew by one token.
    assert runner.past["past_key"].shape == (1, 2, 4, 4)
    assert runner.past["past_value"].shape == (1, 2, 4, 4)


def test_generate_stops_on_eos_with_greedy():
    model = _StubModel()
    io = LLMIO(
        token_input="input_ids",
        logits_output="logits",
        past_to_present={"past_key": "present_key", "past_value": "present_value"},
    )
    runner = LLMRunner(model, io)

    prompt = np.array([[1, 2]], dtype=np.int64)
    # Stub predicts ids 1,2,3,... per step; stop at eos=3.
    generated = runner.generate(prompt, max_new_tokens=10, eos_token_id=3)

    assert generated.shape == (1, 2)
    assert generated[0, 0] == 2
    assert generated[0, 1] == 3


def test_generate_stops_on_any_eos_id_list():
    model = _StubModel()
    io = LLMIO(
        token_input="input_ids",
        logits_output="logits",
        past_to_present={"past_key": "present_key", "past_value": "present_value"},
    )
    runner = LLMRunner(model, io)

    prompt = np.array([[1, 2]], dtype=np.int64)
    generated = runner.generate(prompt, max_new_tokens=10, eos_token_id=[999, 3])

    assert generated.shape == (1, 2)
    assert generated[0, 1] == 3
