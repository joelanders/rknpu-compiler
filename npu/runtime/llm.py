# SPDX-License-Identifier: GPL-3.0-or-later
"""LLM decode helpers built on top of CompiledModel.

This module provides a small orchestration layer for token-by-token decoding:
- prefill(prompt)
- decode step with past/present KV carry
- simple generation loop (greedy or sampled)

It is intentionally runtime-agnostic and only requires a callable model that
accepts named numpy inputs and returns a dict[str, np.ndarray].
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class LLMIO:
    """Names for model IO used during autoregressive decoding."""

    token_input: str
    logits_output: str
    past_to_present: dict[str, str] = field(default_factory=dict)
    position_input: str | None = None
    attention_mask_input: str | None = None


@dataclass
class DecodeResult:
    """Result from one decode step."""

    outputs: dict[str, np.ndarray]
    next_token: np.ndarray


class LLMRunner:
    """Small decode runner over a compiled model-like callable.

    The wrapped model must support calls like:
        outputs = model(**named_inputs)
    and return a dict mapping output tensor names to np.ndarray.
    """

    def __init__(
        self,
        model: Any,
        io: LLMIO,
        *,
        rng: np.random.Generator | None = None,
    ):
        self.model = model
        self.io = io
        self.rng = rng or np.random.default_rng(0)
        self._past: dict[str, np.ndarray] = {}
        self._decoded_tokens = 0

    @staticmethod
    def infer_io(model: Any, token_input: str | None = None, logits_output: str | None = None) -> LLMIO:
        """Infer LLM IO names and past/present mapping from model metadata."""
        activation_names = list(getattr(model, '_activation_names', []) or [])
        output_names = list(getattr(model, '_output_names', []) or [])

        if not activation_names:
            raise ValueError("Could not infer inputs: model has no _activation_names")
        if not output_names:
            raise ValueError("Could not infer outputs: model has no _output_names")

        if token_input is None:
            token_input = _pick_name(
                activation_names,
                ('input_ids', 'token_ids', 'tokens', 'token', 'input'),
                default=activation_names[0],
            )
        if logits_output is None:
            logits_output = _pick_name(
                output_names,
                ('logits', 'lm_head', 'output', 'out'),
                default=output_names[0],
            )

        past_to_present: dict[str, str] = {}
        for past_name in activation_names:
            present_name = _past_to_present_name(past_name)
            if present_name in output_names:
                past_to_present[past_name] = present_name

        position_input = _pick_name(activation_names, ('position_ids', 'positions', 'pos'), default=None)
        attention_mask_input = _pick_name(activation_names, ('attention_mask', 'attn_mask', 'mask'), default=None)

        return LLMIO(
            token_input=token_input,
            logits_output=logits_output,
            past_to_present=past_to_present,
            position_input=position_input,
            attention_mask_input=attention_mask_input,
        )

    @property
    def past(self) -> dict[str, np.ndarray]:
        return dict(self._past)

    @property
    def decoded_tokens(self) -> int:
        return self._decoded_tokens

    def reset(self, past: dict[str, np.ndarray] | None = None) -> None:
        self._past = {k: np.array(v, copy=True) for k, v in (past or {}).items()}
        self._decoded_tokens = 0

    def prefill(self, **inputs) -> dict[str, np.ndarray]:
        """Run prompt prefill and initialize KV state from present outputs."""
        outputs = self.model(**inputs)
        self._update_past(outputs)

        prompt_tokens = inputs.get(self.io.token_input)
        if prompt_tokens is not None:
            arr = np.asarray(prompt_tokens)
            if arr.ndim >= 2:
                self._decoded_tokens += int(arr.shape[1])
            elif arr.ndim == 1:
                self._decoded_tokens += int(arr.shape[0])

        return outputs

    def step(
        self,
        token_ids: np.ndarray,
        *,
        position_ids: np.ndarray | None = None,
        attention_mask: np.ndarray | None = None,
        extra_inputs: dict[str, np.ndarray] | None = None,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
    ) -> DecodeResult:
        """Run one decode step and sample/choose next token."""
        feed: dict[str, np.ndarray] = {}
        feed[self.io.token_input] = np.asarray(token_ids)

        if self.io.position_input is not None:
            feed[self.io.position_input] = (
                np.asarray(position_ids)
                if position_ids is not None
                else _default_position_ids(token_ids, self._decoded_tokens)
            )

        if self.io.attention_mask_input is not None and attention_mask is not None:
            feed[self.io.attention_mask_input] = np.asarray(attention_mask)

        for past_name in self.io.past_to_present:
            if past_name in self._past:
                feed[past_name] = self._past[past_name]

        if extra_inputs:
            feed.update(extra_inputs)

        outputs = self.model(**feed)
        self._update_past(outputs)

        logits = _extract_last_logits(outputs, self.io.logits_output)
        next_token = _sample_next_token(
            logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            rng=self.rng,
        )

        token_arr = np.asarray(token_ids)
        if token_arr.ndim >= 2:
            self._decoded_tokens += int(token_arr.shape[1])
        elif token_arr.ndim == 1:
            self._decoded_tokens += int(token_arr.shape[0])
        else:
            self._decoded_tokens += 1

        return DecodeResult(outputs=outputs, next_token=next_token)

    def generate(
        self,
        prompt_tokens: np.ndarray,
        *,
        max_new_tokens: int,
        eos_token_id: int | list[int] | tuple[int, ...] | set[int] | None = None,
        extra_inputs: dict[str, np.ndarray] | None = None,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
    ) -> np.ndarray:
        """Generate tokens using prefill + iterative decode."""
        prompt_tokens = np.asarray(prompt_tokens)
        self.prefill(**{self.io.token_input: prompt_tokens, **(extra_inputs or {})})

        batch = prompt_tokens.shape[0] if prompt_tokens.ndim >= 2 else 1
        cur = _last_token_from_prompt(prompt_tokens)
        generated = []
        eos_ids = _normalize_eos_ids(eos_token_id)

        for _ in range(max_new_tokens):
            step_out = self.step(
                cur,
                extra_inputs=extra_inputs,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )
            cur = step_out.next_token.reshape(batch, 1)
            generated.append(cur)
            if eos_ids and np.all(np.isin(cur, list(eos_ids))):
                break

        if not generated:
            return np.zeros((batch, 0), dtype=np.int64)
        return np.concatenate(generated, axis=1).astype(np.int64, copy=False)

    def _update_past(self, outputs: dict[str, np.ndarray]) -> None:
        for past_name, present_name in self.io.past_to_present.items():
            if present_name in outputs:
                self._past[past_name] = np.asarray(outputs[present_name])


def _pick_name(names: list[str], preferred: tuple[str, ...], default: str | None) -> str | None:
    names_l = [n.lower() for n in names]
    for pref in preferred:
        pref_l = pref.lower()
        for i, n in enumerate(names_l):
            if n == pref_l or pref_l in n:
                return names[i]
    return default


def _past_to_present_name(past_name: str) -> str:
    replacements = (
        ('past_key_values', 'present_key_values'),
        ('past_key', 'present_key'),
        ('past_value', 'present_value'),
        ('past', 'present'),
        ('key_cache', 'present_key'),
        ('value_cache', 'present_value'),
    )
    for src, dst in replacements:
        if src in past_name:
            return past_name.replace(src, dst)
    return past_name


def _default_position_ids(token_ids: np.ndarray, decoded_tokens: int) -> np.ndarray:
    arr = np.asarray(token_ids)
    if arr.ndim == 2:
        b, s = arr.shape
        base = np.arange(decoded_tokens, decoded_tokens + s, dtype=np.int64)
        return np.broadcast_to(base[None, :], (b, s)).copy()
    if arr.ndim == 1:
        s = arr.shape[0]
        return np.arange(decoded_tokens, decoded_tokens + s, dtype=np.int64)[None, :]
    return np.array([[decoded_tokens]], dtype=np.int64)


def _last_token_from_prompt(prompt_tokens: np.ndarray) -> np.ndarray:
    arr = np.asarray(prompt_tokens)
    if arr.ndim == 2:
        return arr[:, -1:].astype(np.int64, copy=False)
    if arr.ndim == 1:
        return arr[-1:].reshape(1, 1).astype(np.int64, copy=False)
    raise ValueError(f"Unsupported prompt token shape: {arr.shape}")


def _extract_last_logits(outputs: dict[str, np.ndarray], logits_name: str) -> np.ndarray:
    if logits_name not in outputs:
        raise KeyError(f"Logits output '{logits_name}' not found. Available: {list(outputs)}")

    logits = np.asarray(outputs[logits_name], dtype=np.float32)
    if logits.ndim == 3:
        return logits[:, -1, :]
    if logits.ndim == 2:
        return logits
    raise ValueError(f"Unsupported logits rank {logits.ndim} for tensor '{logits_name}'")


def _sample_next_token(
    logits: np.ndarray,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
    rng: np.random.Generator,
) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float32)
    if logits.ndim != 2:
        raise ValueError(f"Expected logits rank 2 [B,V], got shape {logits.shape}")

    if temperature <= 0.0:
        return np.argmax(logits, axis=-1).astype(np.int64)

    scaled = logits / np.float32(temperature)
    bsz, vocab = scaled.shape
    out = np.empty((bsz,), dtype=np.int64)

    for b in range(bsz):
        row = scaled[b]

        if top_k > 0 and top_k < vocab:
            kth_idx = np.argpartition(row, -top_k)[-top_k:]
            mask = np.full_like(row, -np.inf)
            mask[kth_idx] = row[kth_idx]
            row = mask

        probs = _softmax_1d(row)

        if top_p < 1.0:
            sort_idx = np.argsort(probs)[::-1]
            sorted_p = probs[sort_idx]
            csum = np.cumsum(sorted_p)
            keep = csum <= top_p
            if not np.any(keep):
                keep[0] = True
            else:
                keep[np.argmax(keep)] = True
            kept_idx = sort_idx[keep]
            filt = np.zeros_like(probs)
            filt[kept_idx] = probs[kept_idx]
            probs = filt / np.sum(filt)

        out[b] = rng.choice(vocab, p=probs)

    return out


def _softmax_1d(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    ex = np.exp(x)
    return ex / np.sum(ex)


def _normalize_eos_ids(
    eos_token_id: int | list[int] | tuple[int, ...] | set[int] | None,
) -> set[int]:
    if eos_token_id is None:
        return set()
    if isinstance(eos_token_id, (list, tuple, set)):
        return {int(x) for x in eos_token_id}
    return {int(eos_token_id)}
