# SPDX-License-Identifier: GPL-3.0-or-later
"""Qwen3 text runner on top of CompiledModel + LLMRunner.

Example:
  python -m npu.runtime.qwen3_cli \
    --model-dir ~/code/Qwen3-0.6B \
    --onnx /path/to/qwen3_decoder.onnx \
    --prompt "Explain rotary embeddings." \
    --max-new-tokens 64
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from npu.runtime.llm import LLMRunner
from npu.runtime.llm_cli import load_and_compile, parse_token_ids


class _SimpleHFTokenizer:
    """Small wrapper around either transformers or tokenizers API."""

    def __init__(self, impl: Any, kind: str):
        self.impl = impl
        self.kind = kind

    def encode(self, text: str) -> list[int]:
        if self.kind == 'transformers':
            return list(self.impl.encode(text, add_special_tokens=False))
        enc = self.impl.encode(text)
        return list(enc.ids)

    def decode(self, ids: list[int]) -> str:
        if self.kind == 'transformers':
            return self.impl.decode(ids, skip_special_tokens=False)
        return self.impl.decode(ids)


def load_qwen_tokenizer(model_dir: Path) -> _SimpleHFTokenizer:
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(
            str(model_dir),
            trust_remote_code=True,
            use_fast=True,
            local_files_only=True,
        )
        return _SimpleHFTokenizer(tok, 'transformers')
    except Exception:
        pass

    try:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(model_dir / 'tokenizer.json'))
        return _SimpleHFTokenizer(tok, 'tokenizers')
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load tokenizer from {model_dir}. "
            "Need either transformers AutoTokenizer or tokenizers.Tokenizer."
        ) from exc


def qwen_chat_prompt(user_prompt: str, system_prompt: str | None = None) -> str:
    chunks = []
    if system_prompt:
        chunks.append(f"<|im_start|>system\n{system_prompt}<|im_end|>\n")
    chunks.append(f"<|im_start|>user\n{user_prompt}<|im_end|>\n")
    chunks.append("<|im_start|>assistant\n")
    return ''.join(chunks)


def load_qwen_eos_ids(model_dir: Path) -> list[int]:
    gen_cfg = model_dir / 'generation_config.json'
    if gen_cfg.exists():
        data = json.loads(gen_cfg.read_text())
        eos = data.get('eos_token_id')
        if isinstance(eos, list):
            return [int(x) for x in eos]
        if eos is not None:
            return [int(eos)]

    cfg = model_dir / 'config.json'
    if cfg.exists():
        data = json.loads(cfg.read_text())
        eos = data.get('eos_token_id')
        if isinstance(eos, list):
            return [int(x) for x in eos]
        if eos is not None:
            return [int(eos)]

    return [151645, 151643]


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Run Qwen3 decode on ONNX with rknpu-compiler runtime')
    p.add_argument('--model-dir', type=Path, required=True, help='Qwen3 directory with tokenizer/config')
    p.add_argument('--onnx', type=Path, required=True, help='Decoder ONNX path')

    prompt = p.add_mutually_exclusive_group(required=True)
    prompt.add_argument('--prompt', type=str, help='Raw user text prompt')
    prompt.add_argument('--prompt-tokens', type=str, help='Prompt token ids: CSV or JSON list')

    p.add_argument('--system-prompt', type=str, default='You are a helpful assistant.')
    p.add_argument('--max-new-tokens', type=int, default=64)
    p.add_argument('--temperature', type=float, default=0.0)
    p.add_argument('--top-k', type=int, default=0)
    p.add_argument('--top-p', type=float, default=1.0)
    p.add_argument('--token-input', type=str, default=None)
    p.add_argument('--logits-output', type=str, default=None)
    p.add_argument('--trace', action='store_true')
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    model = load_and_compile(args.onnx, trace=args.trace)
    try:
        io = LLMRunner.infer_io(
            model,
            token_input=args.token_input,
            logits_output=args.logits_output,
        )
        runner = LLMRunner(model, io)

        tokenizer = load_qwen_tokenizer(args.model_dir)

        if args.prompt_tokens:
            prompt_ids = parse_token_ids(args.prompt_tokens)
            prompt_text = None
        else:
            prompt_text = qwen_chat_prompt(args.prompt, system_prompt=args.system_prompt)
            ids = tokenizer.encode(prompt_text)
            prompt_ids = np.asarray(ids, dtype=np.int64).reshape(1, -1)

        eos_ids = load_qwen_eos_ids(args.model_dir)
        generated = runner.generate(
            prompt_ids,
            max_new_tokens=args.max_new_tokens,
            eos_token_id=eos_ids,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
        )

        full = np.concatenate([prompt_ids, generated], axis=1)
        gen_list = generated.reshape(-1).tolist()

        print('prompt_tokens:', prompt_ids.tolist())
        print('generated_tokens:', generated.tolist())
        print('full_tokens:', full.tolist())
        if prompt_text is not None:
            print('prompt_text:', prompt_text)
        print('generated_text:', tokenizer.decode(gen_list))
        return 0
    finally:
        model.close()


if __name__ == '__main__':
    raise SystemExit(main())
