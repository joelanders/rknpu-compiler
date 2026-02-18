# SPDX-License-Identifier: GPL-3.0-or-later
"""CLI for running token-by-token LLM inference on CompiledModel."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from npu.onnx import PatternMatcher
from npu.runtime import CompiledModel
from npu.runtime.llm import LLMRunner


def parse_token_ids(spec: str) -> np.ndarray:
    """Parse token IDs from JSON list or comma-separated list."""
    spec = spec.strip()
    if not spec:
        raise ValueError("Empty token spec")

    if spec.startswith('['):
        arr = np.asarray(json.loads(spec), dtype=np.int64)
    else:
        arr = np.asarray([int(x.strip()) for x in spec.split(',') if x.strip()], dtype=np.int64)

    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"Tokens must be rank-1 or rank-2, got shape {arr.shape}")
    if arr.shape[1] == 0:
        raise ValueError("At least one token is required")
    return arr


def load_and_compile(onnx_path: Path, *, trace: bool = False) -> CompiledModel:
    import onnx

    model_onnx = onnx.load(str(onnx_path))
    matcher = PatternMatcher()
    graph = matcher.match(model_onnx)

    constants = {}
    for tname in graph.tensors:
        tinfo = matcher.tensor_info.get(tname)
        if tinfo is not None and tinfo.is_constant and tinfo.value is not None:
            constants[tname] = tinfo.value

    return CompiledModel(graph, weights=constants, trace=trace)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run token-by-token LLM inference")
    p.add_argument("--onnx", required=True, type=Path, help="Path to ONNX model")
    p.add_argument(
        "--prompt-tokens",
        required=True,
        help="Prompt token ids as comma-list (e.g. 1,2,3) or JSON list ([[1,2,3]])",
    )
    p.add_argument("--max-new-tokens", type=int, default=16)
    p.add_argument("--eos-token-id", type=int, default=None)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--token-input", type=str, default=None)
    p.add_argument("--logits-output", type=str, default=None)
    p.add_argument("--trace", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    prompt = parse_token_ids(args.prompt_tokens)

    model = load_and_compile(args.onnx, trace=args.trace)
    try:
        io = LLMRunner.infer_io(
            model,
            token_input=args.token_input,
            logits_output=args.logits_output,
        )
        runner = LLMRunner(model, io)

        generated = runner.generate(
            prompt,
            max_new_tokens=args.max_new_tokens,
            eos_token_id=args.eos_token_id,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
        )

        print("prompt:", prompt.tolist())
        print("generated:", generated.tolist())
        print("full:", np.concatenate([prompt, generated], axis=1).tolist())
        return 0
    finally:
        model.close()


if __name__ == "__main__":
    raise SystemExit(main())
