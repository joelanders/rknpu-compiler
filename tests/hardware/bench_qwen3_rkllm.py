#!/usr/bin/env python3
"""Benchmark RKLLM on Qwen3-4B-Instruct (w8a8_g128).

Loads the .rkllm model, runs one prompt, prints tok/s.
Uses Rockchip's closed-source NPU runtime underneath.
"""
import os
import sys
import threading

RKLLM_BINDINGS = os.path.expanduser("~/code/smolvlm_rk3588_full_npu_native/src")
RKLLM_MODEL = os.path.expanduser("~/code/Qwen3-4B-Instruct-2507_w8a8_g128_1.2.2_rkllm/Qwen3-4B-Instruct-2507_w8a8_g128_1.2.2_rk3588.rkllm")

PROMPT = "Explain what a transformer is in three sentences."

def main():
    sys.path.insert(0, RKLLM_BINDINGS)
    from rkllm_bindings.rkllm import RKLLM, LLMCallState

    tokens_out = []
    perf_stats = {}
    finished = threading.Event()

    def callback(result_ptr, userdata, state):
        if state == LLMCallState.RKLLM_RUN_NORMAL:
            if result_ptr.contents.text:
                tokens_out.append(
                    result_ptr.contents.text.decode('utf-8', errors='replace'))
        elif state == LLMCallState.RKLLM_RUN_FINISH:
            perf = result_ptr.contents.perf
            perf_stats['prefill_ms'] = perf.prefill_time_ms
            perf_stats['prefill_tokens'] = perf.prefill_tokens
            perf_stats['generate_ms'] = perf.generate_time_ms
            perf_stats['generate_tokens'] = perf.generate_tokens
            finished.set()
        elif state == LLMCallState.RKLLM_RUN_ERROR:
            print("RKLLM ERROR")
            finished.set()
        return 0

    # Suppress RKLLM's noisy init logs
    devnull = os.open(os.devnull, os.O_WRONLY)
    old1, old2 = os.dup(1), os.dup(2)
    os.dup2(devnull, 1)
    os.dup2(devnull, 2)
    try:
        llm = RKLLM(
            model_path=RKLLM_MODEL, callback=callback,
            max_context_len=512, max_new_tokens=64,
            top_k=1, temperature=0.0,
        )
    finally:
        os.dup2(old1, 1)
        os.dup2(old2, 2)
        os.close(devnull)
        os.close(old1)
        os.close(old2)

    print("RKLLM model loaded.")

    # Run with chat template
    chat_prompt = (
        "<|im_start|>user\n"
        f"{PROMPT}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )

    llm.run(chat_prompt, keep_history=0)
    finished.wait(timeout=120)

    # Print results
    text = ''.join(tokens_out)
    print(f"\nOutput: {text[:200]}")
    print()

    gen_ms = perf_stats.get('generate_ms', 0)
    gen_tok = perf_stats.get('generate_tokens', 0)
    pre_ms = perf_stats.get('prefill_ms', 0)
    pre_tok = perf_stats.get('prefill_tokens', 0)

    if gen_tok > 0 and gen_ms > 0:
        tps = gen_tok / (gen_ms / 1000)
        per_tok = gen_ms / gen_tok
        print(f"Prefill:    {pre_ms:.0f} ms ({pre_tok} tokens)")
        print(f"Decode:     {gen_ms:.0f} ms ({gen_tok} tokens)")
        print(f"Per-token:  {per_tok:.1f} ms")
        print(f"Throughput: {tps:.1f} tok/s")
    else:
        print(f"No perf stats: {perf_stats}")

    llm.destroy()


if __name__ == '__main__':
    main()
