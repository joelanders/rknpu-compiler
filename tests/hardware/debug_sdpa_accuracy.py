#!/usr/bin/env python3
"""Compare NPU SDPA vs CPU SDPA at various (S, S_k) sizes."""
import os, sys
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, ROOT)

from run_whisper_npu import (
    SDPAModelCache, _cpu_sdpa, _r,
    D, N_HEADS, HEAD_DIM, SCALE, ENCODER_SEQ
)
from npu.runtime.device import Device


def compare(name, npu, cpu):
    diff = np.abs(npu.astype(np.float32) - cpu.astype(np.float32))
    print(f"  {name}: max_diff={diff.max():.4f}, mean_diff={diff.mean():.4f}")
    print(f"    NPU: [{npu.min():.4f}, {npu.max():.4f}]")
    print(f"    CPU: [{cpu.min():.4f}, {cpu.max():.4f}]")


def test_sdpa(cache, S, S_k, label=""):
    np.random.seed(42)
    q = np.random.randn(S, D).astype(np.float16)
    k = np.random.randn(S_k, D).astype(np.float16)
    v = np.random.randn(S_k, D).astype(np.float16)

    cpu_out = _cpu_sdpa(q, k, v)
    npu_out = cache.run(S, S_k, q, k, v)

    print(f"\n--- S={S}, S_k={S_k} {label} ---")
    compare("SDPA", npu_out, cpu_out)

    # Check if outputs are all the same (degenerate)
    row_var = np.var(npu_out.astype(np.float32), axis=1)
    print(f"    NPU row variance: [{row_var.min():.6f}, {row_var.max():.6f}]")
    return npu_out, cpu_out


def main():
    device = Device()
    cache = SDPAModelCache(device)

    # Test various S, S_k sizes relevant to Whisper decoder
    test_sdpa(cache, 1, 1, "(first prefill)")
    test_sdpa(cache, 1, 2, "(second prefill)")
    test_sdpa(cache, 1, 3, "(third prefill)")
    test_sdpa(cache, 1, 4, "(first decode)")
    test_sdpa(cache, 1, 10, "(decode step 7)")
    test_sdpa(cache, 1, 50, "(decode step 47)")

    # Encoder SDPA
    test_sdpa(cache, ENCODER_SEQ, ENCODER_SEQ, "(encoder)")

    # Decoder cross-attention
    test_sdpa(cache, 1, ENCODER_SEQ, "(cross-attention)")

    cache.close()
    device.close()

    print("\nDone.")


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
