"""Shared fixtures and CPU reference functions for hardware tests.

Pytest auto-loads this file for all tests in tests/hardware/, which
handles sys.path setup so individual test files don't need it.
"""

import sys
import os

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def cpu_rmsnorm(x, weight, eps=1e-5):
    """Reference RMSNorm in float32."""
    x32 = x.astype(np.float32)
    w32 = weight.astype(np.float32)
    rms = np.sqrt((x32 ** 2).mean(axis=-1, keepdims=True) + eps)
    return (x32 / rms * w32).astype(np.float32)


def cpu_silu(x):
    """Correct SiLU: x * sigmoid(x)."""
    return x * (1.0 / (1.0 + np.exp(-x)))


def as_2d(arr, M, K):
    """Reshape an NPU output to (M, K), checking the element count first.

    Several hardware scripts compared an NPU output of shape (M, 1, K)
    against an (M, K) reference.  numpy broadcasts that to (M, M, K), so the
    reported "max absolute error" was the spread of the whole tensor rather
    than a per-element error — a bogus failure that says nothing about the
    hardware.  Route every comparison through here so a shape surprise is an
    explicit assertion rather than a silent broadcast.
    """
    a = np.asarray(arr, dtype=np.float32)
    if a.size != M * K:
        raise AssertionError(
            f"expected {M * K} output elements for ({M}, {K}), got {a.size} "
            f"(shape {a.shape})")
    return a.reshape(M, K)
