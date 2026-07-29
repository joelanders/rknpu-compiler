#!/usr/bin/env python3
"""Regression test for the multi-core PC-chain race.

A submit group holding more than one task is PC-chained, i.e. it is a
dependency chain.  The RK3588 NPU executes all tasks belonging to one job
sequentially on one core (Mesa UAPI: "All tasks in the same job will be
executed sequentially on the same core").  The driver's ``subcore_task[]``
array spreads tasks over cores, which is correct for *independent* tasks and
catastrophic for a chain: the consumer runs concurrently with the producer,
reads the zeroed intermediate buffer, and the model returns exactly 0.0 with
no error of any kind.

Before the fix in npu/runtime/{device,_model_setup}.py, every case below with
chain length >= 2 and core_mask 0x3 or 0x7 returned all zeros (or, at three
cores, non-zero garbage) while reporting success.

Numerics are checked with NMSE, not max relative error: a near-zero reference
element makes max relative error enormous for a numerically fine result, and
tiny for an all-zero output.

Usage:
    python3 tests/hardware/test_multicore_pc_chain.py
"""
import sys
import warnings

import numpy as np
import pytest

from npu.ir import Tensor, MatmulOp, OpGraph
from npu.runtime.compiled import CompiledModel
from npu.runtime.device import CoreMaskWarning, resolve_core_mask

# K2 = 512 is well above the K2 ~= 192 edge where the race stopped resolving
# favourably, so a broken build fails deterministically rather than flakily.
M, K, K2, N = 4, 64, 512, 64

CORE_MASKS = [0x1, 0x2, 0x4, 0x3, 0x7]
CHAIN_LENS = [1, 2, 3, 4]
NMSE_TOL = 1e-3


def _chain_graph(L):
    """input -> (matmul+relu) x (L-1) -> matmul -> output.  L matmuls total."""
    g = OpGraph()
    dims = [K] + [K2] * (L - 1) + [N]
    tens = [Tensor(name="input", shape=(M, dims[0]), dtype="float16")]
    g.add_tensor(tens[0])
    wnames = []
    for i in range(L):
        wn = f"W{i}"
        w = Tensor(name=wn, shape=(dims[i], dims[i + 1]), dtype="float16")
        g.add_tensor(w)
        wnames.append(wn)
        out_name = "output" if i == L - 1 else f"h{i}"
        o = Tensor(name=out_name, shape=(M, dims[i + 1]), dtype="float16")
        g.add_tensor(o)
        g.add_op(MatmulOp(name=f"layer{i}", A=tens[-1], B=w, C=o,
                          relu=(i < L - 1)))
        tens.append(o)
    g.set_inputs(["input"] + wnames)
    g.set_outputs(["output"])
    return g, dims, wnames


def _reference(x, ws):
    h = x.astype(np.float32)
    for i, w in enumerate(ws):
        h = h @ w.astype(np.float32)
        if i < len(ws) - 1:
            h = np.maximum(h, 0.0)
    return h


def _nmse(got, ref):
    got = np.asarray(got, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    denom = np.mean(ref ** 2)
    if denom == 0:
        return float(np.mean(got ** 2))
    return float(np.mean((got - ref) ** 2) / denom)


def _run_chain(L, core_mask, seed=1234):
    """Returns (nmse, all_zero, group_masks)."""
    rng = np.random.default_rng(seed)
    g, dims, wnames = _chain_graph(L)
    x = rng.standard_normal((M, dims[0])).astype(np.float16) * 0.5
    ws = [rng.standard_normal((dims[i], dims[i + 1])).astype(np.float16) * 0.1
          for i in range(L)]
    ref = _reference(x, ws)

    with warnings.catch_warnings():
        # The downgrade warning is the fix working, not a failure.
        warnings.simplefilter("ignore", CoreMaskWarning)
        model = CompiledModel(g, weights=dict(zip(wnames, ws)),
                              core_mask=core_mask)
        try:
            group_masks = sorted({m for _, _, m in model._submit_groups})
            out = np.asarray(model(input=x)["output"],
                             dtype=np.float32).reshape(M, N)
        finally:
            model.close()

    return _nmse(out, ref), bool(np.all(out == 0.0)), group_masks


@pytest.mark.hw
@pytest.mark.parametrize("core_mask", CORE_MASKS)
@pytest.mark.parametrize("chain_len", CHAIN_LENS)
def test_pc_chain_numerics_under_every_core_mask(chain_len, core_mask):
    """A PC-chained matmul run must be correct under every legal core_mask."""
    nmse, all_zero, group_masks = _run_chain(chain_len, core_mask)
    assert not all_zero, (
        f"chain_len={chain_len} core_mask=0x{core_mask:x}: output is exactly "
        f"zero — the PC chain was split across cores and the consumer read a "
        f"zeroed intermediate")
    assert nmse < NMSE_TOL, (
        f"chain_len={chain_len} core_mask=0x{core_mask:x}: NMSE {nmse:.3e} "
        f"exceeds {NMSE_TOL:.0e} (group masks {[hex(m) for m in group_masks]})")


@pytest.mark.hw
@pytest.mark.parametrize("core_mask", [0x3, 0x7])
def test_chained_group_is_serialised_onto_one_core(core_mask):
    """A multi-task group must never keep a multi-core mask."""
    _, _, group_masks = _run_chain(2, core_mask)
    for m in group_masks:
        assert m in (0x1, 0x2, 0x4), (
            f"requested 0x{core_mask:x}: a PC-chained submit group kept "
            f"multi-core mask 0x{m:x}")


@pytest.mark.parametrize("core_mask", [0x3, 0x7])
def test_downgrade_is_loud(core_mask):
    """The 0x7 -> 0x1 reduction must warn, not happen silently."""
    with pytest.warns(CoreMaskWarning):
        got = resolve_core_mask(core_mask, num_tasks=2)
    assert got in (0x1, 0x2, 0x4)


@pytest.mark.parametrize("core_mask", [0x0, 0x5, 0x6, 0x8, 0xF])
def test_illegal_core_mask_raises(core_mask):
    """Masks the driver answers with a bare EINVAL must raise up front."""
    with pytest.raises(ValueError, match="not supported"):
        resolve_core_mask(core_mask, num_tasks=1)


def test_single_core_mask_is_untouched():
    """Single-core masks must pass through unchanged and without warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", CoreMaskWarning)
        for m in (0x1, 0x2, 0x4):
            assert resolve_core_mask(m, num_tasks=4) == m


if __name__ == "__main__":
    failures = 0
    for L in CHAIN_LENS:
        for mask in CORE_MASKS:
            nmse, all_zero, gm = _run_chain(L, mask)
            ok = (not all_zero) and nmse < NMSE_TOL
            failures += 0 if ok else 1
            print(f"L={L} mask=0x{mask:x}  {'OK  ' if ok else 'FAIL'} "
                  f"nmse={nmse:.3e}  groups={[hex(m) for m in gm]}")
    print(f"\n{failures} failure(s)")
    sys.exit(0 if failures == 0 else 1)
