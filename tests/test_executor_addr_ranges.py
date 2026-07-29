#!/usr/bin/env python3
"""Regression tests for Executor DMA address patching.

The Executor rewrites every allocator address baked into the RegCmds into
the real DMA address of the buffer that backs that tensor.  The lookup is a
sorted list of ``[alloc_start, alloc_end)`` ranges and it is
*first-match-wins*, so the ranges must be exactly as wide as the compiler's
tensors.

They were built from ``Buffer.size`` instead — the size of the *allocation*,
which ``Device.alloc()`` inflates by up to ~768 KB when the first attempt
lands above the IOMMU IOVA limit and it re-allocates with padding.  A single
inflated range covered every later tensor's allocator address, so weights
were read from and results written into the wrong buffer.  The real output
buffer kept its pre-submit contents (zeros) and the run still reported
``success=True``.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from npu.runtime.executor import _build_addr_ranges, _patch_regcmd_value
from tests.conftest import (randn_fp16, assert_close, matmul_graph,
                            lower_graph, build_plan)


def _npuop(op, value, reg):
    return ((op & 0xFFFF) << 48) | ((value & 0xFFFFFFFF) << 16) | (reg & 0xFFFF)


class TestBuildAddrRanges:
    def test_disjoint_ranges_are_built_in_address_order(self):
        addr_map = {0x10000440: 0xC000, 0x10000000: 0xE000, 0x10000040: 0xD000}
        sizes = {0x10000000: 64, 0x10000040: 1024, 0x10000440: 32}
        assert _build_addr_ranges(addr_map, sizes) == [
            (0x10000000, 0x10000040, 0xE000),
            (0x10000040, 0x10000440, 0xD000),
            (0x10000440, 0x10000460, 0xC000),
        ]

    def test_each_tensor_patches_into_its_own_buffer(self):
        addr_map = {0x10000000: 0xE000, 0x10000040: 0xD000, 0x10000440: 0xC000}
        sizes = {0x10000000: 64, 0x10000040: 1024, 0x10000440: 32}
        ranges = _build_addr_ranges(addr_map, sizes)
        for alloc, real in addr_map.items():
            patched = _patch_regcmd_value(_npuop(0x201, alloc, 0x1070), ranges)
            assert (patched >> 16) & 0xFFFFFFFF == real

    def test_overlapping_ranges_are_rejected(self):
        """The exact shape of the bug: a padded 64-byte tensor buffer.

        ``Device.alloc(64)`` returned a 790592-byte buffer after dodging the
        IOVA limit.  Built from that size, the first range ran to 0x100C1040
        and swallowed both of the other tensors.
        """
        addr_map = {0x10000000: 0xE000, 0x10000040: 0xD000, 0x10000440: 0xC000}
        sizes = {0x10000000: 790592, 0x10000040: 1024, 0x10000440: 32}
        with pytest.raises(ValueError, match="overlap"):
            _build_addr_ranges(addr_map, sizes)

    def test_zero_sized_tensors_are_skipped(self):
        ranges = _build_addr_ranges({0x10000000: 0xE000, 0x10000040: 0xD000},
                                    {0x10000000: 0, 0x10000040: 1024})
        assert ranges == [(0x10000040, 0x10000440, 0xD000)]


@pytest.mark.hw
class TestExecutorAddressPatching:
    def test_ranges_are_sized_from_the_plan_not_the_allocation(self, monkeypatch):
        """Range widths must equal ``TensorInfo.size_bytes``.

        Asserting on the sizes rather than only on the numerics is what makes
        this a regression test: an over-wide range is silently harmless
        whenever the allocator happens to leave a big enough gap.
        """
        import npu.runtime.executor as executor_mod
        from npu.runtime import Executor

        plan = build_plan(lower_graph(matmul_graph(4, 64, 32)))
        expected = {t.dma_addr: t.size_bytes for t in plan.tensors.values()}

        seen = {}
        real_build = executor_mod._build_addr_ranges

        def spy(addr_map, tensor_sizes):
            seen.update(tensor_sizes)
            return real_build(addr_map, tensor_sizes)

        monkeypatch.setattr(executor_mod, '_build_addr_ranges', spy)

        A = randn_fp16((4, 64), 1)
        B = randn_fp16((64, 32), 2)
        result = Executor().execute(plan, inputs={"A": A, "B": B})

        assert result.success, result.error
        assert seen == expected
        assert_close(result.output_data["C"], (A @ B).astype(np.float32),
                     "addr_range_sizes")

    def test_output_buffer_is_actually_written(self):
        """A successful run must not leave the output at its pre-submit value.

        Zeroing the output before submit means "never written" and "wrote
        zeros" look identical.  Poison it instead: surviving poison proves
        the NPU wrote somewhere else.
        """
        from npu.runtime import Executor
        from npu.runtime.device import Buffer

        poison = np.float16(-0.05206).view(np.uint16)  # 0xAAAA

        def fill_poison(self, nbytes=None):
            n = nbytes if nbytes is not None else self.size
            self._mmap[:n] = b'\xAA' * n

        original_zero = Buffer.zero
        Buffer.zero = fill_poison
        try:
            plan = build_plan(lower_graph(matmul_graph(1, 32, 16)))
            A = randn_fp16((1, 32), 3)
            B = randn_fp16((32, 16), 4)
            result = Executor().execute(plan, inputs={"A": A, "B": B})
        finally:
            Buffer.zero = original_zero

        assert result.success, result.error
        out = result.output_data["C"]
        assert not np.all(out.view(np.uint16) == poison), (
            "output buffer still holds the poison pattern — the NPU never "
            "wrote to it, yet the run reported success"
        )
        assert_close(out, (A @ B).astype(np.float32), "poisoned_output")
