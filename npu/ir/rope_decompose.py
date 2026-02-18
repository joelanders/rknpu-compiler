# SPDX-License-Identifier: GPL-3.0-or-later
"""RoPE decomposition pass.

Rewrites RoPEOp into primitive ops so backend support can incrementally
accelerate sub-parts (mul/add on NPU; other glue ops fallback as needed).
"""

from __future__ import annotations

from .graph import OpGraph
from .ops import RoPEOp, SliceOp, ElementwiseOp, ConcatOp
from .tensors import Tensor


class RoPEDecompositionPass:
    """Decompose RoPEOp into Slice/Mul/Add/Sub/Concat primitives."""

    def run(self, graph: OpGraph) -> OpGraph:
        changed = True
        while changed:
            changed = self._decompose_once(graph)
        return graph

    def _decompose_once(self, graph: OpGraph) -> bool:
        for op in list(graph.ops):
            if not isinstance(op, RoPEOp):
                continue

            x = op.input
            cos = op.cos
            sin = op.sin
            out = op.output
            if len(x.shape) < 1 or x.shape[-1] % 2 != 0:
                continue

            d = x.shape[-1]
            half = d // 2
            axes = (-1,)
            steps = (1,)

            def _new_tensor(base: str, shape: tuple[int, ...], dtype: str) -> Tensor:
                name = f"{op.name}_{base}"
                i = 0
                while name in graph.tensors:
                    i += 1
                    name = f"{op.name}_{base}_{i}"
                t = Tensor(name=name, shape=shape, dtype=dtype)
                graph.add_tensor(t)
                return t

            # Split input/cos/sin into first/second halves.
            x1 = _new_tensor("x1", x.shape[:-1] + (half,), x.dtype)
            x2 = _new_tensor("x2", x.shape[:-1] + (half,), x.dtype)
            c1 = _new_tensor("c1", x.shape[:-1] + (half,), cos.dtype)
            c2 = _new_tensor("c2", x.shape[:-1] + (half,), cos.dtype)
            s1 = _new_tensor("s1", x.shape[:-1] + (half,), sin.dtype)
            s2 = _new_tensor("s2", x.shape[:-1] + (half,), sin.dtype)

            sx1 = SliceOp(f"{op.name}_slice_x1", x, x1, (0,), (half,), axes, steps)
            sx2 = SliceOp(f"{op.name}_slice_x2", x, x2, (half,), (d,), axes, steps)
            sc1 = SliceOp(f"{op.name}_slice_c1", cos, c1, (0,), (half,), axes, steps)
            sc2 = SliceOp(f"{op.name}_slice_c2", cos, c2, (half,), (d,), axes, steps)
            ss1 = SliceOp(f"{op.name}_slice_s1", sin, s1, (0,), (half,), axes, steps)
            ss2 = SliceOp(f"{op.name}_slice_s2", sin, s2, (half,), (d,), axes, steps)

            # first = x1*cos1 - x2*sin1
            t_x1c1 = _new_tensor("x1c1", x1.shape, x.dtype)
            t_x2s1 = _new_tensor("x2s1", x2.shape, x.dtype)
            first = _new_tensor("first", x1.shape, x.dtype)
            m1 = ElementwiseOp(f"{op.name}_mul_x1c1", "Mul", [x1, c1], t_x1c1)
            m2 = ElementwiseOp(f"{op.name}_mul_x2s1", "Mul", [x2, s1], t_x2s1)
            sub = ElementwiseOp(f"{op.name}_sub_first", "Sub", [t_x1c1, t_x2s1], first)

            # second = x2*cos2 + x1*sin2
            t_x2c2 = _new_tensor("x2c2", x2.shape, x.dtype)
            t_x1s2 = _new_tensor("x1s2", x1.shape, x.dtype)
            second = _new_tensor("second", x2.shape, x.dtype)
            m3 = ElementwiseOp(f"{op.name}_mul_x2c2", "Mul", [x2, c2], t_x2c2)
            m4 = ElementwiseOp(f"{op.name}_mul_x1s2", "Mul", [x1, s2], t_x1s2)
            add = ElementwiseOp(f"{op.name}_add_second", "Add", [t_x2c2, t_x1s2], second)

            cat = ConcatOp(f"{op.name}_concat", [first, second], out, axis=-1)
            out.set_producer(cat)

            # Disconnect original op from graph links.
            for inp in op.inputs:
                if op in inp.users:
                    inp.users.remove(op)

            idx = graph.ops.index(op)
            graph.ops.pop(idx)
            graph.ops[idx:idx] = [
                sx1, sx2, sc1, sc2, ss1, ss2,
                m1, m2, sub, m3, m4, add, cat,
            ]
            return True

        return False
