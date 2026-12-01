# SPDX-License-Identifier: GPL-3.0-or-later
"""Build a graph with the IR directly: 8 matmul+relu layers in one submit."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from npu.ir import MatmulOp, OpGraph, Tensor
from npu.runtime import CompiledModel

L, M, D = 8, 64, 768
rng = np.random.default_rng(0)
x = rng.standard_normal((M, D)).astype(np.float16).astype(np.float32)
Ws = [(rng.standard_normal((D, D)) / np.sqrt(D)).astype(np.float16).astype(np.float32) for _ in range(L)]

g = OpGraph()
acts = [Tensor(f"x{i}", (M, D), "float16") for i in range(L + 1)]
wts = [Tensor(f"W{i}", (D, D), "float16") for i in range(L)]
for t in acts + wts:
    g.add_tensor(t)
for i in range(L):
    g.add_op(MatmulOp(name=f"l{i}", A=acts[i], B=wts[i], C=acts[i + 1], relu=i < L - 1))
g.set_inputs(["x0"] + [w.name for w in wts])
g.set_outputs([acts[-1].name])


def numpy_mlp(v):
    for i, W in enumerate(Ws):
        v = v @ W
        if i < L - 1:
            v = np.maximum(v, 0)
    return v


def bench(f, n=50):
    f()
    t0 = time.perf_counter()
    for _ in range(n):
        f()
    return (time.perf_counter() - t0) / n * 1000


with CompiledModel(g, weights={w.name: W for w, W in zip(wts, Ws)}) as model:
    y = np.asarray(model(x0=x)[acts[-1].name], np.float32)
    ref = numpy_mlp(x)
    print(f"{L} layers {M}x{D}  max_abs_err={np.abs(y - ref).max():.4f}  tasks={model._num_tasks}")
    print(f"npu {bench(lambda: model(x0=x)):.2f} ms   numpy {bench(lambda: numpy_mlp(x)):.2f} ms")
