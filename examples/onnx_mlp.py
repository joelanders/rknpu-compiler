# SPDX-License-Identifier: GPL-3.0-or-later
"""ONNX file -> NPU, checked against onnxruntime."""
import os
import sys
import tempfile
import time

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from npu.onnx import PatternMatcher
from npu.runtime import CompiledModel

rng = np.random.default_rng(0)
M, D, F = 64, 768, 3072
W1 = (rng.standard_normal((D, F)) / np.sqrt(D)).astype(np.float32)
W2 = (rng.standard_normal((F, D)) / np.sqrt(F)).astype(np.float32)
b1 = (rng.standard_normal(F) * 0.1).astype(np.float32)
g = helper.make_graph(
    [helper.make_node('MatMul', ['x', 'W1'], ['h']),
     helper.make_node('Add', ['h', 'b1'], ['hb']),
     helper.make_node('Relu', ['hb'], ['r']),
     helper.make_node('MatMul', ['r', 'W2'], ['y'])],
    'mlp',
    [helper.make_tensor_value_info('x', TensorProto.FLOAT, [M, D])],
    [helper.make_tensor_value_info('y', TensorProto.FLOAT, [M, D])],
    [numpy_helper.from_array(a, n) for a, n in ((W1, 'W1'), (W2, 'W2'), (b1, 'b1'))])
path = os.path.join(tempfile.mkdtemp(), 'mlp.onnx')
onnx.save(helper.make_model(g), path)

# compile
matcher = PatternMatcher()
graph = matcher.match(onnx.load(path))
weights = {n: t.value for n, t in matcher.tensor_info.items()
           if t.is_constant and t.value is not None and n in graph.tensors}
model = CompiledModel(graph, weights=weights)

# run
x = rng.standard_normal((M, D)).astype(np.float32)
y = np.asarray(model(x=x)['y'], np.float32)

import onnxruntime as ort
ref = ort.InferenceSession(path, providers=['CPUExecutionProvider']).run(None, {'x': x})[0]
t0 = time.perf_counter()
for _ in range(50):
    model(x=x)
ms = (time.perf_counter() - t0) / 50 * 1000
print(f"mlp {M}x{D}->{F}->{D}  max_abs_err={np.abs(y - ref).max():.4f}  "
      f"cos={float((y * ref).sum() / np.linalg.norm(y) / np.linalg.norm(ref)):.5f}  {ms:.2f} ms")
model.close()
