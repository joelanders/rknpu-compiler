# rknpu-compiler

ONNX / graph compiler for the RK3588 NPU. Talks to the kernel driver directly; no rknn-toolkit or librknnrt.

Continuation of [rknpu](https://github.com/joelanders/rknpu) and [rknpu-py](https://github.com/joelanders/rknpu-py). Unfinished.

```
graph (ONNX or npu.ir) -> lowering -> abstract tasks -> regcmds -> one DMA buffer, PC-chained -> submit
```

## ONNX

```python
import onnx
from npu.onnx import PatternMatcher
from npu.runtime import CompiledModel

matcher = PatternMatcher()
graph = matcher.match(onnx.load("mlp.onnx"))
weights = {n: t.value for n, t in matcher.tensor_info.items()
           if t.is_constant and t.value is not None and n in graph.tensors}

model = CompiledModel(graph, weights=weights)
y = model(x=x)["y"]
```

```
$ python3 examples/onnx_mlp.py
mlp 64x768->3072->768  max_abs_err=0.0016  cos=1.00000  6.54 ms
```

## IR

```python
from npu.ir import MatmulOp, OpGraph, Tensor
from npu.runtime import CompiledModel

g = OpGraph()
acts = [Tensor(f"x{i}", (64, 768), "float16") for i in range(9)]
wts = [Tensor(f"W{i}", (768, 768), "float16") for i in range(8)]
for t in acts + wts:
    g.add_tensor(t)
for i in range(8):
    g.add_op(MatmulOp(name=f"l{i}", A=acts[i], B=wts[i], C=acts[i + 1], relu=i < 7))
g.set_inputs(["x0"] + [w.name for w in wts])
g.set_outputs(["x8"])

with CompiledModel(g, weights={w.name: W for w, W in zip(wts, Ws)}) as model:
    y = model(x0=x)["x8"]
```

```
$ python3 examples/ir_mlp.py
8 layers 64x768  max_abs_err=0.0002  tasks=8
npu 2.40 ms   numpy 13.22 ms
```

## Models

```
python3 tests/hardware/check_mobilenet.py --onnx mobilenetv2-12.onnx --image bell.jpg   # cos 1.0000 vs onnxruntime
python3 tests/hardware/check_yolov5.py --onnx yolov5s_relu.onnx --image bus.jpg        # max err < 0.01 vs onnxruntime
python3 tests/hardware/run_whisper_npu.py --audio clip.wav                             # needs useful-transformers' whisper dir (REF_DIR)
```

## Ops

matmul (fp16, int8), conv2d (mode 0, depthwise), bias/relu/clip fusion, elementwise add/mul/sub, maxpool, concat,
sigmoid/exp/rsqrt/reciprocal/gelu via the DPU LUT, layernorm, rmsnorm, SDPA. Anything else falls back to CPU (`npu/runtime/cpu_ops.py`).

## Tests

```
python3 -m pytest tests/ --ignore=tests/hardware   # no NPU needed
python3 -m pytest tests/hardware                   # on the board, one at a time
```

## Known broken

- conv mode 6 (the layout RKNN uses): never produced correct output. Mode 0 is the default.
- EW broadcast of B along channels: `DPU_RDMA_EW_SURF_STRIDE=0` doesn't broadcast on RK3588.

## License

GPL-3.0-or-later. See LICENSE and NOTICE.
