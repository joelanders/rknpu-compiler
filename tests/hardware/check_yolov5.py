#!/usr/bin/env python3
"""YOLOv5s-relu on the NPU against onnxruntime, on a real image.

Usage:
    python3 tests/hardware/check_yolov5.py --onnx yolov5s_relu.onnx --image bus.jpg

Runs the same three-segment pipeline as bench_yolov5.py once and compares
the three detection heads (after sigmoid) with onnxruntime.
"""
import argparse
import os
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(SCRIPT_DIR)))
sys.path.insert(0, SCRIPT_DIR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--onnx', required=True)
    ap.add_argument('--image', required=True)
    args = ap.parse_args()

    import onnxruntime as ort
    from PIL import Image

    import bench_yolov5 as by
    from npu.runtime import CompiledModel
    from npu.runtime.scatter_gather import npu_layout_resize_2x, npu_layout_concat

    by.ONNX_PATH = args.onnx
    img = Image.open(args.image).convert('RGB').resize((640, 640))
    x = np.asarray(img, np.float32) / 255.0                  # [640, 640, 3]

    sess = ort.InferenceSession(args.onnx, providers=['CPUExecutionProvider'])
    refs = sess.run(None, {sess.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})
    refs = [r[0].transpose(1, 2, 0) for r in refs]   # HWC; the model's outputs are post-sigmoid

    segments, weights, _ = by.load_yolov5()
    models = [(CompiledModel(g, weights={w: weights[w] for w in wn}), outs)
              for _, g, wn, outs in segments]
    (ma, oa), (mb, ob), (mc, oc) = models
    a_in = next(i.name for i in ma._plan.inputs if i.name not in ma._weight_names)
    try:
        a = ma(**{a_in: x.astype(np.float16)}, _raw_outputs=set(oa))
        t35, t59, t86 = (a[n] for n in oa)
        b_in = npu_layout_concat([npu_layout_resize_2x(t86, 256, 20, 20), t59])
        t103 = mb(b_input=b_in, _raw_inputs={'b_input'}, _raw_outputs={ob[0]})[ob[0]]
        c_in = npu_layout_concat([npu_layout_resize_2x(t103, 128, 40, 40), t35])
        c = mc(c_input_80=c_in, c_input_40=t103, c_input_20=t86,
               _raw_inputs={'c_input_80', 'c_input_40', 'c_input_20'})
        outs = [np.asarray(c[n], np.float32) for n in oc]
    finally:
        for m, _ in models:
            m.close()

    for ref, out in zip(refs, outs):
        out = out.reshape(ref.shape).astype(np.float64)
        ref = ref.astype(np.float64)
        e = np.abs(out - ref)
        cos = float((out * ref).sum() / np.linalg.norm(out) / np.linalg.norm(ref))
        conf_ref = ref[..., 4::85]                          # objectness per anchor
        conf_out = out[..., 4::85]
        print(f'{ref.shape}: max_abs_err={e.max():.4f}  cosine={cos:.5f}  '
              f'cells with objectness>0.5: ref {int((conf_ref > 0.5).sum())}, '
              f'npu {int((conf_out > 0.5).sum())}')


if __name__ == '__main__':
    main()
