#!/usr/bin/env python3
"""MobileNetV2 on the NPU against onnxruntime, on a real image.

Usage:
    python3 tests/hardware/check_mobilenet.py --onnx mobilenetv2-12.onnx \
        --image bell.jpg [--labels synset.txt]

mobilenetv2-12.onnx is the ONNX model zoo model; the image is any RGB
picture.  Prints the top-5 from both and the cosine similarity of the logits.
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
    ap.add_argument('--labels')
    args = ap.parse_args()

    import onnxruntime as ort
    from PIL import Image

    import bench_mobilenet
    from npu.runtime import CompiledModel

    bench_mobilenet.ONNX_PATH = args.onnx
    labels = None
    if args.labels:
        with open(args.labels) as f:
            labels = [line.strip() for line in f]

    img = Image.open(args.image).convert('RGB').resize((224, 224))
    x = (np.asarray(img, np.float32) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    x = x.astype(np.float32)                                # [224, 224, 3]

    sess = ort.InferenceSession(args.onnx, providers=['CPUExecutionProvider'])
    ref = sess.run(None, {sess.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0].ravel()

    graph, weights = bench_mobilenet.load_mobilenetv2()
    with CompiledModel(graph, weights=weights) as model:
        out = np.asarray(model(input=x)['output'], np.float32).ravel()

    def top5(v):
        return [(labels[i] if labels else i, round(float(v[i]), 2))
                for i in np.argsort(-v)[:5]]

    cos = float(ref @ out / np.linalg.norm(ref) / np.linalg.norm(out))
    print('onnxruntime:', top5(ref))
    print('npu:        ', top5(out))
    print(f'cosine={cos:.4f}  max_abs_err={np.abs(ref - out).max():.3f}')


if __name__ == '__main__':
    main()
