#!/usr/bin/env python3
"""Diagnose residual contamination issue."""
import os
import sys, importlib.util, numpy as np

# Load the correct conftest explicitly
spec = importlib.util.spec_from_file_location(
    "conftest", os.path.join(os.path.dirname(os.path.abspath(__file__)), 'conftest.py'))
conftest = importlib.util.module_from_spec(spec)
spec.loader.exec_module(conftest)
compile_and_run = conftest.compile_and_run
conv2d_atol = conftest.conv2d_atol

# Simulate conftest: open and close device (like _detect_npu)
from npu.runtime.device import Device
d = Device()
d.close()
print('Device probed and closed')

# Now run the test sequence that fails in pytest
print('--- res_nobias_norelu ---')
npu1, ref1 = compile_and_run(H=8, W=8, C=32, N=16, kH=1, kW=1, stride=1,
                              has_bias=False, has_residual=True, relu=False)
d1 = np.abs(npu1-ref1).max()
a1 = conv2d_atol(32, 1, 1) + 0.5
print(f'  max_diff={d1:.4f}, atol={a1:.4f}, PASS={d1 < a1}')

print('--- res_bias_norelu ---')
npu2, ref2 = compile_and_run(H=8, W=8, C=32, N=16, kH=1, kW=1, stride=1,
                              has_bias=True, has_residual=True, relu=False)
d2 = np.abs(npu2-ref2).max()
a2 = conv2d_atol(32, 1, 1) + 0.5
print(f'  max_diff={d2:.4f}, atol={a2:.4f}, PASS={d2 < a2}')
print(f'  out range: [{npu2.min():.4f}, {npu2.max():.4f}]')

print('--- res_bias_clip6 ---')
npu3, ref3 = compile_and_run(H=8, W=8, C=32, N=16, kH=1, kW=1, stride=1,
                              has_bias=True, has_residual=True, relu=True)
d3 = np.abs(npu3-ref3).max()
a3 = conv2d_atol(32, 1, 1) + 0.5
print(f'  max_diff={d3:.4f}, atol={a3:.4f}, PASS={d3 < a3}')
