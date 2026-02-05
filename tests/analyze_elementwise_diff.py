#!/usr/bin/env python3
"""Analyze elementwise RegCmd differences in detail."""

import os
import sys
import numpy as np

os.environ['RKNPU_DRY_RUN'] = '1'
os.environ['RKNPU_DEBUG'] = '1'

sys.path.insert(0, os.path.expanduser('~/code/rknpu-py'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from rknpu import Device
from rknpu.compute import elementwise_add_f32
from rknpu.debug import DRY_RUN
from npu.ir import Tensor, ElementwiseOp, OpGraph
from npu.lowering import LoweringPass
from npu.npu import Allocator, RegCmdGenerator
from npu.runtime import ExecPlanBuilder
from npu.hardware import pack_regcmds

# Parse RegCmd to extract op, value, reg
def parse_regcmd(encoded):
    enc_int = int(encoded)  # Convert numpy uint64 to Python int
    op = (enc_int >> 48) & 0xFFFF
    value = (enc_int >> 16) & 0xFFFFFFFF
    reg = enc_int & 0xFFFF
    return op, value, reg

# Capture rknpu-py RegCmds
H, C = 8, 8
dev = Device()
np.random.seed(42)
A = np.random.randn(H, C).astype(np.float32) * 0.5
B = np.random.randn(H, C).astype(np.float32) * 0.5

captured_py = []
last_regcmd_buf = None
original_submit = dev.submit
original_sync = dev.sync_to_device

def mock_sync(buf, label=""):
    global last_regcmd_buf
    if hasattr(buf, 'size') and buf.size == 584:
        last_regcmd_buf = buf
    return original_sync(buf, label)

def mock_submit(task_buf, core_mask, **kwargs):
    global last_regcmd_buf
    if last_regcmd_buf is not None:
        regcmd_bytes = bytes(last_regcmd_buf._mmap[:last_regcmd_buf.size])
        captured_py.append(regcmd_bytes)
    return original_submit(task_buf, core_mask, **kwargs)

dev.sync_to_device = mock_sync
dev.submit = mock_submit
result = elementwise_add_f32(dev, A, B)
dev.sync_to_device = original_sync
dev.submit = original_submit
dev.close()

py_bytes = captured_py[0]
py_words = list(np.frombuffer(py_bytes, dtype=np.uint64))

print("rknpu-py RegCmds (first 20):")
for i, word in enumerate(py_words[:20]):
    op, value, reg = parse_regcmd(word)
    print(f"  [{i:2d}] op=0x{op:04x} value=0x{value:08x} reg=0x{reg:04x}")

# Generate rknpu-compiler RegCmds
graph = OpGraph()
A_t = Tensor(name="A", shape=(H, C), dtype="float16")
B_t = Tensor(name="B", shape=(H, C), dtype="float16")
C_t = Tensor(name="C", shape=(H, C), dtype="float16")
graph.add_tensor(A_t)
graph.add_tensor(B_t)
graph.add_tensor(C_t)
op = ElementwiseOp(name="elementwise_add", op_type="Add", inputs=[A_t, B_t], output=C_t)
graph.add_op(op)
graph.set_inputs(["A", "B"])
graph.set_outputs(["C"])
graph.validate()

lowering = LoweringPass(default_precision="float16")
npu_graph = lowering.run(graph)
allocator = Allocator(base_addr=0x10000000)
allocator.allocate(npu_graph)

builder = ExecPlanBuilder(base_addr=0x10000000)
regcmd_gen = RegCmdGenerator(base_addr=0x10000000)
plan = builder.build(npu_graph, regcmd_gen)

comp_bytes = pack_regcmds(plan.tasks[0].regcmds)
comp_words = list(np.frombuffer(comp_bytes, dtype=np.uint64))

print("\nrknpu-compiler RegCmds (first 20):")
for i, word in enumerate(comp_words[:20]):
    op, value, reg = parse_regcmd(word)
    print(f"  [{i:2d}] op=0x{op:04x} value=0x{value:08x} reg=0x{reg:04x}")

# Compare structure (ignoring DMA addresses)
print("\n" + "="*70)
print("STRUCTURAL COMPARISON (ignoring address registers):")
print("="*70)

# Address registers to ignore (will differ between runs)
ADDRESS_REGS = {
    0x1020,  # CNA_FEATURE_DATA_ADDR
    0x1024,  # CNA_WEIGHT_ADDR
    0x1028,  # CNA_WEIGHT_BASE_ADDR
    0x102C,  # CNA_WEIGHT_HIGH_ADDR
    0x4020,  # DPU_DST_BASE_ADD
    0x4024,  # DPU_DST_SURF_STRIDE
    0x5018,  # DPU_RDMA_SRC_A_ADDR
    0x5038,  # DPU_RDMA_EW_SRC_ADDR
    0x5040,  # DPU_RDMA_EW_SURF_STRIDE
}

structural_diffs = []
for i, (py_w, comp_w) in enumerate(zip(py_words, comp_words)):
    py_op, py_val, py_reg = parse_regcmd(py_w)
    comp_op, comp_val, comp_reg = parse_regcmd(comp_w)

    # Check if structure matches (op and reg)
    if py_op != comp_op or py_reg != comp_reg:
        structural_diffs.append((i, py_op, comp_op, py_reg, comp_reg))
    # Check if value matches (except for address registers)
    elif py_reg in ADDRESS_REGS and py_val != comp_val:
        pass  # Ignore address differences
    elif py_val != comp_val:
        structural_diffs.append((i, py_op, comp_op, py_reg, comp_reg, py_val, comp_val))

if structural_diffs:
    print(f"Structural differences found: {len(structural_diffs)}")
    for diff in structural_diffs[:10]:
        if len(diff) == 5:
            i, py_op, comp_op, py_reg, comp_reg = diff
            print(f"  [{i}] op: 0x{py_op:04x} vs 0x{comp_op:04x}, reg: 0x{py_reg:04x} vs 0x{comp_reg:04x}")
        else:
            i, py_op, comp_op, py_reg, comp_reg, py_val, comp_val = diff
            print(f"  [{i}] reg=0x{py_reg:04x} value: 0x{py_val:08x} vs 0x{comp_val:08x}")
else:
    print("OK - All structural elements match!")
    print("OK - Only DMA addresses differ (expected)")
