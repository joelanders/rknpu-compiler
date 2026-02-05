#!/usr/bin/env python3
"""Test elementwise add hardware execution.

This test verifies that:
1. Our compiler generates correct RegCmds
2. The hardware executor properly handles input/output
3. The results match rknpu-py
"""

import os
import sys
import numpy as np

# Add paths
sys.path.insert(0, os.path.expanduser('~/code/rknpu-py'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

# ANSI colors
C_END = '\033[0m'
C_GREEN = '\033[92m'
C_RED = '\033[91m'
C_YELLOW = '\033[93m'
C_CYAN = '\033[96m'
C_BOLD = '\033[1m'

print(f"{C_CYAN}{'='*70}{C_END}")
print(f"{C_CYAN}{C_BOLD}Elementwise Add: Hardware Execution Test{C_END}")
print(f"{C_CYAN}{'='*70}{C_END}\n")

from rknpu import Device as RkDevice
from rknpu.compute import elementwise_add_f32

from npu.ir import Tensor, ElementwiseOp, OpGraph
from npu.lowering import LoweringPass
from npu.npu import Allocator, RegCmdGenerator
from npu.runtime import ExecPlanBuilder
from npu.runtime.hardware_executor import HardwareExecutor, execute_plan_compat

# Test shape
H, C = 8, 8

print(f"{C_CYAN}Testing: H={H}, C={C}{C_END}\n")

# Generate test data
np.random.seed(42)
A = np.random.randn(H, C).astype(np.float32) * 0.5
B = np.random.randn(H, C).astype(np.float32) * 0.5

# Reference (numpy FP16)
print(f"{C_CYAN}[1] Computing numpy reference (FP16 precision)...{C_END}")
A16 = A.astype(np.float16).astype(np.float32)
B16 = B.astype(np.float16).astype(np.float32)
reference = (A16 + B16).astype(np.float32)
print(f"  Reference shape: {reference.shape}")
print(f"  Reference range: [{reference.min():.6f}, {reference.max():.6f}]")

# Run rknpu-py elementwise_add (reference implementation)
print(f"\n{C_CYAN}[2] Running rknpu-py elementwise_add_f32...{C_END}")
rk_dev = RkDevice()
rk_output = elementwise_add_f32(rk_dev, A, B)
rk_dev.close()

diff_rk = np.abs(rk_output - reference)
max_diff_rk = np.max(diff_rk)
print(f"  Output shape: {rk_output.shape}")
print(f"  Output range: [{rk_output.min():.6f}, {rk_output.max():.6f}]")
print(f"  Max diff from numpy: {max_diff_rk:.6f}")

if max_diff_rk < 0.01:
    print(f"  {C_GREEN}✓{C_END} rknpu-py matches numpy reference")
else:
    print(f"  {C_RED}✗{C_END} rknpu-py differs from numpy reference")

# Run rknpu-compiler elementwise_add
print(f"\n{C_CYAN}[3] Running rknpu-compiler elementwise_add...{C_END}")

# Create OpGraph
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

# Lower
print(f"  Lowering graph...")
lowering = LoweringPass(default_precision="float16")
npu_graph = lowering.run(graph)

# Allocate
print(f"  Allocating tensors...")
allocator = Allocator(base_addr=0x10000000)
allocator.allocate(npu_graph)

# Generate ExecPlan
print(f"  Generating ExecPlan...")
builder = ExecPlanBuilder(base_addr=0x10000000)
regcmd_gen = RegCmdGenerator(base_addr=0x10000000)
plan = builder.build(npu_graph, regcmd_gen)

print(f"  Plan: {plan}")
print(f"  Inputs: {[t.name for t in plan.inputs]}")
print(f"  Outputs: {[t.name for t in plan.outputs]}")
print(f"  RegCmds: {len(plan.regcmd_buffer)} bytes")

# Execute on hardware
print(f"\n{C_CYAN}[4] Executing on hardware...{C_END}")
hw_executor = HardwareExecutor()
result = execute_plan_compat(plan, hw_executor, inputs={"A": A, "B": B})
hw_executor.close()

if result.success:
    print(f"  {C_GREEN}✓{C_END} Execution succeeded in {result.elapsed_ms}ms")

    if result.output_data and "C" in result.output_data:
        compiler_output = result.output_data["C"]
        print(f"  Output shape: {compiler_output.shape}")
        print(f"  Output range: [{compiler_output.min():.6f}, {compiler_output.max():.6f}]")

        # Compare with numpy reference
        diff_comp = np.abs(compiler_output - reference)
        max_diff_comp = np.max(diff_comp)
        print(f"  Max diff from numpy: {max_diff_comp:.6f}")

        if max_diff_comp < 0.01:
            print(f"  {C_GREEN}✓{C_END} rknpu-compiler matches numpy reference")
        else:
            print(f"  {C_RED}✗{C_END} rknpu-compiler differs from numpy reference")

        # Compare with rknpu-py
        diff_cross = np.abs(compiler_output - rk_output)
        max_diff_cross = np.max(diff_cross)
        print(f"  Max diff from rknpu-py: {max_diff_cross:.6f}")

        if max_diff_cross < 0.01:
            print(f"  {C_GREEN}✓{C_END} rknpu-compiler matches rknpu-py")
        else:
            print(f"  {C_RED}✗{C_END} rknpu-compiler differs from rknpu-py")
    else:
        print(f"  {C_YELLOW}!{C_END} No output data captured")
else:
    print(f"  {C_RED}✗{C_END} Execution failed: {result.error}")

print()
print(f"{C_CYAN}{'='*70}{C_END}\n")
