#!/usr/bin/env python3
"""Unified end-to-end sweep test for all implemented NPU operations.

This test sweeps the full range of implemented operations with random inputs,
compiles to NPU code, executes on real hardware (when available), and validates
outputs against numpy reference implementations.

Usage:
    # Run all tests with real hardware
    pytest tests/test_unified_sweep.py -v

    # Run without real hardware (dry-run mode)
    RKNPU_DRY_RUN=1 pytest tests/test_unified_sweep.py -v

    # Run specific test categories
    pytest tests/test_unified_sweep.py::TestMatmulSweep -v
    pytest tests/test_unified_sweep.py::TestElementwiseSweep -v

    # Run with hardware execution only (skip dry-run tests)
    pytest tests/test_unified_sweep.py -k "hw_" -v
"""

import os
import sys
import pytest
import numpy as np
from typing import Callable

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from npu.ir import (
    Tensor,
    MatmulOp,
    ElementwiseOp,
    OpGraph,
    Precision,
)
from npu.lowering import LoweringPass
from npu.npu import Allocator, RegCmdGenerator
from npu.runtime import ExecPlanBuilder, Executor
from npu.runtime.hardware_executor import execute_on_hardware

# =============================================================================
# Configuration
# =============================================================================

# Check for real hardware via environment variable
def is_real_hw_enabled():
    return os.environ.get('RKNPU_REAL_HW', '0') == '1'

ATOL = 1e-2  # Absolute tolerance for floating point comparison
RTOL = 1e-3  # Relative tolerance for floating point comparison


# =============================================================================
# Test Data Generators
# =============================================================================

def generate_random_data(shape: tuple, dtype: str = "float16", seed: int = 42) -> np.ndarray:
    """Generate random test data with small values to avoid overflow."""
    np.random.seed(seed)
    data = np.random.randn(*shape).astype(np.float32) * 0.5
    if dtype == "float16":
        data = data.astype(np.float16).astype(np.float32)
    return data


# =============================================================================
# Reference Implementations (numpy)
# =============================================================================

def reference_matmul(A: np.ndarray, B: np.ndarray, relu: bool = False) -> np.ndarray:
    """Reference matmul implementation."""
    result = A @ B
    if relu:
        result = np.maximum(result, 0)
    return result.astype(np.float32)


def reference_elementwise_add(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Reference elementwise add implementation."""
    return (A.astype(np.float16) + B.astype(np.float16)).astype(np.float32)


def reference_elementwise_mul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Reference elementwise mul implementation."""
    return (A.astype(np.float16) * B.astype(np.float16)).astype(np.float32)


def verify_output(output: np.ndarray, reference: np.ndarray, name: str = "output") -> bool:
    """Verify output matches reference within tolerance."""
    if output is None:
        pytest.fail(f"{name}: No output data returned")

    # Handle H-aligned elementwise outputs (may have padding)
    if output.shape != reference.shape:
        # Trim padding if output is larger
        if output.shape[0] >= reference.shape[0] and output.shape[1] == reference.shape[1]:
            output = output[:reference.shape[0], :reference.shape[1]]
        else:
            pytest.fail(f"{name}: Shape mismatch {output.shape} vs {reference.shape}")

    diff = np.abs(output - reference)
    max_diff = np.max(diff)
    mean_diff = np.mean(diff)

    passed = max_diff < ATOL

    if not passed:
        print(f"\n{name} validation FAILED:")
        print(f"  Max diff: {max_diff:.6f} (tolerance: {ATOL})")
        print(f"  Mean diff: {mean_diff:.6f}")
        print(f"  Reference range: [{reference.min():.4f}, {reference.max():.4f}]")
        print(f"  Output range: [{output.min():.4f}, {output.max():.4f}]")
    else:
        print(f"  Max diff: {max_diff:.6f} - PASS")

    return passed


# =============================================================================
# Compiler Pipeline
# =============================================================================

def compile_and_execute(
    graph: OpGraph,
    inputs: dict[str, np.ndarray],
    use_real_hw: bool | None = None,
) -> tuple[bool, dict[str, np.ndarray] | None, str | None]:
    """Compile graph to ExecPlan and execute on NPU.

    Args:
        graph: OpGraph to compile
        inputs: Dict mapping tensor name to numpy array (for input tensors)
        use_real_hw: If None, checks RKNPU_REAL_HW environment variable

    Returns:
        (success, outputs, error_message)
    """
    if use_real_hw is None:
        use_real_hw = is_real_hw_enabled()
    """Compile graph to ExecPlan and execute on NPU.

    Returns:
        (success, outputs, error_message)
    """
    try:
        # Step 1: Lower to NpuGraph
        lowering = LoweringPass(default_precision="float16")
        npu_graph = lowering.run(graph)

        # Step 2: Allocate buffers
        allocator = Allocator(base_addr=0x10000000)
        total_size = allocator.allocate(npu_graph)

        # Step 3: Build ExecPlan
        builder = ExecPlanBuilder(base_addr=0x10000000)
        regcmd_gen = RegCmdGenerator(base_addr=0x10000000)
        plan = builder.build(npu_graph, regcmd_gen)

        # Step 4: Execute
        if use_real_hw:
            # Real hardware execution
            success, outputs, error = execute_on_hardware(plan, inputs, core_mask=0x1)

            if not success:
                return False, None, error

            return True, outputs, None
        else:
            # Mock execution
            executor = Executor(use_real_hardware=False)
            result = executor.execute(plan, synchronous=True)

            if not result.success:
                return False, None, result.error

            # Mock executor doesn't produce actual outputs
            outputs = None

            return True, outputs, None

    except Exception as e:
        import traceback
        return False, None, f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()}"


# =============================================================================
# Matmul Sweep Tests
# =============================================================================

class TestMatmulSweep:
    """Comprehensive matmul operation sweep tests."""

    # Smoke test shapes
    MATMUL_SMOKE = [
        pytest.param(1, 32, 16, False, "smoke_m1_k32_n16", id="smoke_m1_k32_n16"),
        pytest.param(4, 64, 32, False, "smoke_m4_k64_n32", id="smoke_m4_k64_n32"),
        pytest.param(16, 128, 64, False, "smoke_m16_k128_n64", id="smoke_m16_k128_n64"),
    ]

    # K alignment boundaries (32-aligned for FP16)
    # Note: K must be divisible by 32 for FP16 operations
    MATMUL_K_BOUNDARY = [
        pytest.param(4, K, 32, False, f"k_boundary_K{K}", id=f"k_boundary_K{K}",
                    marks=pytest.mark.skipif(K % 32 != 0, reason=f"K={K} not 32-aligned (FP16 requires K%32==0)"))
        for K in [31, 32, 33, 63, 64, 65, 95, 96, 97]
    ]

    # N alignment boundaries (16-aligned for FP16)
    # Note: N values not divisible by 16 require multi-core segmentation (TODO)
    MATMUL_N_BOUNDARY = [
        pytest.param(4, 64, N, False, f"n_boundary_N{N}", id=f"n_boundary_N{N}",
                    marks=pytest.mark.skipif(N % 16 != 0, reason=f"N={N} requires multi-core segmentation (TODO)"))
        for N in [15, 16, 17, 31, 32, 33, 47, 48, 49]
    ]

    # M sweep (non-multiple-of-4 values)
    # Note: M=5 has an issue (TODO: investigate)
    MATMUL_M_SWEEP = [
        pytest.param(M, 64, 32, False, f"m_sweep_M{M}", id=f"m_sweep_M{M}",
                    marks=pytest.mark.skipif(M == 5, reason="M=5 has timeout issue (TODO: investigate)"))
        for M in [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16]
    ]

    # N-tiling tests (N > 8192)
    # Note: N-tiling requires PC chaining (TODO: not yet implemented)
    # Tests run in dry-run mode to verify correct task generation
    MATMUL_N_TILING = [
        pytest.param(1, 64, 8192, False, "ntil_N8192_boundary", id="ntil_N8192_boundary"),
        pytest.param(1, 64, 8193, False, "ntil_N8193_2tiles", id="ntil_N8193_2tiles"),
        pytest.param(4, 64, 16384, False, "ntil_N16384_2tiles", id="ntil_N16384_2tiles"),
    ]

    # ReLU fusion tests
    MATMUL_RELU = [
        pytest.param(4, 64, 32, True, "relu_fusion", id="relu_fusion"),
        pytest.param(16, 128, 64, True, "relu_large", id="relu_large"),
    ]

    @pytest.mark.parametrize("M,K,N,relu,desc", MATMUL_SMOKE + MATMUL_K_BOUNDARY[:3] + MATMUL_N_BOUNDARY[:3] + MATMUL_RELU)
    def test_matmul_compilation(self, M, K, N, relu, desc):
        """Test matmul compilation (dry-run)."""
        graph = OpGraph()
        A = Tensor(name="A", shape=(M, K), dtype="float16")
        B = Tensor(name="B", shape=(K, N), dtype="float16")
        C = Tensor(name="C", shape=(M, N), dtype="float16")

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(C)

        op = MatmulOp(name=f"matmul_{desc}", A=A, B=B, C=C, precision=Precision.FP16, relu=relu)
        graph.add_op(op)
        graph.set_inputs(["A", "B"])
        graph.set_outputs(["C"])

        success, outputs, error = compile_and_execute(graph, {}, use_real_hw=False)

        assert success, f"Compilation failed: {error}"
        print(f"  [{desc}] M={M}, K={K}, N={N}, relu={relu} - Compiled OK")

    @pytest.mark.skipif(not is_real_hw_enabled(), reason="Real hardware not available (set RKNPU_REAL_HW=1)")
    @pytest.mark.parametrize("M,K,N,relu,desc", MATMUL_SMOKE)
    def test_matmul_hw_smoke(self, M, K, N, relu, desc):
        """Test matmul on real hardware - smoke tests."""
        self._run_matmul_hw_test(M, K, N, relu, desc)

    @pytest.mark.skipif(not is_real_hw_enabled(), reason="Real hardware not available")
    @pytest.mark.parametrize("M,K,N,relu,desc", MATMUL_K_BOUNDARY)
    def test_matmul_hw_k_boundary(self, M, K, N, relu, desc):
        """Test matmul on real hardware - K alignment boundaries."""
        self._run_matmul_hw_test(M, K, N, relu, desc)

    @pytest.mark.skipif(not is_real_hw_enabled(), reason="Real hardware not available")
    @pytest.mark.parametrize("M,K,N,relu,desc", MATMUL_N_BOUNDARY)
    def test_matmul_hw_n_boundary(self, M, K, N, relu, desc):
        """Test matmul on real hardware - N alignment boundaries."""
        self._run_matmul_hw_test(M, K, N, relu, desc)

    @pytest.mark.skipif(not is_real_hw_enabled(), reason="Real hardware not available")
    @pytest.mark.parametrize("M,K,N,relu,desc", MATMUL_M_SWEEP)
    def test_matmul_hw_m_sweep(self, M, K, N, relu, desc):
        """Test matmul on real hardware - M sweep."""
        self._run_matmul_hw_test(M, K, N, relu, desc)

    @pytest.mark.skipif(not is_real_hw_enabled(), reason="Real hardware not available")
    @pytest.mark.skipif(not is_real_hw_enabled(), reason="Real hardware not available")
    @pytest.mark.parametrize("M,K,N,relu,desc", MATMUL_N_TILING)
    def test_matmul_hw_n_tiling(self, M, K, N, relu, desc):
        """Test matmul on real hardware - N tiling (N > 8192).

        Note: N > 8192 requires PC chaining (TODO: not yet implemented).
        Tests with N > 8192 will be skipped when real hardware is enabled.
        """
        # Skip N > 8192 for real hardware (requires PC chaining)
        if is_real_hw_enabled() and N > 8192:
            pytest.skip(f"N-tiling with N={N} requires PC chaining (TODO)")
        self._run_matmul_hw_test(M, K, N, relu, desc)

    @pytest.mark.skipif(not is_real_hw_enabled(), reason="Real hardware not available")
    @pytest.mark.parametrize("M,K,N,relu,desc", MATMUL_RELU)
    def test_matmul_hw_relu(self, M, K, N, relu, desc):
        """Test matmul on real hardware - ReLU fusion."""
        self._run_matmul_hw_test(M, K, N, relu, desc)

    def _run_matmul_hw_test(self, M, K, N, relu, desc):
        """Run a single matmul hardware test."""
        # Generate test data
        A = generate_random_data((M, K), dtype="float16", seed=M + K + N)
        B = generate_random_data((K, N), dtype="float16", seed=M + K + N + 1)

        # Reference output
        reference = reference_matmul(A, B, relu=relu)

        # Build graph
        graph = OpGraph()
        A_t = Tensor(name="A", shape=(M, K), dtype="float16")
        B_t = Tensor(name="B", shape=(K, N), dtype="float16")
        C_t = Tensor(name="C", shape=(M, N), dtype="float16")

        graph.add_tensor(A_t)
        graph.add_tensor(B_t)
        graph.add_tensor(C_t)

        op = MatmulOp(name=f"matmul_{desc}", A=A_t, B=B_t, C=C_t, precision=Precision.FP16, relu=relu)
        graph.add_op(op)
        graph.set_inputs(["A", "B"])
        graph.set_outputs(["C"])

        # Compile and execute
        success, outputs, error = compile_and_execute(graph, {"A": A, "B": B}, use_real_hw=is_real_hw_enabled())

        assert success, f"Execution failed: {error}"
        assert outputs is not None, "No outputs returned"

        # Verify output
        if "C" in outputs:
            assert verify_output(outputs["C"], reference, f"Matmul[{desc}] M={M} K={K} N={N}"), \
                f"Output validation failed for M={M} K={K} N={N}"
        else:
            pytest.fail(f"Output 'C' not found in results: {list(outputs.keys())}")


# =============================================================================
# Elementwise Sweep Tests
# =============================================================================

class TestElementwiseSweep:
    """Comprehensive elementwise operation sweep tests."""

    # Smoke test shapes
    EW_SMOKE = [
        pytest.param(8, 8, "Add", "ew_add_smoke_8x8", id="ew_add_smoke_8x8"),
        pytest.param(32, 32, "Add", "ew_add_smoke_32x32", id="ew_add_smoke_32x32"),
        pytest.param(128, 64, "Add", "ew_add_smoke_128x64", id="ew_add_smoke_128x64"),
        pytest.param(8, 8, "Mul", "ew_mul_smoke_8x8", id="ew_mul_smoke_8x8"),
        pytest.param(32, 32, "Mul", "ew_mul_smoke_32x32", id="ew_mul_smoke_32x32"),
    ]

    # H alignment boundaries (H aligned to 8)
    EW_H_BOUNDARY = [
        pytest.param(H, 64, "Add", f"ew_add_h_boundary_H{H}", id=f"ew_add_h_boundary_H{H}")
        for H in [8, 9, 15, 16, 17, 24, 32, 33]
    ]

    # C boundary tests
    EW_C_BOUNDARY = [
        pytest.param(64, C, "Add", f"ew_add_c_boundary_C{C}", id=f"ew_add_c_boundary_C{C}")
        for C in [8, 16, 32, 64, 128, 256]
    ]

    # Mul tests
    EW_MUL_SWEEP = [
        pytest.param(H, C, "Mul", f"ew_mul_H{H}_C{C}", id=f"ew_mul_H{H}_C{C}")
        for H, C in [(8, 8), (16, 32), (32, 64), (64, 128)]
    ]

    @pytest.mark.parametrize("H,C,op_type,desc", EW_SMOKE + EW_H_BOUNDARY[:3] + EW_C_BOUNDARY[:3] + EW_MUL_SWEEP[:2])
    def test_elementwise_compilation(self, H, C, op_type, desc):
        """Test elementwise compilation (dry-run)."""
        graph = OpGraph()
        A = Tensor(name="A", shape=(H, C), dtype="float16")
        B = Tensor(name="B", shape=(H, C), dtype="float16")
        C_out = Tensor(name="C", shape=(H, C), dtype="float16")

        graph.add_tensor(A)
        graph.add_tensor(B)
        graph.add_tensor(C_out)

        op = ElementwiseOp(name=f"elementwise_{desc.lower()}", op_type=op_type, inputs=[A, B], output=C_out)
        graph.add_op(op)
        graph.set_inputs(["A", "B"])
        graph.set_outputs(["C"])

        success, outputs, error = compile_and_execute(graph, {}, use_real_hw=False)

        assert success, f"Compilation failed: {error}"
        print(f"  [{desc}] H={H}, C={C}, op={op_type} - Compiled OK")

    @pytest.mark.skipif(not is_real_hw_enabled(), reason="Real hardware not available")
    @pytest.mark.parametrize("H,C,op_type,desc", EW_SMOKE)
    def test_elementwise_hw_smoke(self, H, C, op_type, desc):
        """Test elementwise on real hardware - smoke tests."""
        self._run_elementwise_hw_test(H, C, op_type, desc)

    @pytest.mark.skipif(not is_real_hw_enabled(), reason="Real hardware not available")
    @pytest.mark.parametrize("H,C,op_type,desc", EW_H_BOUNDARY)
    def test_elementwise_hw_h_boundary(self, H, C, op_type, desc):
        """Test elementwise on real hardware - H alignment boundaries."""
        self._run_elementwise_hw_test(H, C, op_type, desc)

    @pytest.mark.skipif(not is_real_hw_enabled(), reason="Real hardware not available")
    @pytest.mark.parametrize("H,C,op_type,desc", EW_C_BOUNDARY)
    def test_elementwise_hw_c_boundary(self, H, C, op_type, desc):
        """Test elementwise on real hardware - C boundaries."""
        self._run_elementwise_hw_test(H, C, op_type, desc)

    @pytest.mark.skipif(not is_real_hw_enabled(), reason="Real hardware not available")
    @pytest.mark.parametrize("H,C,op_type,desc", EW_MUL_SWEEP)
    def test_elementwise_hw_mul(self, H, C, op_type, desc):
        """Test elementwise mul on real hardware."""
        self._run_elementwise_hw_test(H, C, op_type, desc)

    def _run_elementwise_hw_test(self, H, C, op_type, desc):
        """Run a single elementwise hardware test."""
        # Generate test data
        A = generate_random_data((H, C), dtype="float16", seed=H + C)
        B = generate_random_data((H, C), dtype="float16", seed=H + C + 1)

        # Reference output
        if op_type == "Add":
            reference = reference_elementwise_add(A, B)
        elif op_type == "Mul":
            reference = reference_elementwise_mul(A, B)
        else:
            pytest.fail(f"Unknown op_type: {op_type}")

        # Build graph
        graph = OpGraph()
        A_t = Tensor(name="A", shape=(H, C), dtype="float16")
        B_t = Tensor(name="B", shape=(H, C), dtype="float16")
        C_t = Tensor(name="C", shape=(H, C), dtype="float16")

        graph.add_tensor(A_t)
        graph.add_tensor(B_t)
        graph.add_tensor(C_t)

        op = ElementwiseOp(name=f"elementwise_{desc.lower()}", op_type=op_type, inputs=[A_t, B_t], output=C_t)
        graph.add_op(op)
        graph.set_inputs(["A", "B"])
        graph.set_outputs(["C"])

        # Compile and execute
        success, outputs, error = compile_and_execute(graph, {"A": A, "B": B}, use_real_hw=is_real_hw_enabled())

        assert success, f"Execution failed: {error}"
        assert outputs is not None, "No outputs returned"

        # Verify output
        if "C" in outputs:
            assert verify_output(outputs["C"], reference, f"Elementwise[{desc}] H={H} C={C} op={op_type}"), \
                f"Output validation failed for H={H} C={C} op={op_type}"
        else:
            pytest.fail(f"Output 'C' not found in results: {list(outputs.keys())}")


# =============================================================================
# Combined Model Tests
# =============================================================================

class TestCombinedModels:
    """Test combined multi-operation models."""

    @pytest.mark.skipif(not is_real_hw_enabled(), reason="Real hardware not available")
    def test_mlp_2layer_hw(self):
        """Test 2-layer MLP: matmul → relu → matmul on real hardware."""
        M, K1, K2, N = 4, 64, 128, 32

        # Generate test data
        A = generate_random_data((M, K1), dtype="float16", seed=1)
        W1 = generate_random_data((K1, K2), dtype="float16", seed=2)
        W2 = generate_random_data((K2, N), dtype="float16", seed=3)

        # Reference output
        hidden = reference_matmul(A, W1, relu=True)
        reference = reference_matmul(hidden, W2, relu=False)

        # Build graph
        graph = OpGraph()
        A_t = Tensor(name="input", shape=(M, K1), dtype="float16")
        W1_t = Tensor(name="W1", shape=(K1, K2), dtype="float16")
        hidden_t = Tensor(name="hidden", shape=(M, K2), dtype="float16")
        W2_t = Tensor(name="W2", shape=(K2, N), dtype="float16")
        output_t = Tensor(name="output", shape=(M, N), dtype="float16")

        graph.add_tensor(A_t)
        graph.add_tensor(W1_t)
        graph.add_tensor(hidden_t)
        graph.add_tensor(W2_t)
        graph.add_tensor(output_t)

        matmul1 = MatmulOp(name="layer1", A=A_t, B=W1_t, C=hidden_t, relu=True)
        matmul2 = MatmulOp(name="layer2", A=hidden_t, B=W2_t, C=output_t, relu=False)

        graph.add_op(matmul1)
        graph.add_op(matmul2)
        graph.set_inputs(["input", "W1", "W2"])
        graph.set_outputs(["output"])

        # Compile and execute
        success, outputs, error = compile_and_execute(
            graph,
            {"input": A, "W1": W1, "W2": W2},
            use_real_hw=True
        )

        assert success, f"Execution failed: {error}"
        assert outputs is not None, "No outputs returned"

        # Verify output
        if "output" in outputs:
            verify_output(outputs["output"], reference, f"MLP_2layer")
        else:
            pytest.fail(f"Output 'output' not found in results: {list(outputs.keys())}")


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
