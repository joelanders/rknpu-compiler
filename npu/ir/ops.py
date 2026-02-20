# SPDX-License-Identifier: GPL-3.0-or-later
"""Operation definitions for the intermediate representation.

Ops represent high-level operations matched from ONNX nodes. They capture
the semantic intent (matmul, elementwise, etc.) without NPU-specific details.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from .tensors import Tensor


class Precision:
    """Data type precision for operations."""
    FP32 = "float32"
    FP16 = "float16"
    INT8 = "int8"
    INT16 = "int16"


# =============================================================================
# Op Base Class
# =============================================================================

class Op(ABC):
    """Abstract base class for operations in the graph.

    Ops are high-level, model-specific representations derived from ONNX nodes
    via pattern matching. They capture semantic intent without NPU-specific
    details like register commands or DMA addresses.

    Subclasses implement specific operation types (MatmulOp, ElementwiseOp, etc.)
    and provide the to_task() method to lower to NPU-specific AbstractTasks.
    """

    def __init__(self, name: str, inputs: list[Tensor], outputs: list[Tensor]):
        """
        Args:
            name: Unique operation name
            inputs: List of input tensors
            outputs: List of output tensors
        """
        self.name = name
        self.inputs = inputs
        self.outputs = outputs

        # Update tensor connections
        for tensor in inputs:
            tensor.add_consumer(self)
        for tensor in outputs:
            tensor.set_producer(self)

    @abstractmethod
    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask | list[AbstractTask]':
        """Lower this Op to an AbstractTask (or list of tasks).

        Args:
            ctx: Compiler context (configuration, metadata, etc.)

        Returns:
            AbstractTask for NPU execution, or list of AbstractTasks for
            ops that require multiple tasks (e.g., N-tiling for matmul).

        Raises:
            NotImplementedError: If lowering not implemented for this op
        """
        pass

    def __repr__(self) -> str:
        """String representation."""
        return f"{self.__class__.__name__}({self.name})"


# =============================================================================
# Matrix Multiplication Operations
# =============================================================================

@dataclass
class MatmulOp(Op):
    """Matrix multiplication operation: C = A @ B + C (optional bias).

    Supports both standard matrix multiplication and convolution (which is
    implemented as 1x1 convolution in NPU).

    Attributes:
        name: Operation name
        A: Left operand tensor (shape: [M, K])
        B: Right operand tensor (shape: [K, N])
        C: Output tensor (shape: [M, N])
        relu: Whether to apply ReLU activation
        precision: Data type precision
    """
    name: str
    A: Tensor
    B: Tensor
    C: Tensor
    relu: bool = False
    precision: str = Precision.FP16
    bias: Tensor | None = None

    def __post_init__(self):
        inputs = [self.A, self.B]
        if self.bias is not None:
            inputs.append(self.bias)
        Op.__init__(self, self.name, inputs, [self.C])

    @property
    def M(self) -> int:
        """Batch size × sequence length (output rows)."""
        return self.A.shape[0]

    @property
    def K(self) -> int:
        """Inner dimension (must match)."""
        return self.A.shape[1]

    @property
    def N(self) -> int:
        """Output columns / features."""
        return self.B.shape[1]

    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask | list[AbstractTask]':
        """Lower to AbstractMatmulTask(s).

        Returns a single task for small M/N, or multiple tasks for:
        - N > 8192 (N-tiling)
        - M_padded + 1 > 1023 (M-tiling, 10-bit register limit)
        When bias is set, appends an EW Add task.
        """
        from npu.backend.abstract import AbstractMatmulTask, AbstractElementwiseTask
        from npu.backend.alignment import pad_m as _pad_m, align_up as _align_up

        # NPU_MAX_N_PER_SUBMIT = 8192 (from rknpu-py hardware limits)
        MAX_N_PER_TILE = 8192
        # feature_grains 10-bit limit: Mp + 1 <= 1023
        MAX_M = 1020  # largest multiple of 4 where pad_m(M) + 1 <= 1023

        # Check if M-tiling is needed
        Mp = _pad_m(self.M)
        needs_m_tiling = Mp + 1 > 1023

        # Also check CBUF capacity (same as Conv2D 1x1 path)
        from npu.backend.regcmd_gen import compute_m_tile
        K_eff = _align_up(self.K, 32)
        m_tile_cbuf = compute_m_tile(K_eff, Mp)
        if m_tile_cbuf < Mp:
            needs_m_tiling = True
        # Always use the minimum of register limit and CBUF limit
        MAX_M = min(MAX_M, m_tile_cbuf) if m_tile_cbuf > 0 else MAX_M

        # INT8 matmul output is always INT32 — hardware does not support
        # INT32→FP16 DPU conversion (causes NPU timeout).
        use_output_fp16 = self.precision != "int8"

        if needs_m_tiling:
            # M-tiling: split along M dimension
            tasks = []
            m_offset = 0
            tile_idx = 0

            while m_offset < self.M:
                M_tile = min(MAX_M, self.M - m_offset)
                task = AbstractMatmulTask(
                    op_name=f"{self.name}_mtile{tile_idx}",
                    M=self.M,
                    K=self.K,
                    N=self.N,
                    precision=self.precision,
                    relu=self.relu,
                    M_tile=M_tile,
                    is_mtile=True,
                    m_offset=m_offset,
                    output_fp16=use_output_fp16,
                )
                tasks.append(task)
                m_offset += M_tile
                tile_idx += 1
        elif self.N <= MAX_N_PER_TILE:
            compute_task = AbstractMatmulTask(
                op_name=self.name,
                M=self.M,
                K=self.K,
                N=self.N,
                precision=self.precision,
                relu=self.relu,
                N_tile=None,
                is_ntile=False,
                n_offset=0,
                output_fp16=use_output_fp16,
            )
            tasks = [compute_task]
        else:
            # N-tiling case: N > 8192 - create multiple tasks
            tasks = []
            n_offset = 0
            tile_idx = 0

            while n_offset < self.N:
                # Calculate tile size (max 8192)
                N_tile = min(self.N - n_offset, MAX_N_PER_TILE)

                # Create task for this tile
                task = AbstractMatmulTask(
                    op_name=f"{self.name}_tile{tile_idx}",
                    M=self.M,
                    K=self.K,
                    N=self.N,  # Original full N
                    precision=self.precision,
                    relu=self.relu,
                    N_tile=N_tile,
                    is_ntile=True,
                    n_offset=n_offset,
                    output_fp16=use_output_fp16,
                )
                tasks.append(task)

                # Move to next tile
                n_offset += N_tile
                tile_idx += 1

        # Bias addition task (EW Add in-place)
        if self.bias is not None:
            bias_task = AbstractElementwiseTask(
                op_name=f"{self.name}_bias",
                op_type="Add",
                n_inputs=2,
                shape=self.C.shape,
            )
            # Annotate with per-task tensor connections for the lowering pass.
            # The bias EW task reads from the compute output and the bias vector,
            # and writes back to the compute output (in-place).
            bias_task._ir_inputs = [self.C, self.bias]
            bias_task._ir_outputs = [self.C]
            tasks.append(bias_task)

        return tasks if len(tasks) > 1 else tasks[0]

    def __repr__(self) -> str:
        """String representation with dimensions."""
        act = "ReLU" if self.relu else "linear"
        return f"MatmulOp({self.name}, M={self.M}, K={self.K}, N={self.N}, {act})"


# =============================================================================
# Elementwise Operations
# =============================================================================

@dataclass
class ElementwiseOp(Op):
    """Elementwise operation (applied pointwise to tensor(s)).

    Supports unary (Sigmoid, Tanh, ReLU) and binary (Add, Mul, Sub, Div) ops.

    Attributes:
        name: Operation name
        op_type: Type of elementwise operation
        inputs: Input tensors (1 for unary, 2 for binary)
        output: Output tensor (same shape as inputs)
    """
    name: str
    op_type: str  # e.g., "Add", "Mul", "Sigmoid", "Tanh", "ReLU"
    inputs: list[Tensor]
    output: Tensor

    def __post_init__(self):
        # Call parent init with our attributes
        Op.__init__(self, self.name, self.inputs, [self.output])

    @property
    def shape(self) -> tuple[int, ...]:
        """Output shape (same as input shapes)."""
        return self.output.shape

    @property
    def n_inputs(self) -> int:
        """Number of inputs (1 for unary, 2 for binary)."""
        return len(self.inputs)

    @property
    def is_unary(self) -> bool:
        """Whether this is a unary operation."""
        return self.n_inputs == 1

    @property
    def is_binary(self) -> bool:
        """Whether this is a binary operation."""
        return self.n_inputs == 2

    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask':
        """Lower to NPU EW task when supported, else CPU fallback."""
        from npu.backend.abstract import AbstractElementwiseTask, AbstractCpuTask

        op_type_l = self.op_type.lower()
        # Current EW regcmd supports only Add/Mul.
        if op_type_l in ("add", "mul") and self.n_inputs == 2:
            return AbstractElementwiseTask(
                op_name=self.name,
                op_type=self.op_type,
                n_inputs=self.n_inputs,
                shape=self.shape,
            )

        cpu_map = {
            "sub": "sub",
            "div": "div",
            "relu": "relu",
            "tanh": "tanh",
            "sigmoid": "sigmoid",
        }
        cpu_op = cpu_map.get(op_type_l, op_type_l)
        return AbstractCpuTask(
            op_name=self.name,
            cpu_op=cpu_op,
            op_params={},
            input_shapes=[t.shape for t in self.inputs],
            output_shapes=[self.output.shape],
        )

    def __repr__(self) -> str:
        """String representation with op type and shape."""
        shape_str = "×".join(str(d) for d in self.shape)
        return f"ElementwiseOp({self.name}, {self.op_type}, shape=[{shape_str}])"


# =============================================================================
# Reduction Operations
# ==============================================================================

@dataclass
class ReduceMeanOp(Op):
    """ReduceMean operation (computes mean over specified axis).

    Rockchip accelerates this: 16,645 RegCmds, 2 tasks for large operations.
    Uses special DPU reduction modes.

    Attributes:
        name: Operation name
        input: Input tensor
        output: Output tensor (reduced shape)
        axes: Axes to reduce over
        keepdims: Whether to keep reduced dimensions
    """
    name: str
    input: Tensor
    output: Tensor
    axes: tuple[int, ...]
    keepdims: bool = True

    def __post_init__(self):
        Op.__init__(self, self.name, [self.input], [self.output])

    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask':
        """Lower to AbstractReduceMeanTask."""
        from npu.backend.abstract import AbstractReduceMeanTask
        return AbstractReduceMeanTask(
            op_name=self.name,
            shape=self.input.shape,
            axes=self.axes,
            keepdims=self.keepdims,
        )


@dataclass
class ReduceSumOp(Op):
    """ReduceSum operation (CPU fallback)."""
    name: str
    input: Tensor
    output: Tensor
    axes: tuple[int, ...]
    keepdims: bool = True

    def __post_init__(self):
        Op.__init__(self, self.name, [self.input], [self.output])

    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask':
        from npu.backend.abstract import AbstractCpuTask
        return AbstractCpuTask(
            op_name=self.name,
            cpu_op='reducesum',
            op_params={'axes': list(self.axes), 'keepdims': self.keepdims},
            input_shapes=[self.input.shape],
            output_shapes=[self.output.shape],
        )


@dataclass
class ShapeOp(Op):
    """Shape operation (CPU fallback)."""
    name: str
    input: Tensor
    output: Tensor

    def __post_init__(self):
        Op.__init__(self, self.name, [self.input], [self.output])

    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask':
        from npu.backend.abstract import AbstractCpuTask
        return AbstractCpuTask(
            op_name=self.name,
            cpu_op='shape',
            op_params={},
            input_shapes=[self.input.shape],
            output_shapes=[self.output.shape],
        )


# =============================================================================
# Normalization Helpers
# =============================================================================

def _make_matmul_tiles(name, M_full, K_mm, N_mm, ir_inputs, ir_outputs):
    """Create M-tiled matmul tasks for normalization decompositions.

    Large M dimensions that exceed CBUF capacity are split into tiles.
    Each tile operates on a contiguous M-row slice and writes to the
    same output buffer at the appropriate offset.

    Args:
        name: Base name for the task(s)
        M_full: Total number of rows
        K_mm: Matmul K dimension
        N_mm: Matmul N dimension
        ir_inputs: [input_tensor, weight_tensor] for _ir_inputs wiring
        ir_outputs: [output_tensor] for _ir_outputs wiring

    Returns:
        List of AbstractMatmulTask (1 if no tiling needed, >1 otherwise)
    """
    from npu.backend.abstract import AbstractMatmulTask
    from npu.backend.alignment import pad_m as _pad_m, align_up as _align_up
    from npu.backend.regcmd_gen import compute_m_tile

    MAX_M_REG = 1020  # largest multiple of 4 where pad_m(M)+1 <= 1023
    K_eff = _align_up(K_mm, 32)
    Mp = _pad_m(M_full)
    m_tile_cbuf = compute_m_tile(K_eff, Mp)
    MAX_M_EFF = min(MAX_M_REG, m_tile_cbuf) if m_tile_cbuf > 0 else MAX_M_REG
    needs_tiling = Mp + 1 > 1023 or M_full > m_tile_cbuf

    if not needs_tiling:
        t = AbstractMatmulTask(op_name=name, M=M_full, K=K_mm, N=N_mm)
        t._ir_inputs = list(ir_inputs)
        t._ir_outputs = list(ir_outputs)
        return [t]

    tiles = []
    m_off = 0
    idx = 0
    while m_off < M_full:
        tile_m = min(MAX_M_EFF, M_full - m_off)
        t = AbstractMatmulTask(
            op_name=f"{name}_mtile{idx}",
            M=M_full, K=K_mm, N=N_mm,
            M_tile=tile_m, is_mtile=True, m_offset=m_off,
            output_fp16=True,
        )
        t._ir_inputs = list(ir_inputs)
        t._ir_outputs = list(ir_outputs)
        tiles.append(t)
        m_off += tile_m
        idx += 1
    return tiles


# =============================================================================
# Normalization Operations
# ==============================================================================

@dataclass
class LayerNormOp(Op):
    """Layer normalization operation.

    Rockchip accelerates this: 5,285 RegCmds, 18 tasks.
    Composed of: ReduceMean → Sub → Mul → Add → Sqrt → Div → Mul → Add

    Formula: output = (x - mean) / sqrt(var + eps) * weight + bias
    where var = E[(x - mean)^2]

    Attributes:
        name: Operation name
        input: Input tensor
        output: Output tensor
        normalized_shape: Shape of dimensions to normalize over (usually last N dims)
        weight: Scale/weight parameter (gamma)
        bias: Shift/bias parameter (beta)
        eps: Small constant for numerical stability
    """
    name: str
    input: Tensor
    output: Tensor
    normalized_shape: tuple[int, ...]
    weight: Tensor | None
    bias: Tensor | None
    eps: float = 1e-5

    def __post_init__(self):
        inputs = [self.input]
        if self.weight is not None:
            inputs.append(self.weight)
        if self.bias is not None:
            inputs.append(self.bias)
        Op.__init__(self, self.name, inputs, [self.output])

    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask | list[AbstractTask]':
        """Lower LayerNorm to NPU task decomposition.

        For 2D input [M, K] with weight and bias, decomposes into:
          1. MatMul: neg_mean = x @ W_neg_mean      (W_neg_mean = -1/K)
          2. MatMul: neg_mean_tiled = neg_mean @ W_tile  (broadcast [M,16]→[M,K])
          3. EW Add: centered = x + neg_mean_tiled
          4. EW Mul: sq = centered * centered
          5. MatMul: var = sq @ W_pos_mean            (W_pos_mean = 1/K)
          6. CPU:    inv_std = rsqrt(var)              ([M,16] → [M,16])
          7. MatMul: inv_std_tiled = inv_std @ W_tile  (broadcast [M,16]→[M,K])
          8. EW Mul: normed = centered * inv_std_tiled
          9. EW Mul: scaled = normed * weight_tiled    (pre-tiled constant)
         10. EW Add: output = scaled + bias_tiled      (pre-tiled constant)

        CPU rsqrt operates on tiny [M, 16] tensors (~0.1ms). The matmul
        broadcasts keep data in NPU tiled format without CPU scatter overhead.

        Falls back to CPU for non-2D inputs or missing weight/bias.
        """
        import numpy as np
        from npu.backend.abstract import (AbstractElementwiseTask,
                                       AbstractCpuTask)


        # Fall back to CPU for non-2D, missing weight/bias, or K not 32-aligned
        # (K must be 32-aligned so matmul and EW ops use the same buffer layout)
        can_decompose = (
            len(self.input.shape) == 2
            and self.weight is not None
            and self.bias is not None
            and self.input.shape[1] % 32 == 0
        )
        if not can_decompose:
            inputs_shapes = [self.input.shape]
            if self.weight is not None:
                inputs_shapes.append(self.weight.shape)
            if self.bias is not None:
                inputs_shapes.append(self.bias.shape)
            return AbstractCpuTask(
                op_name=self.name,
                cpu_op='layer_norm',
                op_params={'eps': self.eps, 'normalized_shape': list(self.normalized_shape)},
                input_shapes=inputs_shapes,
                output_shapes=[self.output.shape],
            )

        M, K = self.input.shape
        N_reduce = 16  # Reduction output channels (matches matmul N alignment)
        pfx = self.name

        # --- Create intermediate IR tensors ---
        neg_mean_t = Tensor(f"{pfx}_neg_mean", (M, N_reduce), "float16")
        neg_mean_tiled_t = Tensor(f"{pfx}_neg_mean_tiled", (M, K), "float16")
        centered_t = Tensor(f"{pfx}_centered", (M, K), "float16")
        sq_t = Tensor(f"{pfx}_sq", (M, K), "float16")
        var_t = Tensor(f"{pfx}_var", (M, N_reduce), "float16")
        inv_std_t = Tensor(f"{pfx}_inv_std", (M, N_reduce), "float16")
        inv_std_tiled_t = Tensor(f"{pfx}_inv_std_tiled", (M, K), "float16")
        normed_t = Tensor(f"{pfx}_normed", (M, K), "float16")
        scaled_t = Tensor(f"{pfx}_scaled", (M, K), "float16")

        # --- Create constant weight tensors ---
        w_neg_mean_t = Tensor(f"{pfx}_w_neg_mean", (K, N_reduce), "float16")
        w_pos_mean_t = Tensor(f"{pfx}_w_pos_mean", (K, N_reduce), "float16")
        # W_tile broadcasts [M, 16] → [M, K] via matmul: out = in @ W_tile
        # Since all 16 input values per row are identical, column sum = 1 gives
        # the correct broadcast. Use 1/N_reduce so sum_j(W[j,k]) = 1.
        w_tile_t = Tensor(f"{pfx}_w_tile", (N_reduce, K), "float16")
        weight_tiled_t = Tensor(f"{pfx}_weight_tiled", (M, K), "float16")
        bias_tiled_t = Tensor(f"{pfx}_bias_tiled", (M, K), "float16")

        # --- Store derived weight data/specs on the lowering context ---
        if hasattr(ctx, 'npu_graph'):
            npu_graph = ctx.npu_graph
            # Constants computed from K alone
            npu_graph.derived_weights[w_neg_mean_t.name] = np.full(
                (K, N_reduce), -1.0 / K, dtype=np.float16)
            npu_graph.derived_weights[w_pos_mean_t.name] = np.full(
                (K, N_reduce), 1.0 / K, dtype=np.float16)
            # Tile matrix: [N_reduce, K] with all entries = 1/N_reduce
            # (1/16 is exact in FP16, so column sum = 16 * 1/16 = 1.0 exactly)
            npu_graph.derived_weights[w_tile_t.name] = np.full(
                (N_reduce, K), 1.0 / N_reduce, dtype=np.float16)
            # Row-broadcast specs: tile gamma/beta [K] → [M, K]
            npu_graph.derived_weights[weight_tiled_t.name] = {
                'source': self.weight.name, 'op': 'row_broadcast', 'M': M, 'K': K,
            }
            npu_graph.derived_weights[bias_tiled_t.name] = {
                'source': self.bias.name, 'op': 'row_broadcast', 'M': M, 'K': K,
            }

        # --- Build task list ---
        tasks = []

        # Task 1: neg_mean = x @ W_neg_mean (M-tiled if needed)
        tasks.extend(_make_matmul_tiles(
            f"{pfx}_matmul_neg_mean", M, K, N_reduce,
            [self.input, w_neg_mean_t], [neg_mean_t]))

        # Task 2: neg_mean_tiled = neg_mean @ W_tile (broadcast [M,16]→[M,K])
        tasks.extend(_make_matmul_tiles(
            f"{pfx}_tile_neg_mean", M, N_reduce, K,
            [neg_mean_t, w_tile_t], [neg_mean_tiled_t]))

        # Task 3: centered = x + neg_mean_tiled
        t3 = AbstractElementwiseTask(
            op_name=f"{pfx}_center", op_type="Add", n_inputs=2, shape=(M, K))
        t3._ir_inputs = [self.input, neg_mean_tiled_t]
        t3._ir_outputs = [centered_t]
        tasks.append(t3)

        # Task 3b: centered_s = centered / LN_SCALE.  Squaring a value above 256
        # overflows FP16, and transformer residual streams have outliers well past
        # that (Whisper's encoder reaches ~640).  The scale cancels:
        # normed = (c/s) * rsqrt(var/s^2 + eps/s^2) = c * rsqrt(var + eps).
        LN_SCALE = 16.0
        inv_scale_t = Tensor(f"{pfx}_inv_scale", (M, K), "float16")
        npu_graph.derived_weights[inv_scale_t.name] = {
            'data': np.full((M, K), 1.0 / LN_SCALE, dtype=np.float16),
            'feature_layout': True,
        }
        centered_s_t = Tensor(f"{pfx}_centered_s", (M, K), "float16")
        t3b = AbstractElementwiseTask(
            op_name=f"{pfx}_center_scale", op_type="Mul", n_inputs=2, shape=(M, K))
        t3b._ir_inputs = [centered_t, inv_scale_t]
        t3b._ir_outputs = [centered_s_t]
        tasks.append(t3b)

        # Task 4: sq = centered_s * centered_s
        t4 = AbstractElementwiseTask(
            op_name=f"{pfx}_square", op_type="Mul", n_inputs=2, shape=(M, K))
        t4._ir_inputs = [centered_s_t, centered_s_t]
        t4._ir_outputs = [sq_t]
        tasks.append(t4)

        # Task 5: var = sq @ W_pos_mean (M-tiled if needed)
        tasks.extend(_make_matmul_tiles(
            f"{pfx}_matmul_var", M, K, N_reduce,
            [sq_t, w_pos_mean_t], [var_t]))

        # Task 6 (CPU): inv_std = rsqrt(var + eps)  [M, 16] → [M, 16]
        t6 = AbstractCpuTask(
            op_name=f"{pfx}_rsqrt",
            cpu_op='rsqrt',
            op_params={'eps': self.eps / (LN_SCALE * LN_SCALE)},
            input_shapes=[(M, N_reduce)],
            output_shapes=[(M, N_reduce)],
        )
        t6._ir_inputs = [var_t]
        t6._ir_outputs = [inv_std_t]
        tasks.append(t6)

        # Task 7: inv_std_tiled = inv_std @ W_tile (broadcast [M,16]→[M,K])
        tasks.extend(_make_matmul_tiles(
            f"{pfx}_tile_inv_std", M, N_reduce, K,
            [inv_std_t, w_tile_t], [inv_std_tiled_t]))

        # Task 8: normed = centered * inv_std_tiled
        t8 = AbstractElementwiseTask(
            op_name=f"{pfx}_norm_mul", op_type="Mul", n_inputs=2, shape=(M, K))
        t8._ir_inputs = [centered_s_t, inv_std_tiled_t]
        t8._ir_outputs = [normed_t]
        tasks.append(t8)

        # Task 9: scaled = normed * weight_tiled
        t9 = AbstractElementwiseTask(
            op_name=f"{pfx}_scale_mul", op_type="Mul", n_inputs=2, shape=(M, K))
        t9._ir_inputs = [normed_t, weight_tiled_t]
        t9._ir_outputs = [scaled_t]
        tasks.append(t9)

        # Task 10: output = scaled + bias_tiled
        t10 = AbstractElementwiseTask(
            op_name=f"{pfx}_bias_add", op_type="Add", n_inputs=2, shape=(M, K))
        t10._ir_inputs = [scaled_t, bias_tiled_t]
        t10._ir_outputs = [self.output]
        tasks.append(t10)

        return tasks


@dataclass
class RMSNormOp(Op):
    """RMSNorm operation.

    Formula: output = input / sqrt(mean(input^2) + eps) * weight
    """
    name: str
    input: Tensor
    weight: Tensor
    output: Tensor
    eps: float = 1e-5
    axis: int = -1

    def __post_init__(self):
        Op.__init__(self, self.name, [self.input, self.weight], [self.output])

    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask | list[AbstractTask]':
        """Lower RMSNorm to NPU task decomposition.

        For 2D input [M, K] with K % 32 == 0, decomposes into:
          0. EW Mul: x_ps = x * prescale            (prescale = 1/S, prevents FP16 overflow)
          1. EW Mul: sq = x_ps * x_ps                (x²/S², fits in FP16)
          2. MatMul: var = sq @ W_pos_mean           (W_pos_mean = S²/K, cancels prescale)
          3. CPU:    inv_rms = rsqrt(var + eps)       ([M,16] → [M,16])
          4. MatMul: inv_rms_tiled = inv_rms @ W_tile (broadcast [M,16]→[M,K])
          5. EW Mul: normed = x * inv_rms_tiled       (uses ORIGINAL x)
          6. EW Mul: output = normed * weight_tiled   (pre-tiled constant)

        Falls back to CPU for non-2D inputs or K not 32-aligned.
        """
        import numpy as np
        from npu.backend.abstract import (AbstractElementwiseTask,
                                       AbstractCpuTask)

        can_decompose = (
            len(self.input.shape) == 2
            and self.input.shape[1] % 32 == 0
        )
        if not can_decompose:
            return AbstractCpuTask(
                op_name=self.name,
                cpu_op='rmsnorm',
                op_params={'eps': self.eps, 'axis': self.axis},
                input_shapes=[self.input.shape, self.weight.shape],
                output_shapes=[self.output.shape],
            )

        M, K = self.input.shape
        N_reduce = 16
        pfx = self.name

        # Prescale factor: x/S keeps x² in FP16 range (max 65504).
        # S=32 → handles |x| up to 256*32 = 8192.
        # S² absorbed into W_pos_mean so variance is unchanged.
        PRESCALE_S = 32

        # --- Intermediate IR tensors ---
        x_prescaled_t = Tensor(f"{pfx}_x_ps", (M, K), "float16")
        sq_t = Tensor(f"{pfx}_sq", (M, K), "float16")
        var_t = Tensor(f"{pfx}_var", (M, N_reduce), "float16")
        inv_rms_t = Tensor(f"{pfx}_inv_rms", (M, N_reduce), "float16")
        inv_rms_tiled_t = Tensor(f"{pfx}_inv_rms_tiled", (M, K), "float16")
        normed_t = Tensor(f"{pfx}_normed", (M, K), "float16")

        # --- Constant weight tensors ---
        prescale_w_t = Tensor(f"{pfx}_prescale_w", (M, K), "float16")
        w_pos_mean_t = Tensor(f"{pfx}_w_pos_mean", (K, N_reduce), "float16")
        w_tile_t = Tensor(f"{pfx}_w_tile", (N_reduce, K), "float16")
        weight_tiled_t = Tensor(f"{pfx}_weight_tiled", (M, K), "float16")

        # --- Store derived weights ---
        if hasattr(ctx, 'npu_graph'):
            npu_graph = ctx.npu_graph
            npu_graph.derived_weights[prescale_w_t.name] = {
                'data': np.full((M, K), 1.0 / PRESCALE_S, dtype=np.float16),
                'feature_layout': True,
            }
            # W_pos_mean = S²/K (absorbs prescale so var = mean(x²) unchanged)
            npu_graph.derived_weights[w_pos_mean_t.name] = np.full(
                (K, N_reduce), float(PRESCALE_S * PRESCALE_S) / K, dtype=np.float16)
            # W_tile = OUT_SCALE/N_reduce = 32.0/16 = 2.0 to absorb rsqrt LUT output scale
            npu_graph.derived_weights[w_tile_t.name] = np.full(
                (N_reduce, K), 2.0, dtype=np.float16)
            npu_graph.derived_weights[weight_tiled_t.name] = {
                'source': self.weight.name, 'op': 'row_broadcast', 'M': M, 'K': K,
            }

        # --- Build task list ---
        tasks = []

        # Task 0: x_prescaled = x * (1/S) — prevents FP16 overflow in squaring
        t0 = AbstractElementwiseTask(
            op_name=f"{pfx}_prescale", op_type="Mul", n_inputs=2, shape=(M, K))
        t0._ir_inputs = [self.input, prescale_w_t]
        t0._ir_outputs = [x_prescaled_t]
        tasks.append(t0)

        # Task 1: sq = x_prescaled * x_prescaled (x²/S², fits in FP16)
        t1 = AbstractElementwiseTask(
            op_name=f"{pfx}_square", op_type="Mul", n_inputs=2, shape=(M, K))
        t1._ir_inputs = [x_prescaled_t, x_prescaled_t]
        t1._ir_outputs = [sq_t]
        tasks.append(t1)

        # Task 2: var = sq @ W_pos_mean (W_pos_mean = S²/K, cancels prescale)
        tasks.extend(_make_matmul_tiles(
            f"{pfx}_matmul_var", M, K, N_reduce,
            [sq_t, w_pos_mean_t], [var_t]))

        # Task 3a: Upload rsqrt LUT tables
        from npu.backend.abstract import AbstractLutUploadTask, AbstractRsqrtTask
        t3a = AbstractLutUploadTask(
            op_name=f"{pfx}_rsqrt_lut_upload", activation='rsqrt')
        tasks.append(t3a)

        # Task 3b: Execute rsqrt LUT on var tensor [M, N_reduce=16]
        t3b = AbstractRsqrtTask(
            op_name=f"{pfx}_rsqrt_lut_exec", C=N_reduce, H=M, W=1)
        t3b._ir_inputs = [var_t]
        t3b._ir_outputs = [inv_rms_t]
        tasks.append(t3b)

        # Task 4: inv_rms_tiled = inv_rms @ W_tile (broadcast [M,16]→[M,K])
        tasks.extend(_make_matmul_tiles(
            f"{pfx}_tile_inv_rms", M, N_reduce, K,
            [inv_rms_t, w_tile_t], [inv_rms_tiled_t]))

        # Task 5: normed = x * inv_rms_tiled
        t5 = AbstractElementwiseTask(
            op_name=f"{pfx}_norm_mul", op_type="Mul", n_inputs=2, shape=(M, K))
        t5._ir_inputs = [self.input, inv_rms_tiled_t]
        t5._ir_outputs = [normed_t]
        tasks.append(t5)

        # Task 6: output = normed * weight_tiled
        t6 = AbstractElementwiseTask(
            op_name=f"{pfx}_scale_mul", op_type="Mul", n_inputs=2, shape=(M, K))
        t6._ir_inputs = [normed_t, weight_tiled_t]
        t6._ir_outputs = [self.output]
        tasks.append(t6)

        return tasks


@dataclass
class SkipRMSNormOp(Op):
    """Fused residual add + RMSNorm."""
    name: str
    input: Tensor
    residual: Tensor
    weight: Tensor
    output: Tensor
    residual_out: Tensor | None = None
    eps: float = 1e-5
    axis: int = -1

    def __post_init__(self):
        outputs = [self.output]
        if self.residual_out is not None and self.residual_out.name != self.output.name:
            outputs.append(self.residual_out)
        Op.__init__(self, self.name, [self.input, self.residual, self.weight], outputs)

    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask | list[AbstractTask]':
        """Lower SkipRMSNorm to NPU task decomposition.

        For 2D input [M, K] with K % 32 == 0, decomposes into:
          0. EW Add:  summed = input + residual
          0b. EW Mul: summed_ps = summed * prescale   (prescale = 1/S)
          1. EW Mul:  sq = summed_ps * summed_ps       (x²/S², fits in FP16)
          2. MatMul:  var = sq @ W_pos_mean            (W_pos_mean = S²/K)
          3. CPU:     inv_rms = rsqrt(var + eps)
          4. MatMul:  inv_rms_tiled = inv_rms @ W_tile
          5. EW Mul:  normed = summed * inv_rms_tiled   (uses ORIGINAL summed)
          6. EW Mul:  output = normed * weight_tiled

        When residual_out is set, the summed tensor also serves as a
        graph output for the next layer's residual connection.

        Falls back to CPU for non-2D inputs or K not 32-aligned.
        """
        import numpy as np
        from npu.backend.abstract import (AbstractElementwiseTask,
                                       AbstractCpuTask)

        can_decompose = (
            len(self.input.shape) == 2
            and self.input.shape[1] % 32 == 0
        )
        if not can_decompose:
            return AbstractCpuTask(
                op_name=self.name,
                cpu_op='skip_rmsnorm',
                op_params={
                    'eps': self.eps,
                    'axis': self.axis,
                    'return_residual': self.residual_out is not None and self.residual_out.name != self.output.name,
                },
                input_shapes=[self.input.shape, self.residual.shape, self.weight.shape],
                output_shapes=[t.shape for t in self.outputs],
            )

        M, K = self.input.shape
        N_reduce = 16
        pfx = self.name

        # Prescale factor: x/S keeps x² in FP16 range (max 65504).
        # S=32 → handles |x| up to 256*32 = 8192.
        # S² absorbed into W_pos_mean so variance is unchanged.
        PRESCALE_S = 32

        # --- Intermediate IR tensors ---
        # When residual_out is set, the add result serves as both an
        # intermediate for the RMSNorm tasks AND a graph output
        has_residual_out = (self.residual_out is not None
                           and self.residual_out.name != self.output.name)
        summed_t = self.residual_out if has_residual_out else \
            Tensor(f"{pfx}_summed", (M, K), "float16")
        summed_ps_t = Tensor(f"{pfx}_summed_ps", (M, K), "float16")
        sq_t = Tensor(f"{pfx}_sq", (M, K), "float16")
        var_t = Tensor(f"{pfx}_var", (M, N_reduce), "float16")
        inv_rms_t = Tensor(f"{pfx}_inv_rms", (M, N_reduce), "float16")
        inv_rms_tiled_t = Tensor(f"{pfx}_inv_rms_tiled", (M, K), "float16")
        normed_t = Tensor(f"{pfx}_normed", (M, K), "float16")

        # --- Constant weight tensors ---
        prescale_w_t = Tensor(f"{pfx}_prescale_w", (M, K), "float16")
        w_pos_mean_t = Tensor(f"{pfx}_w_pos_mean", (K, N_reduce), "float16")
        w_tile_t = Tensor(f"{pfx}_w_tile", (N_reduce, K), "float16")
        weight_tiled_t = Tensor(f"{pfx}_weight_tiled", (M, K), "float16")

        # --- Store derived weights ---
        if hasattr(ctx, 'npu_graph'):
            npu_graph = ctx.npu_graph
            npu_graph.derived_weights[prescale_w_t.name] = {
                'data': np.full((M, K), 1.0 / PRESCALE_S, dtype=np.float16),
                'feature_layout': True,
            }
            # W_pos_mean = S²/K (absorbs prescale so var = mean(x²) unchanged)
            npu_graph.derived_weights[w_pos_mean_t.name] = np.full(
                (K, N_reduce), float(PRESCALE_S * PRESCALE_S) / K, dtype=np.float16)
            # W_tile = OUT_SCALE/N_reduce = 32.0/16 = 2.0 to absorb rsqrt LUT output scale
            npu_graph.derived_weights[w_tile_t.name] = np.full(
                (N_reduce, K), 2.0, dtype=np.float16)
            npu_graph.derived_weights[weight_tiled_t.name] = {
                'source': self.weight.name, 'op': 'row_broadcast', 'M': M, 'K': K,
            }

        # --- Build task list ---
        tasks = []

        # Task 0: summed = input + residual
        t0 = AbstractElementwiseTask(
            op_name=f"{pfx}_add_residual", op_type="Add", n_inputs=2, shape=(M, K))
        t0._ir_inputs = [self.input, self.residual]
        t0._ir_outputs = [summed_t]
        tasks.append(t0)

        # Task 0b: summed_ps = summed * (1/S) — prevents FP16 overflow in squaring
        t0b = AbstractElementwiseTask(
            op_name=f"{pfx}_prescale", op_type="Mul", n_inputs=2, shape=(M, K))
        t0b._ir_inputs = [summed_t, prescale_w_t]
        t0b._ir_outputs = [summed_ps_t]
        tasks.append(t0b)

        # Task 1: sq = summed_ps * summed_ps (x²/S², fits in FP16)
        t1 = AbstractElementwiseTask(
            op_name=f"{pfx}_square", op_type="Mul", n_inputs=2, shape=(M, K))
        t1._ir_inputs = [summed_ps_t, summed_ps_t]
        t1._ir_outputs = [sq_t]
        tasks.append(t1)

        # Task 2: var = sq @ W_pos_mean (W_pos_mean = S²/K, cancels prescale)
        tasks.extend(_make_matmul_tiles(
            f"{pfx}_matmul_var", M, K, N_reduce,
            [sq_t, w_pos_mean_t], [var_t]))

        # Task 3a: Upload rsqrt LUT tables
        from npu.backend.abstract import AbstractLutUploadTask, AbstractRsqrtTask
        t3a = AbstractLutUploadTask(
            op_name=f"{pfx}_rsqrt_lut_upload", activation='rsqrt')
        tasks.append(t3a)

        # Task 3b: Execute rsqrt LUT on var tensor [M, N_reduce=16]
        t3b = AbstractRsqrtTask(
            op_name=f"{pfx}_rsqrt_lut_exec", C=N_reduce, H=M, W=1)
        t3b._ir_inputs = [var_t]
        t3b._ir_outputs = [inv_rms_t]
        tasks.append(t3b)

        # Task 4: inv_rms_tiled = inv_rms @ W_tile (broadcast [M,16]→[M,K])
        tasks.extend(_make_matmul_tiles(
            f"{pfx}_tile_inv_rms", M, N_reduce, K,
            [inv_rms_t, w_tile_t], [inv_rms_tiled_t]))

        # Task 5: normed = summed * inv_rms_tiled
        t5 = AbstractElementwiseTask(
            op_name=f"{pfx}_norm_mul", op_type="Mul", n_inputs=2, shape=(M, K))
        t5._ir_inputs = [summed_t, inv_rms_tiled_t]
        t5._ir_outputs = [normed_t]
        tasks.append(t5)

        # Task 6: output = normed * weight_tiled
        t6 = AbstractElementwiseTask(
            op_name=f"{pfx}_scale_mul", op_type="Mul", n_inputs=2, shape=(M, K))
        t6._ir_inputs = [normed_t, weight_tiled_t]
        t6._ir_outputs = [self.output]
        tasks.append(t6)

        return tasks


# =============================================================================
# Type Conversion Operations
# ==============================================================================

@dataclass
class CastOp(Op):
    """Cast (type conversion) operation.

    Rockchip accelerates this: 4,339 RegCmds, 45 variants.
    Used for FP16↔FP32 conversions.

    Attributes:
        name: Operation name
        input: Input tensor
        output: Output tensor (with different dtype)
        to_type: Target data type
    """
    name: str
    input: Tensor
    output: Tensor
    to_type: type  # Target dtype (e.g., float16, float32)

    def __post_init__(self):
        Op.__init__(self, self.name, [self.input], [self.output])

    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask':
        """Lower to AbstractCastTask."""
        from npu.backend.abstract import AbstractCastTask
        return AbstractCastTask(
            op_name=self.name,
            shape=self.input.shape,
            from_type=str(self.input.dtype),
            to_type=str(self.to_type),
        )


# =============================================================================
# Convolution Operations (Future)
# =============================================================================

def _residual_task(op, H_out: int, W_out: int, N: int):
    """Residual add as its own elementwise task, in place on the conv output.

    The DPU's fused residual path (ERDMA) reads its operand as 16-channel
    32-byte atoms, while conv outputs are written as 8-channel surfaces, so a
    fused residual coming from an earlier layer is read with the wrong
    layout.  The standalone EW Add reads the 8-channel layout correctly.
    """
    from npu.backend.abstract import AbstractElementwiseTask
    from npu.backend.alignment import align_up, pad_m
    t = AbstractElementwiseTask(
        op_name=f"{op.name}_residual",
        op_type="Add",
        n_inputs=2,
        shape=(H_out * W_out, N),
    )
    t._ir_inputs = [op.output, op.residual]
    t._ir_outputs = [op.output]
    t.conv_residual_meta = (N, H_out, W_out, align_up(N, 16), pad_m(H_out * W_out))
    return t


def _dw_bias_task(op, ctx, H_out: int, W_out: int, C: int,
                  clip_max: float):
    """Depthwise bias (+ activation) as a separate EW Add.

    In depthwise mode the DPU's per-channel operand readers (BS/BRDMA and
    BN/NRDMA alike) give channel c the value at index 32*(c//32) + c%16, so
    channels 16..31 of every 32-channel group get the bias of channels
    0..15.  The EW Add reads a full [H_out*W_out, C] bias tensor instead,
    and applies the activation after the add.
    """
    from npu.backend.abstract import AbstractElementwiseTask
    from npu.ir.tensors import Tensor as _Tensor
    M = H_out * W_out
    bias_full = _Tensor(f"{op.name}_bias_full", (M, C), "float16")
    ctx.npu_graph.derived_weights[bias_full.name] = {
        'source': op.bias.name, 'op': 'row_broadcast', 'M': M, 'K': C,
    }
    t = AbstractElementwiseTask(
        op_name=f"{op.name}_bias", op_type="Add", n_inputs=2, shape=(M, C))
    t._ir_inputs = [op.output, bias_full]
    t._ir_outputs = [op.output]
    t.relu = bool(op.relu or clip_max > 0)
    t.clip_max = clip_max
    return t


def _with_residual(op, compute_task, tasks, ctx=None, clip_max=0.0):
    """Finish a mode-0 lowering: wire tensors, split off DW bias and residual."""
    for t in tasks:
        if not hasattr(t, '_ir_inputs'):
            op._attach_ir_tensors(t)
    tasks = list(tasks)
    if getattr(compute_task, 'is_depthwise', False) and op.bias is not None:
        for t in tasks:
            t.has_bias = False
            t.relu = False
            t.clip_max = 0.0
            t._ir_inputs = [op.input, op.weight]
        tasks.append(_dw_bias_task(op, ctx, compute_task.H_out,
                                   compute_task.W_out, compute_task.N, clip_max))
    if op.residual is not None:
        tasks.append(_residual_task(op, compute_task.H_out,
                                    compute_task.W_out, compute_task.N))
    return tasks if len(tasks) > 1 else tasks[0]


@dataclass
class Conv2DOp(Op):
    """2D Convolution operation.

    Supports Mode 0 (im2col, general) and Mode 6 (direct spatial, C<=32 legacy).
    The CNA reads input in [C/8, H, W, 8] layout and performs convolution
    internally. Output is FP16 in [N/8, M_padded, 1, 8] layout.

    Attributes:
        name: Operation name
        input: Input tensor (shape: [H, W, C])
        weight: Weight tensor (shape: [N, C, kH, kW])
        output: Output tensor (shape: [H_out, W_out, N])
        kernel_size: (kH, kW)
        strides: (sH, sW) — must be equal
        padding: "valid" (no padding) or "same" (pad to preserve spatial dims)
        relu: Whether to apply ReLU activation
        bias: Optional per-channel bias tensor
        mode: 0=im2col (general), 6=direct spatial (C<=32 legacy)
    """
    name: str
    input: Tensor
    weight: Tensor
    output: Tensor
    kernel_size: tuple[int, int]
    strides: tuple[int, int]
    padding: str | tuple[int, int, int, int]
    relu: bool = False
    bias: Tensor | None = None
    residual: Tensor | None = None
    mode: int = 0   # 6 = RKNN's direct-conv layout; never produced correct output
    groups: int = 1  # 1=standard conv, C=depthwise conv

    def __post_init__(self):
        inputs = [self.input, self.weight]
        if self.bias is not None:
            inputs.append(self.bias)
        if self.residual is not None:
            inputs.append(self.residual)
        Op.__init__(self, self.name, inputs, [self.output])

    def _compute_padding(self) -> tuple[int, int, int, int]:
        """Compute per-side padding (top, bottom, left, right).

        Accepts explicit tuple (top, bottom, left, right) or string
        "valid" / "same".
        """
        if isinstance(self.padding, tuple):
            return self.padding
        if self.padding == "valid":
            return (0, 0, 0, 0)
        elif self.padding == "same":
            kH, kW = self.kernel_size
            sH, sW = self.strides
            H, W, C = self.input.shape
            H_out = (H + sH - 1) // sH
            W_out = (W + sW - 1) // sW
            pad_h = max((H_out - 1) * sH + kH - H, 0)
            pad_w = max((W_out - 1) * sW + kW - W, 0)
            pad_top = pad_h // 2
            pad_bottom = pad_h - pad_top
            pad_left = pad_w // 2
            pad_right = pad_w - pad_left
            return (pad_top, pad_bottom, pad_left, pad_right)
        else:
            return (0, 0, 0, 0)

    def _attach_ir_tensors(self, task):
        task._ir_inputs = [self.input, self.weight]
        if self.bias is not None:
            task._ir_inputs.append(self.bias)
        task._ir_outputs = [self.output]

    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask | list[AbstractTask]':
        """Lower to AbstractConv2DTask, optionally followed by bias EW task."""
        from npu.backend.abstract import AbstractConv2DTask, AbstractElementwiseTask

        # Extract dimensions from tensor shapes
        # Input: [H, W, C]
        inp_shape = self.input.shape
        H, W, C = inp_shape

        # Weight: [N, C, kH, kW]
        w_shape = self.weight.shape
        N = w_shape[0]

        kH, kW = self.kernel_size
        stride = self.strides[0]  # must be equal

        pad_top, pad_bottom, pad_left, pad_right = self._compute_padding()

        is_depthwise = self.groups > 1 and self.groups == C
        clip_max = 6.0 if self.relu else 0.0

        if self.mode == 0:
            # Mode 0: general convolution via im2col + MAC
            # Bias handled in DPU BS pipeline, residual in DPU EW pipeline
            # DW (is_depthwise=True) uses conv_mode=3 natively

            # conv_mode 3 (CHANNEL_EXT) for projection pw1x1 (N < C):
            # RK3588 FP16 trace uses mode 3 for channel-reducing pw1x1 layers.
            # Virtual 3×3 kernel, weight_kernels=1, FP32 DPU pipeline.
            # NOTE: Auto-selection disabled until mode 3 register generation
            # is fully validated against trace. Use conv_mode=3 in
            # AbstractConv2DTask directly for testing.
            conv_mode = getattr(self, '_force_conv_mode', 0)

            compute_task = AbstractConv2DTask(
                op_name=self.name,
                C=C,
                H=H,
                W=W,
                N=N,
                kH=kH,
                kW=kW,
                stride=stride,
                mode=0,
                groups=self.groups,
                conv_mode=conv_mode,
                pad_top=pad_top,
                pad_bottom=pad_bottom,
                pad_left=pad_left,
                pad_right=pad_right,
                relu=self.relu,
                has_bias=self.bias is not None,
                has_residual=False,
                clip_max=clip_max,
                is_depthwise=is_depthwise,
            )

            # Mode 3 (CHANNEL_EXT): generate N tasks, one per output channel
            if conv_mode == 3:
                tasks = []
                for n_idx in range(N):
                    task = AbstractConv2DTask(
                        op_name=f"{self.name}_m3ch{n_idx}",
                        C=C, H=H, W=W, N=N,
                        kH=kH, kW=kW, stride=stride, mode=0,
                        conv_mode=3,
                        pad_top=pad_top, pad_bottom=pad_bottom,
                        pad_left=pad_left, pad_right=pad_right,
                        relu=self.relu,
                        has_bias=self.bias is not None,
                        has_residual=False,
                        clip_max=clip_max,
                        mode3_n_idx=n_idx,
                    )
                    self._attach_ir_tensors(task)
                    tasks.append(task)
                return _with_residual(self, compute_task, tasks, ctx, clip_max)

            # Check if M-tiling needed.
            # Non-DW: feature_grains 10-bit limit (Mp + 1 <= 1023) OR
            #         CBUF overflow (Mp * K_aligned * 2 exceeds data banks).
            # DW: CBUF overflow — input H*W*C may exceed data bank capacity.
            M = compute_task.H_out * compute_task.W_out
            Mp = ((M + 3) // 4) * 4 if M > 1 else M
            max_m = 1020  # largest multiple of 4 where Mp + 1 <= 1023

            needs_m_tiling = False
            H_tile_max = 0
            if is_depthwise:
                # DW: check if channel tiling needed.
                # Channel tiling is needed when even the MINIMUM feature data
                # (kH rows for one output row) plus weights exceeds CBUF.
                # If total features are too large but minimum fits, M-tiling
                # handles it (processes rows incrementally).
                from npu.hardware import NPU_CBUF_BANK_SIZE, NPU_CBUF_BANKS
                from npu.backend.alignment import align_up as _au
                C_al32 = _au(C, 32)
                fd_min = kH * W * C_al32 * 2  # minimum feature data (kH rows)
                wb_full = C_al32 * kH * kW * 2
                fdb_min = (fd_min + NPU_CBUF_BANK_SIZE - 1) // NPU_CBUF_BANK_SIZE
                wbb = (wb_full + NPU_CBUF_BANK_SIZE - 1) // NPU_CBUF_BANK_SIZE

                if fdb_min + wbb > NPU_CBUF_BANKS:
                    # Channel tiling: find largest 32-aligned C_tile that fits
                    C_tile = C_al32
                    while C_tile > 32:
                        C_tile -= 32
                        fd_t = kH * W * C_tile * 2
                        wb_t = C_tile * kH * kW * 2
                        fd_b = (fd_t + NPU_CBUF_BANK_SIZE - 1) // NPU_CBUF_BANK_SIZE
                        wb_b = (wb_t + NPU_CBUF_BANK_SIZE - 1) // NPU_CBUF_BANK_SIZE
                        if fd_b + wb_b <= NPU_CBUF_BANKS:
                            break

                    tasks = []
                    c = 0
                    while c < C:
                        ct = min(C_tile, C - c)
                        tile = AbstractConv2DTask(
                            op_name=f"{self.name}_ctile{len(tasks)}",
                            C=C, H=H, W=W, N=N,
                            kH=kH, kW=kW, stride=stride, mode=0,
                            groups=self.groups,
                            pad_top=pad_top, pad_bottom=pad_bottom,
                            pad_left=pad_left, pad_right=pad_right,
                            relu=self.relu,
                            has_bias=self.bias is not None,
                            clip_max=clip_max,
                            is_depthwise=True,
                            c_tile_offset=c,
                            c_tile_channels=ct,
                        )
                        self._attach_ir_tensors(tile)
                        tasks.append(tile)
                        c += C_tile
                    return _with_residual(self, compute_task, tasks, ctx, clip_max)

                # No channel tiling needed — check M-tiling
                fd_per_row = W * C_al32 * 2  # bytes per input row as buffered (C padded to 32)
                wb = max(1, wbb)
                db = NPU_CBUF_BANKS - wb
                max_h_input = db * NPU_CBUF_BANK_SIZE // fd_per_row if fd_per_row > 0 else H
                if H > max_h_input:
                    needs_m_tiling = True
                    H_tile_max = (max_h_input - kH) // stride + 1
                    if H_tile_max < 1:
                        H_tile_max = 1
            else:
                if Mp + 1 > 1023:
                    needs_m_tiling = True
                    H_tile_max = max_m // compute_task.W_out
                    if H_tile_max < 1:
                        raise ValueError(f"Single row W_out={compute_task.W_out} exceeds max M={max_m}")
                # Also check CBUF capacity for 1x1 convolutions (pure matmul
                # behavior — all M positions must fit in CBUF simultaneously).
                # Larger kernels use CNA sliding-window processing, so the
                # feature_grains check above is sufficient.
                if kH == 1 and kW == 1:
                    from npu.backend.regcmd_gen import compute_m_tile
                    from npu.backend.alignment import align_up as _align_up
                    K_eff = _align_up(C, 32)
                    m_tile_cbuf = compute_m_tile(K_eff, Mp)
                    if m_tile_cbuf < Mp:
                        needs_m_tiling = True
                        h_cbuf = m_tile_cbuf // compute_task.W_out
                        if h_cbuf < 1:
                            h_cbuf = 1
                        if H_tile_max == 0 or h_cbuf < H_tile_max:
                            H_tile_max = h_cbuf

            if kH > 1 or kW > 1:
                # Each tile's input rows must fit the CBUF data banks: the
                # descriptor's own H-tiling is skipped for M-tiled tasks.  At
                # stride 2 a 12-row tile reads 25 input rows, which would
                # overflow CBUF for C = 64 at W = 160 and corrupt the later rows
                # of every tile.
                from npu.hardware import NPU_CBUF_BANK_SIZE as _BANK, NPU_CBUF_BANKS as _NB
                from npu.backend.alignment import align_up as _au
                from npu.runtime.weight_pack import mode0_weight_channels as _cwt
                wbpk = _cwt(C) * kH * kW * 2
                wb = min(-(-N * wbpk // _BANK), _NB - 1)
                if wb < 3 and N * wbpk > wb * _BANK:
                    wb = 3
                row_bytes = W * _au(C, 16) * 2
                max_rows_in = (_NB - wb) * _BANK // row_bytes
                h_fit = (max_rows_in - kH) // stride + 1
                if h_fit < 1:
                    h_fit = 1
                if h_fit < compute_task.H_out and (not needs_m_tiling or h_fit < H_tile_max):
                    # Also when M itself is small: the descriptor's internal
                    # H-tiling (for an untiled conv whose input exceeds CBUF)
                    # is wrong past the first H-tile at stride 2.
                    needs_m_tiling = True
                    H_tile_max = h_fit

            if needs_m_tiling:
                # Split along H_out rows
                W_out = compute_task.W_out
                H_out = compute_task.H_out

                tasks = []
                h = 0
                while h < H_out:
                    h_tile = min(H_tile_max, H_out - h)
                    tile = AbstractConv2DTask(
                        op_name=f"{self.name}_mtile{len(tasks)}",
                        C=C, H=H, W=W, N=N,
                        kH=kH, kW=kW, stride=stride, mode=0,
                        groups=self.groups,
                        pad_top=pad_top, pad_bottom=pad_bottom,
                        pad_left=pad_left, pad_right=pad_right,
                        relu=self.relu,
                        has_bias=self.bias is not None,
                        has_residual=False,
                        clip_max=clip_max,
                        is_depthwise=is_depthwise,
                        is_mtile=True,
                        m_offset=h * W_out,
                        H_tile_out=h_tile,
                    )
                    self._attach_ir_tensors(tile)
                    tasks.append(tile)
                    h += h_tile
                return _with_residual(self, compute_task, tasks, ctx, clip_max)

            # Bias and activation run in the conv's DPU pipeline; a residual add
            # becomes a separate EW task (see _residual_task).
            return _with_residual(self, compute_task, [compute_task], ctx, clip_max)
        else:
            # Mode 6: legacy direct spatial convolution (C <= 32, no padding)
            compute_task = AbstractConv2DTask(
                op_name=self.name,
                C=C,
                H=H,
                W=W,
                N=N,
                kH=kH,
                kW=kW,
                stride=stride,
                mode=6,
                padding=0,
                relu=self.relu,
            )

            if self.bias is None:
                return compute_task

            # Mode 6: Bias as separate EW Add task
            bias_task = AbstractElementwiseTask(
                op_name=f"{self.name}_bias",
                op_type="Add",
                n_inputs=2,
                shape=self.output.shape,
            )
            bias_task._ir_inputs = [self.output, self.bias]
            bias_task._ir_outputs = [self.output]
            return [compute_task, bias_task]


# =============================================================================
# Pooling Operations
# =============================================================================

@dataclass
class MaxPoolOp(Op):
    """2D Max Pooling operation via PPU hardware.

    Uses the PPU (Post-Processing Unit) for hardware-accelerated max pooling.
    Input/output use spatial [C/8, H, W, 8] FP16 layout (same as conv2d features).

    Attributes:
        name: Operation name
        input: Input tensor (shape: [H, W, C])
        output: Output tensor (shape: [H_out, W_out, C])
        kernel_size: (kH, kW)
        strides: (sH, sW)
        padding: (top, bottom, left, right)
    """
    name: str
    input: Tensor
    output: Tensor
    kernel_size: tuple[int, int]
    strides: tuple[int, int]
    padding: tuple[int, int, int, int]

    def __post_init__(self):
        Op.__init__(self, self.name, [self.input], [self.output])

    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask':
        """Lower to AbstractMaxPoolTask."""
        from npu.backend.abstract import AbstractMaxPoolTask

        H, W, C = self.input.shape
        kH, kW = self.kernel_size
        sH, sW = self.strides
        pt, pb, pl, pr = self.padding

        return AbstractMaxPoolTask(
            op_name=self.name,
            C=C, H=H, W=W,
            kH=kH, kW=kW,
            stride_h=sH, stride_w=sW,
            pad_top=pt, pad_bottom=pb,
            pad_left=pl, pad_right=pr,
        )

    def __repr__(self) -> str:
        H, W, C = self.input.shape
        return (f"MaxPoolOp({self.name}, {H}x{W}x{C}, "
                f"k={self.kernel_size}, s={self.strides}, pad={self.padding})")


# =============================================================================
# Concat Operations
# =============================================================================

@dataclass
class ConcatOp(Op):
    """Channel-axis concatenation — zero-cost via DMA aliasing.

    In the NPU's tiled [C/8, H, W, 8] layout, C-groups are the outermost
    dimension, so concatenation on the channel axis is just adjacent memory
    regions. No tasks are generated; the allocator sets addresses so that
    each input writes into the correct offset of the output buffer.

    Requires all input channel counts to be divisible by 8.

    Attributes:
        name: Operation name
        concat_inputs: List of input tensors [H, W, C_i]
        output: Output tensor [H, W, sum(C_i)]
        axis: Concatenation axis (always -1 / channel axis in HWC)
    """
    name: str
    concat_inputs: list[Tensor]
    output: Tensor
    axis: int = -1

    def __post_init__(self):
        Op.__init__(self, self.name, list(self.concat_inputs), [self.output])

    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask | list[AbstractTask]':
        """Zero-cost for HWC channel-concat; CPU fallback otherwise."""
        # Zero-cost path: HWC channel concat, all inputs 8-aligned for tiled layout.
        if (
            len(self.output.shape) == 3
            and self.axis in (-1, 2)
            and all(len(t.shape) == 3 for t in self.concat_inputs)
            and all((t.shape[-1] % 8) == 0 for t in self.concat_inputs)
        ):
            return []

        from npu.backend.abstract import AbstractCpuTask
        return AbstractCpuTask(
            op_name=self.name,
            cpu_op='concat',
            op_params={'axis': self.axis},
            input_shapes=[t.shape for t in self.concat_inputs],
            output_shapes=[self.output.shape],
        )

    def __repr__(self) -> str:
        c_dims = [t.shape[-1] for t in self.concat_inputs]
        return f"ConcatOp({self.name}, channels={c_dims} -> {sum(c_dims)})"


# =============================================================================
# Sigmoid Operation (DPU LUT)
# =============================================================================

@dataclass
class SigmoidOp(Op):
    """Sigmoid activation via DPU LUT hardware.

    Uses the DPU's lookup table to compute sigmoid in hardware.
    Requires two separate NPU task submits (LUT upload + LUT execute).

    Supports both 3D spatial [H, W, C] and 2D linear [M, N] inputs.
    For 2D inputs, treats shape as H=M, W=1, C=N to reuse the same
    [C_al/8, M_pad, 1, 8] feature layout used by matmul and EW ops.

    Attributes:
        name: Operation name
        input: Input tensor (shape: [H, W, C] or [M, N])
        output: Output tensor (same shape as input)
    """
    name: str
    input: Tensor
    output: Tensor

    def __post_init__(self):
        Op.__init__(self, self.name, [self.input], [self.output])

    def to_task(self, ctx: dict[str, Any]) -> list:
        """Lower to [AbstractLutUploadTask, AbstractSigmoidTask]."""
        from npu.backend.abstract import AbstractLutUploadTask, AbstractSigmoidTask
        if len(self.input.shape) == 2:
            M, N = self.input.shape
            H, W, C = M, 1, N
        else:
            H, W, C = self.input.shape
        upload = AbstractLutUploadTask(
            op_name=f"{self.name}_lut_upload",
            activation='sigmoid',
        )
        execute = AbstractSigmoidTask(
            op_name=f"{self.name}_lut_exec",
            C=C, H=H, W=W,
        )
        return [upload, execute]

    def __repr__(self) -> str:
        if len(self.input.shape) == 2:
            M, N = self.input.shape
            return f"SigmoidOp({self.name}, {M}x1x{N})"
        H, W, C = self.input.shape
        return f"SigmoidOp({self.name}, {H}x{W}x{C})"


# =============================================================================
# SiLU Operation (NPU + CPU fallback)
# =============================================================================

@dataclass
class SiLUOp(Op):
    """SiLU/Swish activation: y = x * sigmoid(x).

    For HWC tensors this lowers to NPU tasks:
      LUT upload -> LUT execute(sigmoid) -> EW mul(input, sigmoid_out)
    For non-HWC tensors it lowers to a CPU fallback op.
    """
    name: str
    input: Tensor
    output: Tensor

    def __post_init__(self):
        Op.__init__(self, self.name, [self.input], [self.output])

    def to_task(self, ctx: dict[str, Any]) -> list:
        from npu.backend.abstract import (
            AbstractCpuTask,
            AbstractElementwiseTask,
            AbstractLutUploadTask,
            AbstractSigmoidTask,
        )

        if len(self.input.shape) == 3:
            H, W, C = self.input.shape
        elif len(self.input.shape) == 2:
            M, N = self.input.shape
            H, W, C = M, 1, N
        else:
            return [AbstractCpuTask(
                op_name=self.name,
                cpu_op='silu',
                op_params={},
                input_shapes=[self.input.shape],
                output_shapes=[self.output.shape],
            )]

        upload = AbstractLutUploadTask(
            op_name=f"{self.name}_lut_upload",
            activation='sigmoid',
        )
        execute = AbstractSigmoidTask(
            op_name=f"{self.name}_lut_exec",
            C=C, H=H, W=W,
        )
        mul_task = AbstractElementwiseTask(
            op_name=f"{self.name}_mul",
            op_type="Mul",
            n_inputs=2,
            shape=self.output.shape,
        )
        # Run mul in-place on output tensor: output = input * output(sigmoid(input))
        mul_task._ir_inputs = [self.input, self.output]
        mul_task._ir_outputs = [self.output]
        return [upload, execute, mul_task]

    def __repr__(self) -> str:
        return f"SiLUOp({self.name}, shape={self.input.shape})"


# =============================================================================
# RoPE Operation (decomposed before lowering)
# =============================================================================

@dataclass
class RoPEOp(Op):
    """Rotary position embedding op.

    Semantics: output = rope(input, cos, sin)
    Expected for decomposition:
      - input shape [..., D], D even
      - cos/sin shape broadcast-compatible with input
    """
    name: str
    input: Tensor
    cos: Tensor
    sin: Tensor
    output: Tensor

    def __post_init__(self):
        Op.__init__(self, self.name, [self.input, self.cos, self.sin], [self.output])

    def to_task(self, ctx: dict[str, Any]) -> list:
        # Fallback if decomposition pass is skipped.
        from npu.backend.abstract import AbstractCpuTask
        return [AbstractCpuTask(
            op_name=self.name,
            cpu_op='rope',
            op_params={},
            input_shapes=[self.input.shape, self.cos.shape, self.sin.shape],
            output_shapes=[self.output.shape],
        )]

    def __repr__(self) -> str:
        return f"RoPEOp({self.name}, input={self.input.shape})"


@dataclass
class RotaryEmbeddingOp(Op):
    """ONNX Runtime RotaryEmbedding op with position_ids + cos/sin caches."""
    name: str
    input: Tensor
    position_ids: Tensor
    cos_cache: Tensor
    sin_cache: Tensor
    output: Tensor

    def __post_init__(self):
        Op.__init__(self, self.name, [self.input, self.position_ids, self.cos_cache, self.sin_cache], [self.output])

    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask | list[AbstractTask]':
        from npu.backend.abstract import AbstractCpuTask
        return AbstractCpuTask(
            op_name=self.name,
            cpu_op='rotary_embedding',
            op_params={},
            input_shapes=[self.input.shape, self.position_ids.shape, self.cos_cache.shape, self.sin_cache.shape],
            output_shapes=[self.output.shape],
        )

    def __repr__(self) -> str:
        return f"RotaryEmbeddingOp({self.name}, input={self.input.shape})"


# =============================================================================
# Sigmoid CPU Fallback Operation (for 2D linear data)
# =============================================================================

@dataclass
class SigmoidCpuOp(Op):
    """Sigmoid activation — CPU fallback for 2D (non-HWC) tensors.

    The NPU sigmoid LUT expects spatial [C/8, H, W, 8] layout. For 2D
    linear data (e.g., after MatMul in MLP blocks), we use CPU fallback.

    Attributes:
        name: Operation name
        input: Input tensor (shape: [M, N], 2D)
        output: Output tensor (shape: [M, N], same as input)
    """
    name: str
    input: Tensor
    output: Tensor

    def __post_init__(self):
        Op.__init__(self, self.name, [self.input], [self.output])

    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask':
        """Lower to AbstractCpuTask for sigmoid."""
        from npu.backend.abstract import AbstractCpuTask
        return AbstractCpuTask(
            op_name=self.name,
            cpu_op='sigmoid',
            op_params={},
            input_shapes=[self.input.shape],
            output_shapes=[self.output.shape],
        )

    def __repr__(self) -> str:
        return f"SigmoidCpuOp({self.name}, shape={self.input.shape})"


# =============================================================================
# Softmax Operation (CPU fallback)
# =============================================================================

@dataclass
class SoftmaxOp(Op):
    """Softmax operation — CPU fallback.

    Rockchip runs this as exSoftmax13 on NPU, but we use CPU fallback
    initially.

    Attributes:
        name: Operation name
        input: Input tensor
        output: Output tensor
        axis: Axis along which to compute softmax (default -1)
    """
    name: str
    input: Tensor
    output: Tensor
    axis: int = -1

    def __post_init__(self):
        Op.__init__(self, self.name, [self.input], [self.output])

    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask | list[AbstractTask]':
        from npu.backend.abstract import AbstractCpuTask, AbstractSoftmaxTask
        enable_softmax_hw = False
        if isinstance(ctx, dict):
            cfg = ctx.get('config', {}) if isinstance(ctx.get('config', {}), dict) else {}
            enable_softmax_hw = bool(cfg.get('enable_softmax_hw', False))
        elif hasattr(ctx, 'config') and isinstance(ctx.config, dict):
            enable_softmax_hw = bool(ctx.config.get('enable_softmax_hw', False))

        if enable_softmax_hw:
            return AbstractSoftmaxTask(
                op_name=self.name,
                shape=self.input.shape,
                axis=self.axis,
            )
        return AbstractCpuTask(
            op_name=self.name,
            cpu_op='softmax',
            op_params={'axis': self.axis},
            input_shapes=[self.input.shape],
            output_shapes=[self.output.shape],
        )

    def __repr__(self) -> str:
        return f"SoftmaxOp({self.name}, axis={self.axis})"


# =============================================================================
# Group Query Attention Operation (CPU fallback)
# =============================================================================

@dataclass
class GroupQueryAttentionOp(Op):
    """GroupQueryAttention op (first pass CPU fallback).

    Supports ONNX Runtime GroupQueryAttention signature used by Llama/Qwen
    exports with optional past/present KV tensors.
    """
    name: str
    query: Tensor
    key: Tensor
    value: Tensor
    output: Tensor
    rotary_position_ids: Tensor | None = None
    rotary_cos_cache: Tensor | None = None
    rotary_sin_cache: Tensor | None = None
    past_key: Tensor | None = None
    past_value: Tensor | None = None
    attn_mask: Tensor | None = None
    seqlens_k: Tensor | None = None
    present_key: Tensor | None = None
    present_value: Tensor | None = None
    num_heads: int = 0
    kv_num_heads: int = 0
    scale: float = 1.0

    def __post_init__(self):
        inputs = [self.query, self.key, self.value]
        for t in (self.rotary_position_ids, self.rotary_cos_cache, self.rotary_sin_cache):
            if t is not None:
                inputs.append(t)
        for t in (self.past_key, self.past_value, self.attn_mask, self.seqlens_k):
            if t is not None:
                inputs.append(t)
        outputs = [self.output]
        if self.present_key is not None:
            outputs.append(self.present_key)
        if self.present_value is not None:
            outputs.append(self.present_value)
        Op.__init__(self, self.name, inputs, outputs)

    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask | list[AbstractTask]':
        from npu.backend.abstract import AbstractCpuTask
        return AbstractCpuTask(
            op_name=self.name,
            cpu_op='group_query_attention',
            op_params={
                'num_heads': self.num_heads,
                'kv_num_heads': self.kv_num_heads,
                'scale': self.scale,
                'output_count': len(self.outputs),
                'has_rotary': all(
                    t is not None
                    for t in (self.rotary_position_ids, self.rotary_cos_cache, self.rotary_sin_cache)
                ),
                'has_past_key': self.past_key is not None,
                'has_past_value': self.past_value is not None,
                'has_attn_mask': self.attn_mask is not None,
                'has_seqlens_k': self.seqlens_k is not None,
            },
            input_shapes=[t.shape for t in self.inputs],
            output_shapes=[t.shape for t in self.outputs],
        )

    def __repr__(self) -> str:
        return f"GroupQueryAttentionOp({self.name}, heads={self.num_heads}, kv_heads={self.kv_num_heads})"


# =============================================================================
# Transpose Operation (zero-cost for NCHW→NHWC, CPU fallback for others)
# =============================================================================

@dataclass
class TransposeOp(Op):
    """Transpose operation.

    For perm=(0,2,3,1) (NCHW→NHWC), this is zero-cost — the shape
    change was already done by the pattern matcher's _ensure_hwc_tensor.
    Other permutations use CPU fallback.

    Attributes:
        name: Operation name
        input: Input tensor
        output: Output tensor
        perm: Permutation of axes
    """
    name: str
    input: Tensor
    output: Tensor
    perm: tuple[int, ...]

    def __post_init__(self):
        Op.__init__(self, self.name, [self.input], [self.output])

    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask | list[AbstractTask]':
        # NCHW→NHWC on 4D tensor is zero-cost (already converted by pattern matcher)
        if self.perm == (0, 2, 3, 1) and len(self.input.shape) == 3:
            return []
        # CPU fallback for other permutations
        from npu.backend.abstract import AbstractCpuTask
        return AbstractCpuTask(
            op_name=self.name,
            cpu_op='transpose',
            op_params={'perm': list(self.perm)},
            input_shapes=[self.input.shape],
            output_shapes=[self.output.shape],
        )

    def __repr__(self) -> str:
        return f"TransposeOp({self.name}, perm={self.perm})"


# =============================================================================
# Slice Operation (zero-cost for channel-axis, CPU fallback for others)
# =============================================================================

@dataclass
class SliceOp(Op):
    """Slice operation.

    For channel-axis slices with 8-aligned start in HWC layout, this is
    zero-cost — implemented via DMA buffer aliasing (offset into the
    tiled [C/8, H, W, 8] layout). Other slices use CPU fallback.

    Attributes:
        name: Operation name
        input: Input tensor
        output: Output tensor
        starts: Start indices per axis
        ends: End indices per axis
        axes: Which axes to slice
        steps: Step sizes per axis
    """
    name: str
    input: Tensor
    output: Tensor
    starts: tuple[int, ...]
    ends: tuple[int, ...]
    axes: tuple[int, ...]
    steps: tuple[int, ...]

    def __post_init__(self):
        Op.__init__(self, self.name, [self.input], [self.output])

    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask | list[AbstractTask]':
        # Check for zero-cost channel-axis slice in HWC layout
        if (len(self.input.shape) == 3 and len(self.axes) == 1 and
                self.axes[0] in (-1, 2) and  # channel axis in HWC
                len(self.steps) == 1 and self.steps[0] == 1 and
                self.starts[0] % 8 == 0):  # 8-aligned start
            return []
        # CPU fallback for other slices
        from npu.backend.abstract import AbstractCpuTask
        return AbstractCpuTask(
            op_name=self.name,
            cpu_op='slice',
            op_params={
                'starts': list(self.starts),
                'ends': list(self.ends),
                'axes': list(self.axes),
                'steps': list(self.steps),
            },
            input_shapes=[self.input.shape],
            output_shapes=[self.output.shape],
        )

    def __repr__(self) -> str:
        return f"SliceOp({self.name}, axes={self.axes}, starts={self.starts}, ends={self.ends})"


# =============================================================================
# Gather Operation (CPU fallback)
# =============================================================================

@dataclass
class GatherOp(Op):
    """Gather operation — CPU fallback.

    Rockchip converts this to Conv 1x1 on NPU, but we use CPU fallback
    initially.

    Attributes:
        name: Operation name
        input: Input tensor (data)
        indices: Indices tensor
        output: Output tensor
        axis: Axis along which to gather (default 0)
    """
    name: str
    input: Tensor
    indices: Tensor
    output: Tensor
    axis: int = 0

    def __post_init__(self):
        Op.__init__(self, self.name, [self.input, self.indices], [self.output])

    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask | list[AbstractTask]':
        from npu.backend.abstract import AbstractCpuTask
        return AbstractCpuTask(
            op_name=self.name,
            cpu_op='gather',
            op_params={'axis': self.axis},
            input_shapes=[self.input.shape, self.indices.shape],
            output_shapes=[self.output.shape],
        )

    def __repr__(self) -> str:
        return f"GatherOp({self.name}, axis={self.axis})"


# =============================================================================
# ScatterND Operation (CPU fallback)
# =============================================================================

@dataclass
class ScatterNDOp(Op):
    """ScatterND operation — CPU fallback.

    Rockchip runs this on CPU. We do the same.

    Attributes:
        name: Operation name
        data: Input data tensor
        indices: Indices tensor
        updates: Updates tensor
        output: Output tensor
    """
    name: str
    data: Tensor
    indices: Tensor
    updates: Tensor
    output: Tensor

    def __post_init__(self):
        Op.__init__(self, self.name, [self.data, self.indices, self.updates], [self.output])

    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask | list[AbstractTask]':
        from npu.backend.abstract import AbstractCpuTask
        return AbstractCpuTask(
            op_name=self.name,
            cpu_op='scatternd',
            op_params={},
            input_shapes=[self.data.shape, self.indices.shape, self.updates.shape],
            output_shapes=[self.output.shape],
        )

    def __repr__(self) -> str:
        return f"ScatterNDOp({self.name})"


# =============================================================================
# Where Operation (CPU fallback)
# =============================================================================

@dataclass
class WhereOp(Op):
    """Where operation — CPU fallback.

    Rockchip runs this on NPU, but we use CPU fallback initially.

    Attributes:
        name: Operation name
        condition: Boolean condition tensor
        x: Values where condition is true
        y: Values where condition is false
        output: Output tensor
    """
    name: str
    condition: Tensor
    x: Tensor
    y: Tensor
    output: Tensor

    def __post_init__(self):
        Op.__init__(self, self.name, [self.condition, self.x, self.y], [self.output])

    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask | list[AbstractTask]':
        from npu.backend.abstract import AbstractCpuTask
        return AbstractCpuTask(
            op_name=self.name,
            cpu_op='where',
            op_params={},
            input_shapes=[self.condition.shape, self.x.shape, self.y.shape],
            output_shapes=[self.output.shape],
        )

    def __repr__(self) -> str:
        return f"WhereOp({self.name})"


# =============================================================================
# Equal Operation (CPU fallback)
# =============================================================================

@dataclass
class EqualOp(Op):
    """Equal operation — CPU fallback.

    Rockchip runs this on CPU. We do the same.

    Attributes:
        name: Operation name
        a: First input tensor
        b: Second input tensor
        output: Output tensor (boolean)
    """
    name: str
    a: Tensor
    b: Tensor
    output: Tensor

    def __post_init__(self):
        Op.__init__(self, self.name, [self.a, self.b], [self.output])

    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask | list[AbstractTask]':
        from npu.backend.abstract import AbstractCpuTask
        return AbstractCpuTask(
            op_name=self.name,
            cpu_op='equal',
            op_params={},
            input_shapes=[self.a.shape, self.b.shape],
            output_shapes=[self.output.shape],
        )

    def __repr__(self) -> str:
        return f"EqualOp({self.name})"


# =============================================================================
# Pow Operation (CPU fallback)
# =============================================================================

@dataclass
class PowOp(Op):
    """Pow operation — CPU fallback.

    Rockchip also uses CPU fallback for Pow. Typically appears in
    decomposed LayerNorm (Pow(x, 2) for variance computation).

    Attributes:
        name: Operation name
        base: Base tensor
        exponent: Exponent tensor
        output: Output tensor
    """
    name: str
    base: Tensor
    exponent: Tensor
    output: Tensor

    def __post_init__(self):
        Op.__init__(self, self.name, [self.base, self.exponent], [self.output])

    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask | list[AbstractTask]':
        from npu.backend.abstract import AbstractCpuTask
        return AbstractCpuTask(
            op_name=self.name,
            cpu_op='pow',
            op_params={},
            input_shapes=[self.base.shape, self.exponent.shape],
            output_shapes=[self.output.shape],
        )

    def __repr__(self) -> str:
        return f"PowOp({self.name})"


# =============================================================================
# Sqrt Operation (CPU fallback)
# =============================================================================

@dataclass
class SqrtOp(Op):
    """Sqrt operation — CPU fallback.

    Rockchip also uses CPU fallback for Sqrt. Typically appears in
    decomposed LayerNorm (sqrt of variance + epsilon).

    Attributes:
        name: Operation name
        input: Input tensor
        output: Output tensor
    """
    name: str
    input: Tensor
    output: Tensor

    def __post_init__(self):
        Op.__init__(self, self.name, [self.input], [self.output])

    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask | list[AbstractTask]':
        from npu.backend.abstract import AbstractCpuTask
        return AbstractCpuTask(
            op_name=self.name,
            cpu_op='sqrt',
            op_params={},
            input_shapes=[self.input.shape],
            output_shapes=[self.output.shape],
        )

    def __repr__(self) -> str:
        return f"SqrtOp({self.name})"


# =============================================================================
# Split Operation (CPU fallback)
# =============================================================================

@dataclass
class SplitOp(Op):
    """Split operation — CPU fallback.

    Splits a tensor into multiple parts along an axis.
    Rockchip also uses CPU fallback for Split (especially int64).
    Typically used by torch.chunk in attention blocks.

    Attributes:
        name: Operation name
        input: Input tensor
        outputs: List of output tensors
        axis: Axis along which to split
        split_sizes: Size of each split
    """
    name: str
    input: Tensor
    outputs: list[Tensor]
    axis: int
    split_sizes: tuple[int, ...]

    def __post_init__(self):
        Op.__init__(self, self.name, [self.input], self.outputs)

    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask | list[AbstractTask]':
        from npu.backend.abstract import AbstractCpuTask
        return AbstractCpuTask(
            op_name=self.name,
            cpu_op='split',
            op_params={
                'axis': self.axis,
                'split_sizes': list(self.split_sizes),
            },
            input_shapes=[self.input.shape],
            output_shapes=[o.shape for o in self.outputs],
        )

    def __repr__(self) -> str:
        return f"SplitOp({self.name}, axis={self.axis}, sizes={self.split_sizes})"


# =============================================================================
# Module Exports
# =============================================================================

__all__ = [
    # Base class
    'Op',

    # Ops
    'MatmulOp',
    'ElementwiseOp',
    'ReduceMeanOp',
    'ReduceSumOp',
    'ShapeOp',
    'LayerNormOp',
    'RMSNormOp',
    'SkipRMSNormOp',
    'CastOp',
    'Conv2DOp',
    'MaxPoolOp',
    'ConcatOp',
    'SigmoidOp',
    'SigmoidCpuOp',
    'SiLUOp',
    'RoPEOp',
    'RotaryEmbeddingOp',
    'SoftmaxOp',
    'GroupQueryAttentionOp',
    'TransposeOp',
    'SliceOp',
    'GatherOp',
    'ScatterNDOp',
    'WhereOp',
    'EqualOp',
    'PowOp',
    'SqrtOp',
    'SplitOp',

    # Precision
    'Precision',
]
