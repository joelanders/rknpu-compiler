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
        from npu.npu.abstract import AbstractMatmulTask, AbstractElementwiseTask
        from npu.npu.alignment import pad_m as _pad_m, align_up as _align_up

        # NPU_MAX_N_PER_SUBMIT = 8192 (from rknpu-py hardware limits)
        MAX_N_PER_TILE = 8192
        # feature_grains 10-bit limit: Mp + 1 <= 1023
        MAX_M = 1020  # largest multiple of 4 where pad_m(M) + 1 <= 1023

        # Check if M-tiling is needed
        Mp = _pad_m(self.M)
        needs_m_tiling = Mp + 1 > 1023

        # Also check CBUF capacity (same as Conv2D 1x1 path)
        from npu.npu.regcmd_gen import compute_m_tile
        K_eff = _align_up(self.K, 32)
        m_tile_cbuf = compute_m_tile(K_eff, Mp)
        if m_tile_cbuf < Mp:
            needs_m_tiling = True
        # Always use the minimum of register limit and CBUF limit
        MAX_M = min(MAX_M, m_tile_cbuf) if m_tile_cbuf > 0 else MAX_M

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
        from npu.npu.abstract import AbstractElementwiseTask, AbstractCpuTask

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
        from npu.npu.abstract import AbstractReduceMeanTask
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
        from npu.npu.abstract import AbstractCpuTask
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
        from npu.npu.abstract import AbstractCpuTask
        return AbstractCpuTask(
            op_name=self.name,
            cpu_op='shape',
            op_params={},
            input_shapes=[self.input.shape],
            output_shapes=[self.output.shape],
        )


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

    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask':
        """Lower to AbstractCpuTask (CPU fallback for LayerNorm)."""
        from npu.npu.abstract import AbstractCpuTask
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
        from npu.npu.abstract import AbstractCpuTask
        return AbstractCpuTask(
            op_name=self.name,
            cpu_op='rmsnorm',
            op_params={'eps': self.eps, 'axis': self.axis},
            input_shapes=[self.input.shape, self.weight.shape],
            output_shapes=[self.output.shape],
        )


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
        from npu.npu.abstract import AbstractCpuTask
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
        from npu.npu.abstract import AbstractCastTask
        return AbstractCastTask(
            op_name=self.name,
            shape=self.input.shape,
            from_type=str(self.input.dtype),
            to_type=str(self.to_type),
        )


# =============================================================================
# Convolution Operations (Future)
# =============================================================================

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
        if self.residual is not None:
            task._ir_inputs.append(self.residual)
        task._ir_outputs = [self.output]

    def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask | list[AbstractTask]':
        """Lower to AbstractConv2DTask, optionally followed by bias EW task."""
        from npu.npu.abstract import AbstractConv2DTask, AbstractElementwiseTask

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
                has_residual=self.residual is not None,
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
                        has_residual=self.residual is not None,
                        clip_max=clip_max,
                        mode3_n_idx=n_idx,
                    )
                    self._attach_ir_tensors(task)
                    tasks.append(task)
                return tasks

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
                from npu.npu.alignment import align_up as _au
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
                    return tasks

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
                    from npu.npu.regcmd_gen import compute_m_tile
                    from npu.npu.alignment import align_up as _align_up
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
                from npu.npu.alignment import align_up as _au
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
                        has_residual=self.residual is not None,
                        clip_max=clip_max,
                        is_depthwise=is_depthwise,
                        is_mtile=True,
                        m_offset=h * W_out,
                        H_tile_out=h_tile,
                    )
                    self._attach_ir_tensors(tile)
                    tasks.append(tile)
                    h += h_tile
                return tasks

            # Mode 0 handles bias+residual in DPU pipeline — no separate EW task
            return compute_task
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
        from npu.npu.abstract import AbstractMaxPoolTask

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

        from npu.npu.abstract import AbstractCpuTask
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

    Input/output use spatial [C/8, H, W, 8] FP16 layout — same as
    conv2d features — so sigmoid can chain directly after convolution
    without any CPU-side layout conversion.

    Attributes:
        name: Operation name
        input: Input tensor (shape: [H, W, C])
        output: Output tensor (shape: [H, W, C], same as input)
    """
    name: str
    input: Tensor
    output: Tensor

    def __post_init__(self):
        Op.__init__(self, self.name, [self.input], [self.output])

    def to_task(self, ctx: dict[str, Any]) -> list:
        """Lower to NPU LUT tasks for HWC tensors, CPU fallback otherwise."""
        from npu.npu.abstract import AbstractLutUploadTask, AbstractSigmoidTask, AbstractCpuTask

        # NPU path: spatial HWC tensors.
        if len(self.input.shape) == 3:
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

        # Fallback path: non-spatial tensors (e.g., [H, C] in LLM blocks).
        return [AbstractCpuTask(
            op_name=self.name,
            cpu_op='sigmoid',
            op_params={},
            input_shapes=[self.input.shape],
            output_shapes=[self.output.shape],
        )]

    def __repr__(self) -> str:
        return f"SigmoidOp({self.name}, shape={self.input.shape})"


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
        from npu.npu.abstract import (
            AbstractCpuTask,
            AbstractElementwiseTask,
            AbstractLutUploadTask,
            AbstractSigmoidTask,
        )

        if len(self.input.shape) == 3:
            H, W, C = self.input.shape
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

        return [AbstractCpuTask(
            op_name=self.name,
            cpu_op='silu',
            op_params={},
            input_shapes=[self.input.shape],
            output_shapes=[self.output.shape],
        )]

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
        from npu.npu.abstract import AbstractCpuTask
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
        from npu.npu.abstract import AbstractCpuTask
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
        from npu.npu.abstract import AbstractCpuTask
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
        from npu.npu.abstract import AbstractCpuTask, AbstractSoftmaxTask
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
        from npu.npu.abstract import AbstractCpuTask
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
        from npu.npu.abstract import AbstractCpuTask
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
        from npu.npu.abstract import AbstractCpuTask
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
        from npu.npu.abstract import AbstractCpuTask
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
        from npu.npu.abstract import AbstractCpuTask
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
        from npu.npu.abstract import AbstractCpuTask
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
        from npu.npu.abstract import AbstractCpuTask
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
        from npu.npu.abstract import AbstractCpuTask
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
        from npu.npu.abstract import AbstractCpuTask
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
        from npu.npu.abstract import AbstractCpuTask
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
