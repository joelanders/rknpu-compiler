# SPDX-License-Identifier: GPL-3.0-or-later
"""Graph-level op fusion pass.

Merges activation and bias ops into preceding compute ops before lowering.
Patterns:
  - Conv2D/Matmul → ReLU          →  relu=True, clip_max=0 (no upper bound)
  - Conv2D        → Clip(0, hi)   →  relu=True, clip_max=hi
  - Conv2D/Matmul → Add(bias)     →  Conv2D/Matmul with bias field set

The fused activation must stay faithful to what the graph asked for: a Clip is
only fused into a producer that can actually represent its upper bound, and a
plain ReLU never acquires one.
"""

from __future__ import annotations

from .graph import OpGraph
from .ops import (
    MatmulOp,
    Conv2DOp,
    ElementwiseOp,
    SigmoidOp,
    SiLUOp,
    RotaryEmbeddingOp,
    GroupQueryAttentionOp,
)
from .tensors import Tensor


class FusionPass:
    """Graph-level op fusion: merges activation/bias ops into preceding compute ops."""

    def run(self, graph: OpGraph) -> OpGraph:
        """Run all fusion patterns on the graph. Mutates graph in-place."""
        changed = True
        while changed:
            changed = False
            changed |= self._fuse_relu(graph)
            changed |= self._fuse_bias(graph)
            changed |= self._fuse_rotary_into_gqa(graph)
            changed |= self._fuse_silu(graph)
        return graph

    def _fuse_rotary_into_gqa(self, graph: OpGraph) -> bool:
        """Fuse RotaryEmbedding(q) + RotaryEmbedding(k) into GroupQueryAttention.

        Pattern:
          q_raw -> RotaryEmbedding -> q_rot
          k_raw -> RotaryEmbedding -> k_rot
          q_rot,k_rot,v,... -> GroupQueryAttention -> ...
        Rewritten:
          q_raw,k_raw,v,pos,cos,sin,... -> GroupQueryAttention(has_rotary=True)
        """
        for op in list(graph.ops):
            if not isinstance(op, GroupQueryAttentionOp):
                continue

            q_rot = op.query
            k_rot = op.key
            q_rot_op = q_rot.producer
            k_rot_op = k_rot.producer
            if not isinstance(q_rot_op, RotaryEmbeddingOp):
                continue
            if not isinstance(k_rot_op, RotaryEmbeddingOp):
                continue

            # Keep rewrite conservative.
            if len(q_rot.users) != 1 or len(k_rot.users) != 1:
                continue
            if not (
                q_rot_op.position_ids.name == k_rot_op.position_ids.name
                and q_rot_op.cos_cache.name == k_rot_op.cos_cache.name
                and q_rot_op.sin_cache.name == k_rot_op.sin_cache.name
            ):
                continue

            # Remove old op connections from input tensors.
            for t in op.inputs:
                if op in t.users:
                    t.users.remove(op)
            for rope_op in (q_rot_op, k_rot_op):
                for t in rope_op.inputs:
                    if rope_op in t.users:
                        t.users.remove(rope_op)

            fused = GroupQueryAttentionOp(
                name=op.name,
                query=q_rot_op.input,
                key=k_rot_op.input,
                value=op.value,
                output=op.output,
                rotary_position_ids=q_rot_op.position_ids,
                rotary_cos_cache=q_rot_op.cos_cache,
                rotary_sin_cache=q_rot_op.sin_cache,
                past_key=op.past_key,
                past_value=op.past_value,
                attn_mask=op.attn_mask,
                seqlens_k=op.seqlens_k,
                present_key=op.present_key,
                present_value=op.present_value,
                num_heads=op.num_heads,
                kv_num_heads=op.kv_num_heads,
                scale=op.scale,
            )

            gqa_idx = graph.ops.index(op)
            graph.ops.remove(op)
            if q_rot_op in graph.ops:
                graph.ops.remove(q_rot_op)
            if k_rot_op in graph.ops:
                graph.ops.remove(k_rot_op)
            graph.ops.insert(gqa_idx, fused)

            # Drop intermediate rotary tensors after producer replacement.
            if q_rot.name in graph.tensors:
                del graph.tensors[q_rot.name]
            if k_rot.name in graph.tensors:
                del graph.tensors[k_rot.name]

            return True

        return False

    def _fuse_silu(self, graph: OpGraph) -> bool:
        """Fuse Sigmoid + Mul into SiLU when mul computes x * sigmoid(x).

        Pattern:
          x -> SigmoidOp -> s
          x,s -> ElementwiseOp(Mul) -> y
        Rewritten as:
          x -> SiLUOp -> y
        """
        for op in list(graph.ops):
            if not isinstance(op, ElementwiseOp):
                continue
            if op.op_type != "Mul" or len(op.inputs) != 2:
                continue

            a, b = op.inputs
            sig_tensor = None
            x_tensor = None
            if isinstance(a.producer, SigmoidOp) and a.producer.input is b:
                sig_tensor, x_tensor = a, b
            elif isinstance(b.producer, SigmoidOp) and b.producer.input is a:
                sig_tensor, x_tensor = b, a
            if sig_tensor is None or x_tensor is None:
                continue

            sig_op = sig_tensor.producer
            assert isinstance(sig_op, SigmoidOp)

            # Keep conservative rewrite rules for correctness.
            if len(sig_tensor.users) != 1:
                continue
            if len(x_tensor.users) != 2:
                continue
            if sig_op not in x_tensor.users or op not in x_tensor.users:
                continue

            out_tensor = op.output

            # Remove old consumer links.
            if op in x_tensor.users:
                x_tensor.users.remove(op)
            if op in sig_tensor.users:
                sig_tensor.users.remove(op)
            if sig_op in x_tensor.users:
                x_tensor.users.remove(sig_op)

            # Replace with SiLU op.
            silu = SiLUOp(
                name=f"{op.name}_silu",
                input=x_tensor,
                output=out_tensor,
            )
            out_tensor.set_producer(silu)

            # Mutate graph: drop sigmoid + mul, add silu at mul's index.
            sig_idx = graph.ops.index(sig_op)
            graph.ops.remove(sig_op)
            graph.ops.remove(op)
            graph.ops.insert(sig_idx, silu)

            if sig_tensor.name in graph.tensors:
                del graph.tensors[sig_tensor.name]

            return True

        return False

    def _fuse_relu(self, graph: OpGraph) -> bool:
        """Fuse ReLU / Clip(0, hi) into preceding MatmulOp or Conv2DOp.

        Pattern: {MatmulOp, Conv2DOp} -> tensor_mid -> ElementwiseOp(Relu|Clip) -> tensor_out

        Conditions:
          - tensor_mid has exactly one consumer (the ReLU/Clip op)
          - producer is MatmulOp or Conv2DOp
          - producer doesn't already have relu=True
          - for Clip: the lower bound is 0 (the DPU BN stage always clamps at
            0), the upper bound is known, and the producer can represent it.
            AbstractMatmulTask has no clip_max field, so Clip is never fused
            into a MatmulOp — fusing it would turn Clip(0, 6) into a plain
            ReLU, which is exactly the class of silent miscompile this pass
            must not create.
        """
        for op in list(graph.ops):
            if not isinstance(op, ElementwiseOp):
                continue
            if op.op_type not in ("Relu", "Clip"):
                continue

            # Get the single input tensor (ReLU/Clip is unary)
            if len(op.inputs) != 1:
                continue
            tensor_mid = op.inputs[0]

            # Single-consumer check
            if len(tensor_mid.users) != 1:
                continue

            # Producer must be a compute op
            producer = tensor_mid.producer
            if not isinstance(producer, (MatmulOp, Conv2DOp)):
                continue

            # Don't double-fuse
            if producer.relu:
                continue

            # Decide the activation this fusion would produce, and bail out
            # rather than approximate it.
            fused_clip_max = 0.0
            if op.op_type == "Clip":
                if not isinstance(producer, Conv2DOp):
                    continue  # matmul cannot carry an upper bound
                clip_min = 0.0 if op.clip_min is None else float(op.clip_min)
                if clip_min != 0.0:
                    continue  # the BN stage always clamps at 0
                if op.clip_max is None:
                    continue  # unbounded Clip(0, +inf) is just a ReLU, but an
                              # unknown bound is not something to guess at
                fused_clip_max = float(op.clip_max)
                if fused_clip_max <= 0.0:
                    continue

            # --- Perform fusion ---
            tensor_out = op.output  # ElementwiseOp dataclass field

            # 1. Set the activation, faithfully
            producer.relu = True
            if isinstance(producer, Conv2DOp):
                producer.clip_max = fused_clip_max

            # 2. Update producer's output to point to tensor_out
            producer.outputs = [tensor_out]
            if isinstance(producer, MatmulOp):
                producer.C = tensor_out
            elif isinstance(producer, Conv2DOp):
                producer.output = tensor_out

            # 3. Update tensor_out's producer
            tensor_out.set_producer(producer)

            # 4. Remove intermediate tensor and ReLU op
            graph.ops.remove(op)
            del graph.tensors[tensor_mid.name]

            # 5. Update graph outputs if tensor_mid was listed (shouldn't be, but safety)
            if tensor_mid.name in graph.outputs:
                graph.outputs.discard(tensor_mid.name)
                graph.outputs.add(tensor_out.name)

            return True  # restart scan

        return False

    def _fuse_bias(self, graph: OpGraph) -> bool:
        """Fuse Add(bias) into preceding MatmulOp or Conv2DOp.

        Pattern: {MatmulOp, Conv2DOp} -> tensor_mid -> ElementwiseOp(Add) -> tensor_out
        where the other Add input is a 1D constant (bias vector).

        Conditions:
          - tensor_mid has exactly one consumer (the Add op)
          - one Add input comes from a MatmulOp/Conv2DOp
          - the other Add input is a 1D tensor (bias) that is a graph input
          - producer doesn't already have a bias
        """
        for op in list(graph.ops):
            if not isinstance(op, ElementwiseOp):
                continue
            if op.op_type != "Add":
                continue
            if len(op.inputs) != 2:
                continue

            # Identify which input is the compute output and which is the bias
            compute_input = None
            bias_input = None

            for inp in op.inputs:
                if inp.producer is not None and isinstance(inp.producer, (MatmulOp, Conv2DOp)):
                    compute_input = inp
                elif len(inp.shape) == 1 and inp.name in graph.inputs:
                    bias_input = inp

            if compute_input is None or bias_input is None:
                continue

            # Single-consumer check on the compute output
            if len(compute_input.users) != 1:
                continue

            producer = compute_input.producer

            # Don't double-fuse
            if producer.bias is not None:
                continue

            # --- Perform fusion ---
            tensor_out = op.output  # ElementwiseOp dataclass field

            # 1. Set bias on the compute op
            producer.bias = bias_input

            # 2. Add bias tensor to producer's inputs (for graph connectivity)
            producer.inputs.append(bias_input)
            bias_input.add_consumer(producer)

            # 3. Remove producer from bias's old consumer (the Add op)
            #    (bias_input.users still has the Add op; we'll clean up below)

            # 4. Update producer's output to point to tensor_out
            producer.outputs = [tensor_out]
            if isinstance(producer, MatmulOp):
                producer.C = tensor_out
            elif isinstance(producer, Conv2DOp):
                producer.output = tensor_out

            # 5. Update tensor_out's producer
            tensor_out.set_producer(producer)

            # 6. Clean up: remove Add op from tensor users lists
            if op in compute_input.users:
                compute_input.users.remove(op)
            if op in bias_input.users:
                bias_input.users.remove(op)

            # 7. Remove Add op and intermediate tensor
            graph.ops.remove(op)
            del graph.tensors[compute_input.name]

            # 8. Update graph outputs if needed
            if compute_input.name in graph.outputs:
                graph.outputs.discard(compute_input.name)
                graph.outputs.add(tensor_out.name)

            return True  # restart scan

        return False
