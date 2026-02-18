# LLM Acceleration Plan (Unified NN + LLM Runtime)

## Goal
Increase end-to-end LLM throughput by maximizing on-NPU execution and minimizing CPU/NPU transitions and host-device copies.

## Workstreams
1. `WS1` SiLU/SwiGLU NPU path
- Status: `in_progress`
- Implement `Sigmoid` matching/lowering that uses NPU LUT on spatial tensors and safe fallback otherwise.
- Add `SiLU` IR op and fusion (`Sigmoid + Mul -> SiLU`) to reduce graph overhead and prepare dedicated lowering.
- Extend CPU fallback table with `sigmoid`/`silu` for unsupported shapes.

2. `WS2` RoPE decomposition for NPU
- Status: `planned`
- Introduce a canonical decomposition pass that rewrites RoPE to `Mul/Add/Sub/Slice/Concat` with precomputed sin/cos tensors.
- Keep sin/cos as persistent constants in device memory.
- Add focused correctness tests against NumPy reference.

3. `WS3` Persistent KV-cache arena
- Status: `planned`
- Reserve fixed KV buffers in allocator/runtime for `max_context_len`.
- Add per-step offset metadata and patching helpers for decode writes/reads.
- Avoid per-token allocation churn and host round-trips.

4. `WS4` ONNX canonicalization for LLM-friendly subset
- Status: `in_progress`
- Normalize model-specific patterns into compiler-supported primitives:
  - RMSNorm decomposition
  - SwiGLU decomposition
  - RoPE decomposition
- Keep this pass architecture-agnostic (Llama/Qwen first).
- Landed initial importer canonicalization for ONNX Runtime LLM ops:
  `SimplifiedLayerNormalization` and `SkipSimplifiedLayerNormalization`
  mapped to IR `RMSNormOp` / `SkipRMSNormOp` (CPU fallback path).
- Added first-pass `GroupQueryAttention` import to IR with CPU fallback
  to keep attention nodes in graph while NPU lowering is developed.
- Added `Shape`/`ReduceSum` importer + CPU fallback, and fixed tensor-info
  extraction to always include graph inputs/outputs (prevents missing-symbol
  drops on ORT decoder exports).
- Added safe elementwise lowering split:
  NPU EW only for `Add`/`Mul`; unsupported variants (`Sub`/`Div`/`Tanh`/`Relu`)
  now lower to CPU fallback instead of failing regcmd generation.
- Fixed ONNX Runtime `RotaryEmbedding` parsing to its 4-input signature
  (`x, position_ids, cos_cache, sin_cache`) and added a dedicated CPU op.
  This removes the previous bad RoPE decomposition path for ORT exports.
- Added fusion: `RotaryEmbedding(q/k) + GroupQueryAttention -> GroupQueryAttention(has_rotary)`.
  On SmolVLM decoder this removed 60 standalone rotary CPU tasks
  (lowering: ~496 -> ~436 tasks).
- Optimized CPU `group_query_attention` kernel to grouped-head computation
  (avoids explicit KV head repetition), reducing temporary memory traffic
  and preparing cleaner QK/PV split boundaries for future NPU offload.
- Tightened CPU `skip_rmsnorm`/`rmsnorm` kernels with copy-avoid casting and
  leaner math path; kept exact output semantics (including residual output).

5. `WS5` NPU Softmax bring-up
- Status: `in_progress`
- Add `AbstractSoftmaxTask` + regcmd generation + runtime integration.
- Gate rollout behind per-shape validation vs CPU reference.
- Prototype gate/plumbing landed (`enable_softmax_hw`) with explicit
  `NotImplementedError` in regcmd generation until templates are validated.

## Parallelization Notes
- `WS1` and `WS4` can proceed immediately in parallel with runtime CPU/NPU ordering fixes.
- `WS2` can start with rewrite + tests before scheduler work lands.
- `WS3` can progress in allocator/metadata layers before decode loop integration.
- `WS5` is independent and can be advanced as a dedicated hardware bring-up track.

## Near-Term Milestones
1. Land `WS1` (matcher + fusion + lowering + tests).
2. Land canonical decomposition skeleton (`WS4`) with one model-family target.
3. Add KV arena metadata and allocator reservation hooks (`WS3`).
4. Add RoPE decomposition + validation tests (`WS2`).
5. Start softmax hardware prototype (`WS5`).
