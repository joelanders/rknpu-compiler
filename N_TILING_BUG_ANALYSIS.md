# N-Tiling Bug Comparison: rknpu-py vs rknpu-compiler

## Test Results Comparison

### Test Configurations
- M=4, K=32, varying N
- Using `NPU_MAX_N_PER_SUBMIT = 8192` (from rknpu-py)

| Test | M | K | N | rknpu-py<br>Tasks | rknpu-compiler<br>Tasks | Match? |
|------|---|---|---|------------------|-------------------------|--------|
| 1 | 4 | 32 | 16 | **1** | **1** | ✓ |
| 2 | 4 | 32 | 256 | **1** | **1** | ✓ |
| 3 | 4 | 32 | 1024 | **1** | **1** | ✓ |
| 4 | 4 | 32 | 8192 | **1** | **1** | ✓ |
| 5 | 4 | 32 | **32768** | **4** | **1** | **✗ BUG** |
| 6 | 4 | 32 | **40000** | **5** | **1** | **✗ BUG** |

## Root Cause

### Location
`npu/ir/ops.py`, lines 120-147

### Issue
The `MatmulOp.to_task()` method has placeholder code for N-tiling:

```python
def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask':
    """Lower to AbstractMatmulTask."""
    from npu.backend.abstract import AbstractMatmulTask

    # Apply N-tiling if N > 16384 (RKLLM behavior)
    N_tile = None
    is_ntile = False
    n_offset = 0

    if self.N > 16384:
        # Split N dimension into tiles of max 16384
        N_tile = 16384  # BUG: Should be 8192
        is_ntile = True
        # Note: For multi-tile, we'd create multiple tasks here
        # For now, just mark as tiled  # <-- BUG: Not implemented!
        n_offset = 0  # First tile

    return AbstractMatmulTask(...)  # Only ONE task returned
```

### Problems

1. **Wrong tile size**: Using 16384 instead of 8192
2. **Only one task created**: When N > 8192, should create multiple tasks
3. **No loop**: Each tile should be a separate AbstractTask

## Expected Behavior (from rknpu-py)

For N=32768:
```
Tile 0: N=8192,  n_offset=0
Tile 1: N=8192,  n_offset=8192
Tile 2: N=8192,  n_offset=16384
Tile 3: N=8192,  n_offset=24576
```

Each tile generates:
- Its own RegCmd (112 words)
- Its own submit to NPU
- Writes to different output offset

## Required Fix

### Option A: Fix in `MatmulOp.to_task()`

```python
def to_task(self, ctx: dict[str, Any]) -> list['AbstractTask']:
    """Lower to AbstractMatmulTask(s)."""
    from npu.backend.abstract import AbstractMatmulTask

    MAX_N_PER_TILE = 8192
    tasks = []

    if self.N <= MAX_N_PER_TILE:
        # Single task, no tiling
        tasks.append(AbstractMatmulTask(
            op_name=self.name,
            M=self.M,
            K=self.K,
            N=self.N,
            precision=self.precision,
            relu=self.relu,
            N_tile=None,
            is_ntile=False,
            n_offset=0,
        ))
    else:
        # N-tiling: create multiple tasks
        n_offset = 0
        tile_idx = 0

        while n_offset < self.N:
            N_tile = min(self.N - n_offset, MAX_N_PER_TILE)

            tasks.append(AbstractMatmulTask(
                op_name=f"{self.name}_tile{tile_idx}",
                M=self.M,
                K=self.K,
                N=self.N,  # Original full N
                precision=self.precision,
                relu=self.relu,
                N_tile=N_tile,
                is_ntile=True,
                n_offset=n_offset,
            ))

            n_offset += N_tile
            tile_idx += 1

    return tasks  # Return list of tasks
```

### Option B: Fix in LoweringPass

Alternatively, the LoweringPass could detect tiled tasks and add them all to the graph.

### API Change Required

The `Op.to_task()` method currently returns a single `AbstractTask`. To support N-tiling, it should return a **list** of tasks:

```python
# Current
def to_task(self, ctx) -> AbstractTask:
    return AbstractMatmulTask(...)

# Needed
def to_task(self, ctx) -> list[AbstractTask]:
    return [AbstractMatmulTask(...), AbstractMatmulTask(...), ...]
```

This requires changes to:
1. `Op.to_task()` signature
2. `LoweringPass.run()` to handle multiple tasks per op
3. All other Op implementations to return lists

## Impact

### Current State
- rknpu-compiler generates **incorrect RegCmds** for N > 8192
- Only processes first 8192 columns
- **Silent data loss** - remaining columns are ignored

### After Fix
- Generate correct number of tasks (RegCmds)
- Process all columns correctly
- Match rknpu-py behavior

## Files

- `tests/test_matmul_size_sweep.py` - Test script
- `tests/test_matmul_size_sweep_output.txt` - Test output showing the bug
- `npu/ir/ops.py:120-147` - Code that needs fixing

## Next Steps

1. Fix `MatmulOp.to_task()` to return multiple tasks
2. Update `LoweringPass.run()` to handle task lists
3. Update all other `Op.to_task()` implementations
4. Re-run test to verify fix
