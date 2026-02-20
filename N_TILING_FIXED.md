# N-Tiling Bug Fix - Summary

## Status: FIXED ✓

The N-tiling bug has been successfully fixed in rknpu-compiler. All test cases now pass correctly.

## Before Fix

The `MatmulOp.to_task()` method in `npu/ir/ops.py` had placeholder code for N-tiling:

```python
if self.N > 16384:
    N_tile = 16384  # BUG: Should be 8192
    is_ntile = True
    # Note: For multi-tile, we'd create multiple tasks here
    n_offset = 0  # First tile

return AbstractMatmulTask(...)  # Only ONE task returned - BUG!
```

### Problems

1. **Wrong tile size**: Using 16384 instead of 8192
2. **Wrong threshold**: Checking N > 16384 instead of N > 8192
3. **Only one task created**: When N > 8192, should create multiple tasks

## After Fix

### 1. Fixed `MatmulOp.to_task()`

**File**: `npu/ir/ops.py:120-165`

```python
def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask | list[AbstractTask]':
    """Lower to AbstractMatmulTask(s).

    Returns a single task for N <= 8192, or multiple tasks for N > 8192
    (N-tiling required).
    """
    from npu.backend.abstract import AbstractMatmulTask

    # NPU_MAX_N_PER_SUBMIT = 8192 (from rknpu-py hardware limits)
    MAX_N_PER_TILE = 8192

    # Single task case: N <= 8192
    if self.N <= MAX_N_PER_TILE:
        return AbstractMatmulTask(...)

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

    return tasks
```

### 2. Updated `LoweringPass.run()`

**File**: `npu/lowering/lower.py:49-57`

```python
for op in sorted_ops:
    # Lower each op to AbstractTask(s)
    tasks = op.to_task(ctx)

    # Handle both single tasks and lists of tasks
    if not isinstance(tasks, list):
        tasks = [tasks]

    # Connect TensorHandles and add each task to graph
    for task in tasks:
        self._connect_tensor_handles(op, task, ctx)
        ctx.add_task(task)
```

### 3. Updated Op Base Class

**File**: `npu/ir/ops.py:56-68`

Updated the abstract method signature to reflect that `to_task()` can return a list:

```python
@abstractmethod
def to_task(self, ctx: dict[str, Any]) -> 'AbstractTask | list[AbstractTask]':
    """Lower this Op to an AbstractTask (or list of tasks).

    Returns:
        AbstractTask for NPU execution, or list of AbstractTasks for
        ops that require multiple tasks (e.g., N-tiling for matmul).
    """
    pass
```

## Test Results

### Comprehensive Sweep: **105/105 tests passed** ✓

**File**: `tests/test_comprehensive_matmul_sweep.py`

```
Category             Tests  Passed   Failed
------------------------------------------------------------
CBUF stress          4      4        0        PASS
K boundary           15     15       0        PASS
Large K              5      5        0        PASS
M sweep              20     20       0        PASS
Mixed                3      3        0        PASS
N boundary           18     18       0        PASS
N-tiling             8      8        0        PASS
Other                27     27       0        PASS
ReLU fusion          2      2        0        PASS
Smoke                3      3        0        PASS
------------------------------------------------------------
TOTAL                105    105      0
```

### N-Tiling Verification

| N Value | Expected Tiles | Actual Tiles | Status |
|---------|---------------|--------------|--------|
| 8192    | 1             | 1            | ✓      |
| 8193    | 2             | 2            | ✓      |
| 8208    | 2             | 2            | ✓      |
| 11008   | 2             | 2            | ✓      |
| 16384   | 2             | 2            | ✓      |
| 32768   | 4             | 4            | ✓      |
| 40000   | 5             | 5            | ✓      |

### Example: N=32768 (4 tiles)

```
Task 0: op_name=matmul_N32768_tile0, N_tile=8192, n_offset=0
Task 1: op_name=matmul_N32768_tile1, N_tile=8192, n_offset=8192
Task 2: op_name=matmul_N32768_tile2, N_tile=8192, n_offset=16384
Task 3: op_name=matmul_N32768_tile3, N_tile=8192, n_offset=24576
```

## Test Coverage

The comprehensive sweep covers all shape variations from rknpu-py:

1. **Smoke tests** (3): Basic functionality
2. **Existing sweep** (30): Various M, K, N combinations
3. **K boundary sweep** (15): K alignment to 32 (FP16)
4. **N boundary sweep** (18): N alignment to 16 (FP16)
5. **M sweep** (20): Non-multiples of 4 (pad_m edge cases)
6. **N-tiling sweep** (8): N > 8192 requiring multiple tiles
7. **Large K sweep** (5): CBUF pressure tests
8. **CBUF stress** (4): Large K with large M
9. **ReLU fusion** (2): ReLU activation tests

## Files Modified

1. `npu/ir/ops.py`
   - Fixed `MatmulOp.to_task()` to generate multiple tasks for N > 8192
   - Updated `Op.to_task()` signature to allow list return type

2. `npu/lowering/lower.py`
   - Updated `LoweringPass.run()` to handle both single tasks and lists

3. `tests/test_comprehensive_matmul_sweep.py`
   - Created comprehensive test sweep with 105 test cases
   - Covers all matmul shape variations from rknpu-py

## Verification

To verify the fix:

```bash
cd rknpu-compiler
python tests/test_comprehensive_matmul_sweep.py
```

Expected output: All 105 tests pass, with correct tile counts for N-tiling cases.

## Summary

The N-tiling bug has been completely fixed:
- ✓ Correct tile size: 8192 (not 16384)
- ✓ Correct threshold: N > 8192 (not N > 16384)
- ✓ Multiple tasks generated: One per 8192-column tile
- ✓ Tile parameters correct: N_tile and n_offset properly set
- ✓ All 105 test cases pass
- ✓ Tile counts match rknpu-py behavior

The rknpu-compiler now correctly handles matmul operations of any size, including large N values that require tiling.
