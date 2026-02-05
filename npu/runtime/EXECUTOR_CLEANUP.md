# Executor Cleanup - Consolidated to Single Code Path

**Date**: 2025-02-05
**Action**: Removed redundant `hardware_executor.py`, merged functionality into `Executor` class

## Problem

We had **two separate execution paths**:
1. `npu/runtime/executor.py` - `Executor` class (incomplete, didn't handle data buffers)
2. `npu/runtime/hardware_executor.py` - Standalone `execute_on_hardware()` function (complete)

This was confusing and violated the "single source of truth" principle.

## Solution

**DELETED** `hardware_executor.py`
**MERGED** all functionality into `Executor` class

Now there's **one clean interface**:
```python
executor = Executor(use_real_hardware=True)
result = executor.execute(plan, synchronous=True, inputs=inputs)
outputs = result.output_data
```

## Changes Made

### 1. Updated `npu/runtime/executor.py`

- Added `inputs` parameter to `execute()` method
- Integrated complete hardware execution logic into `_execute_sync()`
- Handles data buffer allocation, scatter/gather, address patching
- Fixed import to use local `Device` class instead of non-existent `rknpu` module

### 2. Updated `tests/test_unified_sweep.py`

- Removed import of `hardware_executor`
- Updated `compile_and_execute()` to use `Executor` class
- Simplified code path - single interface for both mock and real hardware

### 3. DELETED `npu/runtime/hardware_executor.py`

- Completely removed the standalone function
- No remaining imports in codebase

## Test Results

All 46 real hardware tests still pass:
```
46 passed, 15 skipped, 25 deselected in 0.56s
```

## Usage

```python
from npu.runtime import Executor

# Real hardware execution
executor = Executor(use_real_hardware=True)
result = executor.execute(plan, synchronous=True, inputs={"A": A, "B": B})

if result.success:
    outputs = result.output_data
    print(f"Completed in {result.elapsed_ms}ms")
else:
    print(f"Error: {result.error}")
```

## Architecture

**Single. Clean. One way to do things.**

- `Executor` class is the ONLY execution interface
- `use_real_hardware` flag controls mock vs real hardware
- `inputs` parameter provides data for real hardware execution
- `output_data` field contains results

No more confusion. No more duplicate code paths.
