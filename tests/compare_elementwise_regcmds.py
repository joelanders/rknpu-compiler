#!/usr/bin/env python3
"""Compare elementwise add RegCmds between rknpu-py and rknpu-compiler.

This test:
1. Captures RegCmds from rknpu-py's elementwise_add_f32
2. Generates RegCmds from rknpu-compiler
3. Compares them byte-by-byte

SAFETY: Uses DRY_RUN mode first!
"""

import os
import sys
import numpy as np

# IMPORTANT: DRY_RUN mode for safety
os.environ['RKNPU_DRY_RUN'] = '1'
os.environ['RKNPU_DEBUG'] = '1'

# Paths
sys.path.insert(0, os.path.expanduser('~/code/rknpu-py'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

# ANSI colors
C_END = '\033[0m'
C_GREEN = '\033[92m'
C_RED = '\033[91m'
C_YELLOW = '\033[93m'
C_CYAN = '\033[96m'
C_BOLD = '\033[1m'

print(f"{C_YELLOW}{'='*70}{C_END}")
print(f"{C_YELLOW}{C_BOLD}Elementwise Add: RegCmd Comparison{C_END}")
print(f"{C_YELLOW}{'='*70}{C_END}\n")

# Import both
print(f"{C_CYAN}Importing rknpu-py...{C_END}")
from rknpu import Device
from rknpu.compute import elementwise_add_f32
from rknpu.debug import DRY_RUN

print(f"{C_CYAN}Importing rknpu-compiler...{C_END}")
from npu.ir import Tensor, ElementwiseOp, OpGraph
from npu.lowering import LoweringPass
from npu.npu import Allocator, RegCmdGenerator
from npu.runtime import ExecPlanBuilder
from npu.hardware import pack_regcmds

print(f"{C_CYAN}DRY_RUN mode: {DRY_RUN}{C_END}\n")


# =============================================================================
# Test Shapes
# =============================================================================

TEST_SHAPES = [
    (8, 8, "Small: H=8, C=8"),
    (32, 32, "Medium: H=32, C=32"),
    (128, 64, "Large: H=128, C=64"),
    (9, 32, "H boundary: H=9, C=32"),
    (32, 33, "C boundary: H=32, C=33"),
]

print(f"{C_CYAN}Testing {len(TEST_SHAPES)} shapes{C_END}\n")


def extract_rknpu_py_regcmds(H, C):
    """Extract RegCmds from rknpu-py elementwise_add_f32."""
    print(f"{C_CYAN}[rknpu-py] Running elementwise_add H={H}, C={C}...{C_END}")

    dev = Device()

    # Create test data
    np.random.seed(42)
    A = np.random.randn(H, C).astype(np.float32) * 0.5
    B = np.random.randn(H, C).astype(np.float32) * 0.5

    # Capture RegCmds by monkey-patching submit
    captured_regcmds = []
    original_submit = dev.submit
    original_sync = dev.sync_to_device

    last_regcmd_buf = None

    def mock_sync(buf, label=""):
        nonlocal last_regcmd_buf
        # Check if this is a RegCmd buffer (73 * 8 = 584 bytes for EW)
        if hasattr(buf, 'size') and buf.size == 584:
            last_regcmd_buf = buf
        return original_sync(buf, label)

    def mock_submit(task_buf, core_mask, **kwargs):
        # Capture the RegCmd buffer
        if last_regcmd_buf is not None:
            regcmd_bytes = bytes(last_regcmd_buf._mmap[:last_regcmd_buf.size])
            captured_regcmds.append(regcmd_bytes)
        return original_submit(task_buf, core_mask, **kwargs)

    dev.sync_to_device = mock_sync
    dev.submit = mock_submit

    # Run elementwise add
    result = elementwise_add_f32(dev, A, B)

    # Restore
    dev.sync_to_device = original_sync
    dev.submit = original_submit
    dev.close()

    print(f"{C_CYAN}[rknpu-py] Captured {len(captured_regcmds)} RegCmd buffer(s){C_END}")

    return captured_regcmds


def extract_rknpu_compiler_regcmds(H, C):
    """Extract RegCmds from rknpu-compiler."""
    print(f"{C_CYAN}[rknpu-compiler] Running elementwise_add H={H}, C={C}...{C_END}")

    # Create graph
    graph = OpGraph()
    A = Tensor(name="A", shape=(H, C), dtype="float16")
    B = Tensor(name="B", shape=(H, C), dtype="float16")
    C_out = Tensor(name="C", shape=(H, C), dtype="float16")

    graph.add_tensor(A)
    graph.add_tensor(B)
    graph.add_tensor(C_out)

    op = ElementwiseOp(name="elementwise_add", op_type="Add", inputs=[A, B], output=C_out)
    graph.add_op(op)

    graph.set_inputs(["A", "B"])
    graph.set_outputs(["C"])
    graph.validate()

    # Lower
    lowering = LoweringPass(default_precision="float16")
    npu_graph = lowering.run(graph)

    # Allocate
    allocator = Allocator(base_addr=0x10000000)
    total_size = allocator.allocate(npu_graph)

    # Generate RegCmds
    builder = ExecPlanBuilder(base_addr=0x10000000)
    regcmd_gen = RegCmdGenerator(base_addr=0x10000000)
    plan = builder.build(npu_graph, regcmd_gen)

    # Extract RegCmd bytes
    captured_regcmds = []
    for task in plan.tasks:
        regcmd_bytes = pack_regcmds(task.regcmds)
        captured_regcmds.append(regcmd_bytes)

    print(f"{C_CYAN}[rknpu-compiler] Generated {len(captured_regcmds)} task(s){C_END}")

    return captured_regcmds


def compare_regcmd_bytes(name, rknpu_py_bytes, rknpu_compiler_bytes):
    """Compare RegCmd bytes and report ALL differences."""
    print(f"\n{C_GREEN}{C_BOLD}{'─'*70}{C_END}")
    print(f"{C_GREEN}{C_BOLD}Comparing: {name}{C_END}")
    print(f"{C_GREEN}{C_BOLD}{'─'*70}{C_END}\n")

    # Length check
    py_len = len(rknpu_py_bytes)
    comp_len = len(rknpu_compiler_bytes)

    print(f"Length comparison:")
    print(f"  rknpu-py:        {py_len} bytes")
    print(f"  rknpu-compiler:   {comp_len} bytes")

    if py_len != comp_len:
        print(f"  {C_RED}X LENGTH MISMATCH!{C_END}")
        return False
    else:
        print(f"  {C_GREEN}OK Length matches{C_END}")

    print()

    # Byte-by-byte comparison
    differences = []
    for i, (py_b, comp_b) in enumerate(zip(rknpu_py_bytes, rknpu_compiler_bytes)):
        if py_b != comp_b:
            differences.append(i)

    if len(differences) == 0:
        print(f"  {C_GREEN}OK PERFECT MATCH - All bytes identical!{C_END}")
        return True

    print(f"  {C_RED}X FOUND {len(differences)} differing byte(s){C_END}\n")

    # Show first 50 differences
    print(f"{C_YELLOW}First 50 byte differences:{C_END}")
    header = f"{'Offset':<10} {'rknpu-py':<12} {'rknpu-comp':<12} {'Delta':<10}"
    print(header)
    print(f"{'-'*60}")

    for offset in differences[:50]:
        py_b = rknpu_py_bytes[offset]
        comp_b = rknpu_compiler_bytes[offset]
        delta = comp_b - py_b

        py_str = f"0x{py_b:02x}"
        comp_str = f"0x{comp_b:02x}"
        delta_str = f"{delta:+d}"

        # Color code significant differences
        if abs(delta) >= 16:
            delta_str = f"{C_RED}{delta_str}{C_END}"
        elif abs(delta) >= 4:
            delta_str = f"{C_YELLOW}{delta_str}{C_END}"

        print(f"{offset:<10} {py_str:<12} {comp_str:<12} {delta_str:<10}")

    if len(differences) > 50:
        print(f"\n  ... and {len(differences) - 50} more differences")

    # Analyze by position (uint64 words)
    print(f"\n{C_YELLOW}Analysis by uint64 word position:{C_END}")

    word_diffs = {}
    for offset in differences:
        word_idx = offset // 8
        byte_idx = offset % 8
        if word_idx not in word_diffs:
            word_diffs[word_idx] = []
        word_diffs[word_idx].append(byte_idx)

    print(f"  {len(word_diffs)} uint64 word(s) differ")

    # Show affected words
    for word_idx in sorted(word_diffs.keys())[:10]:
        byte_indices = word_diffs[word_idx]

        # Get full uint64 values
        py_word = int.from_bytes(rknpu_py_bytes[word_idx*8:word_idx*8+8], 'little')
        comp_word = int.from_bytes(rknpu_compiler_bytes[word_idx*8:word_idx*8+8], 'little')

        print(f"\n  Word {word_idx}: bytes {byte_indices} differ")
        print(f"    rknpu-py:        0x{py_word:016x}")
        print(f"    rknpu-compiler:   0x{comp_word:016x}")

        # Decode hi/lo 32-bit parts
        py_hi = py_word & 0xFFFFFFFF
        py_lo = (py_word >> 32) & 0xFFFFFFFF
        comp_hi = comp_word & 0xFFFFFFFF
        comp_lo = (comp_word >> 32) & 0xFFFFFFFF

        print(f"    hi: 0x{py_hi:08x} -> 0x{comp_hi:08x}")
        print(f"    lo: 0x{py_lo:08x} -> 0x{comp_lo:08x}")

    if len(word_diffs) > 10:
        print(f"\n  ... and {len(word_diffs) - 10} more words")

    return False


def compare_all():
    """Run comparison for multiple elementwise shapes."""
    results = []

    for H, C, desc in TEST_SHAPES:
        print(f"\n{C_BOLD}{'='*70}{C_END}")
        print(f"{C_BOLD}TEST: H={H}, C={C} - {desc}{C_END}")
        print(f"{C_BOLD}{'='*70}{C_END}\n")

        try:
            # Extract from rknpu-py
            py_regcmds = extract_rknpu_py_regcmds(H, C)

            # Extract from rknpu-compiler
            comp_regcmds = extract_rknpu_compiler_regcmds(H, C)

            # Compare each submit
            all_match = True
            for i, (py_reg, comp_reg) in enumerate(zip(py_regcmds, comp_regcmds)):
                match = compare_regcmd_bytes(f"Submit {i+1}", py_reg, comp_reg)
                if not match:
                    all_match = False

            results.append({
                'H': H, 'C': C, 'desc': desc,
                'match': all_match,
                'py_submits': len(py_regcmds),
                'comp_submits': len(comp_regcmds),
            })

        except Exception as e:
            print(f"{C_RED}X EXCEPTION: {e}{C_END}")
            import traceback
            traceback.print_exc()
            results.append({
                'H': H, 'C': C, 'desc': desc,
                'match': False,
                'error': str(e),
            })

    # Summary
    print(f"\n{C_GREEN}{C_BOLD}{'='*70}{C_END}")
    print(f"{C_GREEN}{C_BOLD}SUMMARY{C_END}")
    print(f"{C_GREEN}{C_BOLD}{'='*70}{C_END}\n")

    print(f"{'Test':<30} {'Py':<8} {'Comp':<8} {'Match':<10}")
    print(f"{'-'*60}")

    for r in results:
        match_str = f"{C_GREEN}YES{C_END}" if r.get('match', False) else f"{C_RED}NO{C_END}"
        py_subs = r.get('py_submits', '-')
        comp_subs = r.get('comp_submits', '-')
        print(f"{r['desc']:<30} {py_subs:<8} {comp_subs:<8} {match_str:<10}")

    all_match = all(r.get('match', False) for r in results)

    print()
    if all_match:
        print(f"{C_GREEN}OK ALL TESTS PASSED - RegCmds are identical!{C_END}")
        print(f"{C_GREEN}OK Safe to try real hardware execution{C_END}")
    else:
        print(f"{C_RED}X REGCMD MISMATCHES DETECTED{C_END}")
        print(f"{C_RED}X DO NOT run real hardware - will likely crash!{C_END}")

    print(f"{C_GREEN}{C_BOLD}{'='*70}{C_END}\n")

    return 0 if all_match else 1


if __name__ == "__main__":
    sys.exit(compare_all())
