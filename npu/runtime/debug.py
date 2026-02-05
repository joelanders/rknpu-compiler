# SPDX-License-Identifier: GPL-3.0-or-later
"""Debug logging utilities for NPU runtime.

Provides logging functions for Device operations (alloc, sync, submit, etc.).
Mirrors the debug module from rknpu-py.
"""

import os

# Check for DRY_RUN environment variable
DRY_RUN = os.environ.get('RKNPU_DRY_RUN', '0') == '1'

# Enable/disable debug logging
DEBUG = os.environ.get('RKNPU_DEBUG', '0') == '1'


def log_alloc(buf):
    """Log buffer allocation."""
    if DEBUG:
        print(f"[DEBUG] Allocated buffer: handle={buf.handle}, size={buf.size}, dma_addr=0x{buf.dma_addr:x}")


def log_sync_to_device(buf, label=""):
    """Log sync to device operation."""
    if DEBUG:
        print(f"[DEBUG] Sync to device: {label} size={buf.size}, dma_addr=0x{buf.dma_addr:x}")


def log_sync_from_device(buf, label=""):
    """Log sync from device operation."""
    if DEBUG:
        print(f"[DEBUG] Sync from device: {label} size={buf.size}, dma_addr=0x{buf.dma_addr:x}")


def log_submit(submit_struct, task_bytes, core_mask):
    """Log task submission."""
    if DEBUG:
        print(f"[DEBUG] Submit: core_mask=0x{core_mask:x}, flags=0x{submit_struct.flags:x}, "
              f"task_start={submit_struct.task_start}, task_number={submit_struct.task_number}")


def log_reset():
    """Log NPU reset."""
    if DEBUG:
        print("[DEBUG] NPU reset")
