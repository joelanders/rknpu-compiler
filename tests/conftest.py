"""Pytest configuration: auto-detect NPU hardware."""

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "hw: requires NPU hardware")


def _detect_npu():
    """Try to open the NPU device. Returns True if available."""
    try:
        from npu.runtime.device import Device
        d = Device()
        d.close()
        return True
    except Exception:
        return False


# Cache at import time so we only probe once per session.
NPU_AVAILABLE = _detect_npu()


def pytest_collection_modifyitems(config, items):
    """Skip tests marked @pytest.mark.hw when no NPU is present."""
    if NPU_AVAILABLE:
        return
    skip_hw = pytest.mark.skip(reason="No NPU hardware detected")
    for item in items:
        if "hw" in item.keywords:
            item.add_marker(skip_hw)
