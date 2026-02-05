"""Pytest configuration for NPU compiler tests.

This conftest prevents accidental hardware access during test runs.
Tests that explicitly need real hardware must use the @real_hardware_test decorator.
"""

import pytest
import sys
from pathlib import Path

# Block hardware access during tests
_original_device = None

def _block_hardware_access():
    """Prevent rknpu Device from opening during tests."""
    try:
        # This needs to be done before any imports of rknpu
        sys.path.insert(0, str(Path(__file__).parent.parent / 'rknpu-py'))

        # Create a mock Device class that raises an error
        import rknpu.device
        _original_device = rknpu.device.Device

        class MockDevice:
            def __init__(self, *args, **kwargs):
                raise RuntimeError(
                    "ERROR: Attempted to open real NPU hardware during test!\n"
                    "Tests must use mock mode (use_real_hardware=False) or be marked "
                    "with @real_hardware_test decorator. This prevents system crashes."
                )

        rknpu.device.Device = MockDevice
    except:
        pass  # rknpu-py might not be available


# Run hardware blocking at pytest startup
_block_hardware_access()


@pytest.fixture
def mock_hardware(monkeypatch):
    """Fixture that ensures hardware access is blocked."""
    # This is a no-op since we already block at module level
    # but provides a clear indicator that the test uses mock hardware
    yield


def pytest_configure(config):
    """Configure pytest to add custom markers."""
    config.addinivalue_line(
        "markers", "real_hardware: mark test as requiring real NPU hardware"
    )
