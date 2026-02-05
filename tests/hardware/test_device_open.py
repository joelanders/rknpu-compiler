#!/usr/bin/env python3
"""Simple test: Can we open the RKNPU device?"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

def main():
    print("=" * 60)
    print("TEST: Can we open /dev/rknpu?")
    print("=" * 60)
    print()

    # Check if device exists
    device_path = "/dev/rknpu"
    if not os.path.exists(device_path):
        print(f"Device {device_path} does not exist")
        print()
        print("This is expected if not on RK3588 hardware")
        print("or if the NPU driver is not loaded.")
        return 0

    print(f"Found {device_path}")

    # Try to get device info
    stat = os.stat(device_path)
    print(f"  Device major: {os.major(stat.st_rdev)}")
    print(f"  Device minor: {os.minor(stat.st_rdev)}")
    print(f"  Permissions: {oct(stat.st_mode)}")
    print()

    # Try to open it
    try:
        fd = os.open(device_path, os.O_RDWR)
        print(f"SUCCESS: Opened {device_path} (fd={fd})")
        os.close(fd)
        return 0
    except OSError as e:
        print(f"ERROR: Failed to open: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
