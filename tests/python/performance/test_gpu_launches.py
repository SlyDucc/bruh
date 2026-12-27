"""Verify CUDA activity accounting on CPU with a mix of device and dispatch events."""

from types import SimpleNamespace

import pytest
from check_stage1_gpu import launches_per_step
from torch.profiler import DeviceType


def test_count_device_work_once_per_step():
    events = [
        SimpleNamespace(device_type=DeviceType.CPU, name="cudaLaunchKernel"),
        SimpleNamespace(device_type=DeviceType.CUDA, name="kernel"),
        SimpleNamespace(device_type=DeviceType.CUDA, name="memcpy"),
        SimpleNamespace(device_type=DeviceType.CUDA, name="memset"),
    ]
    assert launches_per_step(events, steps=2) == 1.5


def test_no_device_events_is_a_failed_measurement():
    with pytest.raises(RuntimeError, match="No GPU activities"):
        launches_per_step([SimpleNamespace(device_type=DeviceType.CPU)], steps=1)
