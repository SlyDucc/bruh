"""Viewer device selection and command-line overrides."""

import ast
import pathlib

import pytest

from evolutionary_neural_networks.viewer import device as device_mod
from evolutionary_neural_networks.viewer import matter as matter_cli
from evolutionary_neural_networks.viewer.device import (
    GPU_FREE_MARGIN_MB,
    GPU_FREE_MAX_UTIL,
    GPU_FREE_MIN_FREE_MB,
    is_gpu_free,
    select_viewer_device,
)


def _free_status(**overrides):
    status = {"name": "FakeGPU", "memory_used_mb": 100, "memory_total_mb": 16000, "utilization": 0}
    status.update(overrides)
    return status


def test_select_device_sandbox_auto_gpu_when_free() -> None:
    assert GPU_FREE_MARGIN_MB == 1024
    assert GPU_FREE_MIN_FREE_MB == 3000
    assert GPU_FREE_MAX_UTIL == 20
    assert is_gpu_free(_free_status()) is True
    # 1.5 GB held by another job on a 12 GB card still leaves the GPU free.
    assert is_gpu_free(_free_status(memory_used_mb=1500, memory_total_mb=12000, utilization=5)) is True
    # Exactly the required free memory (max(3000, 20% of 16000 + 1024) = 4224) is free.
    assert is_gpu_free(_free_status(memory_used_mb=16000 - 4224, memory_total_mb=16000, utilization=20)) is True
    device, reason = select_viewer_device(
        sandbox=True, gpu=False, cpu=False, cuda_available=lambda: True, probe=_free_status
    )
    assert device == "cuda"
    assert "GPU" in reason


def test_select_device_sandbox_falls_back_to_cpu_when_gpu_busy_or_missing() -> None:
    busy = [
        # Free memory (16000 - 12000 = 4000) below the required 4224 MB.
        _free_status(memory_used_mb=12000, memory_total_mb=16000),
        # One MB short of the 3000 MB floor on a small card.
        _free_status(memory_used_mb=100, memory_total_mb=100 + GPU_FREE_MIN_FREE_MB - 1),
        _free_status(utilization=GPU_FREE_MAX_UTIL + 1),
        None,
    ]
    for status in busy:
        assert is_gpu_free(status) is False
        device, reason = select_viewer_device(
            sandbox=True, gpu=False, cpu=False, cuda_available=lambda: True, probe=lambda s=status: s
        )
        assert device == "cpu", status
        assert reason
    device, reason = select_viewer_device(
        sandbox=True, gpu=False, cpu=False, cuda_available=lambda: False, probe=_free_status
    )
    assert device == "cpu" and reason


def test_device_flags_and_native_support() -> None:
    def choose(*, sandbox=False, cpu=False, gpu=False, available=True):
        return select_viewer_device(
            sandbox=sandbox, gpu=gpu, cpu=cpu, cuda_available=lambda: available, probe=_free_status
        )

    assert choose()[0] == "cpu"
    assert choose(cpu=True) == ("cpu", "--cpu flag")
    assert choose(sandbox=True, cpu=True) == ("cpu", "--cpu flag")
    assert choose(gpu=True) == ("cuda", "--gpu flag")
    with pytest.raises(ValueError, match="CUDA"):
        choose(gpu=True, available=False)
    with pytest.raises(ValueError):
        choose(gpu=True, cpu=True)


def test_device_probe_imports_no_tensor_library():
    tree = ast.parse(pathlib.Path(device_mod.__file__).read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert {"torch", "numpy"}.isdisjoint(imported)


def test_cli_parse_new_sandbox_flags(capsys) -> None:
    args = matter_cli.parse_args([])
    assert args.cpu is False and args.physics_ticks is None
    assert args.gpu is False and args.port == 8080
    args = matter_cli.parse_args(["--sandbox", "--cpu", "--physics-ticks", "8"])
    assert args.sandbox is True and args.cpu is True
    assert args.physics_ticks == 8
    for argv in (["--gpu", "--cpu"], ["--physics-ticks", "0"], ["--physics-ticks", "17"]):
        with pytest.raises(SystemExit) as exc:
            matter_cli.parse_args(argv)
        assert exc.value.code == 2
        assert capsys.readouterr().err.strip()
