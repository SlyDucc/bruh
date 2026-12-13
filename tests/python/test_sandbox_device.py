"""Contract tests for viewer device auto-select, JAX cache, and CLI flags (273 section 3.1).

Stdlib-only by design: this module must not need jax imported to exercise
`viewer.device`, so it also asserts that module imports neither jax nor numpy.
"""

import ast
import pathlib

import pytest

from evolutionary_neural_networks.viewer import device as device_mod
from evolutionary_neural_networks.viewer import matter as matter_cli
from evolutionary_neural_networks.viewer.device import (
    GPU_FREE_MARGIN_MB,
    GPU_FREE_MAX_UTIL,
    GPU_FREE_MIN_FREE_MB,
    SANDBOX_MEM_FRACTION,
    configure_jax_cache,
    is_gpu_free,
    select_viewer_device,
)

pytestmark = pytest.mark.xdist_group("world")


def _free_status(**overrides):
    status = {"name": "FakeGPU", "memory_used_mb": 100, "memory_total_mb": 16000, "utilization": 0}
    status.update(overrides)
    return status


def test_select_device_sandbox_auto_gpu_when_free() -> None:
    assert GPU_FREE_MARGIN_MB == 1024
    assert GPU_FREE_MIN_FREE_MB == 3000
    assert GPU_FREE_MAX_UTIL == 20
    assert SANDBOX_MEM_FRACTION == "0.20"
    assert is_gpu_free(_free_status()) is True
    # 1.5 GB held by another job on a 12 GB card still leaves the GPU free.
    assert is_gpu_free(_free_status(memory_used_mb=1500, memory_total_mb=12000, utilization=5)) is True
    # Exactly the required free memory (max(3000, 20% of 16000 + 1024) = 4224) is free.
    assert is_gpu_free(_free_status(memory_used_mb=16000 - 4224, memory_total_mb=16000, utilization=20)) is True
    device, reason, updates = select_viewer_device(
        sandbox=True, gpu=False, cpu=False, env={}, probe=lambda: _free_status()
    )
    assert device == "gpu"
    assert "GPU" in reason
    assert updates == {"XLA_PYTHON_CLIENT_MEM_FRACTION": "0.20"}
    # An already-set mem fraction is respected, not overridden.
    device, _, updates = select_viewer_device(
        sandbox=True,
        gpu=False,
        cpu=False,
        env={"XLA_PYTHON_CLIENT_MEM_FRACTION": "0.50"},
        probe=lambda: _free_status(),
    )
    assert device == "gpu" and updates == {}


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
        device, reason, updates = select_viewer_device(
            sandbox=True, gpu=False, cpu=False, env={}, probe=lambda s=status: s
        )
        assert device == "cpu", status
        assert updates == {"JAX_PLATFORMS": "cpu"}, status
        assert reason


def test_select_device_respects_flags_and_jax_platforms_env() -> None:
    # --cpu forces cpu, --gpu forces gpu with the 0.20 VRAM cap if unset.
    assert select_viewer_device(sandbox=False, gpu=False, cpu=True, env={})[:1] == ("cpu",)
    cpu = select_viewer_device(sandbox=True, gpu=False, cpu=True, env={}, probe=lambda: _free_status())
    assert cpu == ("cpu", "--cpu flag", {"JAX_PLATFORMS": "cpu"})
    gpu = select_viewer_device(sandbox=False, gpu=True, cpu=False, env={})
    assert gpu == ("gpu", "--gpu flag", {"XLA_PYTHON_CLIENT_MEM_FRACTION": "0.20"})
    gpu_set = select_viewer_device(sandbox=False, gpu=True, cpu=False, env={"XLA_PYTHON_CLIENT_MEM_FRACTION": "0.75"})
    assert gpu_set[0] == "gpu" and gpu_set[2] == {}
    # Non-sandbox default opts into CPU explicitly.
    default = select_viewer_device(sandbox=False, gpu=False, cpu=False, env={})
    assert default == ("cpu", "default (pass --gpu to opt in)", {"JAX_PLATFORMS": "cpu"})
    # An explicit JAX_PLATFORMS is never overridden, but a GPU chosen through it
    # still gets the 0.20 memory cap unless the env already sets the fraction.
    for platforms, expected, updates in (
        ("cpu", "cpu", {}),
        ("gpu", "gpu", {"XLA_PYTHON_CLIENT_MEM_FRACTION": "0.20"}),
    ):
        got = select_viewer_device(sandbox=True, gpu=False, cpu=False, env={"JAX_PLATFORMS": platforms})
        assert got[0] == expected and got[2] == updates, platforms
    capped = select_viewer_device(
        sandbox=True,
        gpu=False,
        cpu=False,
        env={"JAX_PLATFORMS": "gpu", "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.50"},
    )
    assert capped[0] == "gpu" and capped[2] == {}
    with pytest.raises(ValueError):
        select_viewer_device(sandbox=False, gpu=True, cpu=True, env={})
    # device.py stays stdlib-only: no jax or numpy imports.
    tree = ast.parse(pathlib.Path(device_mod.__file__).read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "jax" not in imported and "numpy" not in imported


def test_configure_jax_cache_defaults_and_opt_out(tmp_path) -> None:
    env: dict[str, str] = {}
    cache_dir = tmp_path / "jax"
    result = configure_jax_cache(env, default_dir=cache_dir)
    assert result == cache_dir
    assert env == {
        "JAX_COMPILATION_CACHE_DIR": str(cache_dir),
        "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0",
        "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES": "-1",
    }
    # setdefault: pre-set values survive a second call.
    env["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "5"
    assert configure_jax_cache(env, default_dir=tmp_path / "other") == cache_dir
    assert env["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] == "5"
    # Default derivation lands under <repo_root>/.cache (or the home fallback).
    derived = configure_jax_cache({})
    assert derived is not None and derived.name in ("jax", "enn-jax")
    if derived.name == "jax":
        assert derived.parent.name == ".cache"
    # Opt-out: nothing is set and None comes back.
    opt_out = {"ENN_NO_JAX_CACHE": "1"}
    assert configure_jax_cache(opt_out, default_dir=cache_dir) is None
    assert opt_out == {"ENN_NO_JAX_CACHE": "1"}


def test_cli_parse_new_sandbox_flags(capsys) -> None:
    args = matter_cli.parse_args([])
    assert args.cpu is False and args.physics_ticks == 4 and args.no_warmup is False
    assert args.gpu is False and args.port == 8080
    args = matter_cli.parse_args(["--sandbox", "--cpu", "--physics-ticks", "8", "--no-warmup"])
    assert args.sandbox is True and args.cpu is True
    assert args.physics_ticks == 8 and args.no_warmup is True
    for argv in (["--gpu", "--cpu"], ["--physics-ticks", "0"], ["--physics-ticks", "17"]):
        with pytest.raises(SystemExit) as exc:
            matter_cli.parse_args(argv)
        assert exc.value.code == 2
        assert capsys.readouterr().err.strip()
