"""Check CUDA layout and symbol compatibility before any FFI target reaches JAX."""

import ctypes
import hashlib
from pathlib import Path
from types import SimpleNamespace

import jax
import pytest

from sim import native

_HANDLERS = ("sim_ticks", "sim_pipe", "sim_reset", "sim_step", "bruh_observe")


@pytest.fixture
def supplement(monkeypatch):
    # Mirror the compiled CPU exports under their CUDA names. No function pointer is executed on a GPU.
    host = native._library
    layout = {name: getattr(host, name) for name in ("sim_tables", "sim_body_tables", "sim_body_options")}
    handlers = {f"{name}_cuda": getattr(host, f"{name}_cpu") for name in _HANDLERS}
    candidate = SimpleNamespace(_name="supplement", **layout, **handlers, enn_downhill=host.sim_pipe_cpu)
    installed = []
    monkeypatch.setattr(native, "_cuda_library", None)
    monkeypatch.setattr(
        jax.ffi, "register_ffi_target", lambda name, capsule, platform: installed.append((name, platform))
    )
    return candidate, installed


@pytest.mark.parametrize("field", ("sim_tables", "sim_body_tables", "sim_body_options"))
def test_rejects_reordered_layout_before_registering_targets(supplement, field):
    candidate, installed = supplement
    entries = getattr(candidate, field)().split()
    setattr(candidate, field, lambda: b" ".join(reversed(entries)))
    with pytest.raises(ValueError, match="layouts differ"):
        native.register_cuda_backend(candidate)
    assert not installed
    assert native._cuda_library is None


@pytest.mark.parametrize("field", ("bruh_observe_cuda", "enn_downhill"))
def test_missing_handler_does_not_register_other_targets(supplement, field):
    candidate, installed = supplement
    delattr(candidate, field)
    with pytest.raises(AttributeError, match=field):
        native.register_cuda_backend(candidate)
    assert not installed
    assert native._cuda_library is None


def test_incomplete_combined_build_leaves_cpu_unregistered(supplement, monkeypatch):
    candidate, installed = supplement
    host = native._library
    for name in _HANDLERS:
        setattr(candidate, f"{name}_cpu", getattr(host, f"{name}_cpu"))
    candidate.sim_workspace = host.sim_workspace
    candidate.sim_agent_workspace = host.sim_agent_workspace
    del candidate.bruh_observe_cuda
    monkeypatch.setattr(ctypes, "CDLL", lambda path: candidate)
    monkeypatch.setattr(native, "_library", None)
    monkeypatch.setattr(native, "_tables", ())
    with pytest.raises(AttributeError, match="bruh_observe_cuda"):
        native.register(host._name)
    assert not installed
    assert native._tables == ()
    assert native._library is native._cuda_library is None


def test_accepts_matching_layout_once(supplement):
    candidate, installed = supplement
    native.register_cuda_backend(candidate)
    native.register_cuda_backend(candidate)
    assert installed == [(name, "CUDA") for name in (*_HANDLERS, "enn_downhill")]


def test_registration_records_the_loaded_binary(monkeypatch):
    path = Path(native._library._name)
    monkeypatch.setenv("SIM_LIBRARY", "a-different-library")
    info = native.replay_settings()
    assert info["libraries"]["cpu"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    if native._cuda_library is native._library:
        assert info["libraries"]["cuda"] == info["libraries"]["cpu"]
    if jax.default_backend() == "gpu":
        assert info["multiply_add"] == "separate"
    with native.reference():
        reference = native.replay_settings()
        assert reference["reference"] and reference["multiply_add"] is None


def test_replay_uses_registered_bytes_even_after_replacement(supplement, tmp_path):
    library, _ = supplement
    path = tmp_path / "lib.so"
    library._name = str(path)
    path.write_bytes(b"original")
    native.register_cuda_backend(library)
    path.write_bytes(b"replacement")
    cuda = native.replay_settings()["libraries"]["cuda"]
    assert cuda["sha256"] == hashlib.sha256(b"original").hexdigest()
    assert cuda["sim_revision"] is None


def test_unregistered_device_has_no_native_policy(monkeypatch):
    monkeypatch.setattr(native, "_library", None)
    monkeypatch.setattr(native, "_cuda_library", None)
    assert native.replay_settings() == {"libraries": {}, "reference": False, "multiply_add": None}


@pytest.mark.skipif(jax.default_backend() != "cpu", reason="CPU tracing policy")
@pytest.mark.parametrize("fuses", [False, True])
def test_replay_describes_the_cpu_option_actually_sent_to_sim(monkeypatch, fuses):
    monkeypatch.setattr(native, "_cpu_fuses_multiply_add", lambda: fuses)
    with jax.disable_jit(False):
        assert native.replay_settings()["multiply_add"] == ("fused" if fuses else "separate")
    with jax.disable_jit():
        assert native.replay_settings()["multiply_add"] == "separate"
