"""Capture provenance and effective configuration for stage runs."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

from evolutionary_neural_networks.brains.io import BrainConfig
from evolutionary_neural_networks.scenarios.world.rollout import growing_rollout_backend
from evolutionary_neural_networks.sim_adapter import native


def _git_state() -> tuple[str | None, bool | None]:
    """Read the source checkout, or return unknown when Git is unavailable."""
    source = Path(__file__).resolve().parent
    try:

        def git(*args):
            return subprocess.check_output(
                ["git", "-C", str(source), *args], stderr=subprocess.DEVNULL, text=True, timeout=5
            ).strip()

        commit = git("rev-parse", "--verify", "HEAD")
        dirty = bool(git("status", "--porcelain", "--untracked-files=normal"))
        return commit, dirty
    except (OSError, subprocess.SubprocessError):
        return None, None


def capture_replay() -> dict:
    """Record the numerical settings with each checkpoint even if the run stops before its summary."""
    device = torch.empty(0).device
    kind = torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine()
    return {
        "schema": 2,
        "backend": device.type,
        "device": str(device),
        "device_kinds": [kind],
        "torch": torch.__version__,
        "dtype": str(torch.get_default_dtype()),
        "threads": torch.get_num_threads(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "matmul_precision": torch.get_float32_matmul_precision(),
        "growing_rollout": growing_rollout_backend(device),
        **native.replay_settings(),
    }


def check_replay(saved: dict | None, current: dict) -> None:
    """Let a population continue across environments, including archives from before replay records."""
    if saved is None:
        return
    if not isinstance(saved, dict) or saved.get("schema") != current["schema"]:
        warnings.warn("Unknown checkpoint replay schema. Cannot compare settings.", stacklevel=2)
        return
    changed = sorted(key for key, value in current.items() if key not in saved or saved[key] != value)
    if changed:
        warnings.warn(f"Replay settings changed on resume: {', '.join(changed)}. Results can differ.", stacklevel=2)


def capture_run_environment(argv: list[str] | None = None) -> dict:
    """Capture provenance before a run writes output; retain argument boundaries."""
    commit, dirty = _git_state()
    replay = capture_replay()
    command = list(sys.orig_argv) if argv is None else [sys.executable, sys.argv[0], *argv]
    return {
        "commit": commit,
        "dirty": dirty,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "replay": replay,
        "devices": [{"id": replay["device"], "platform": replay["backend"], "kind": replay["device_kinds"][0]}],
        "command": command,
    }


def complete_run_manifest(environment: dict, args, brain_config: BrainConfig | dict) -> dict:
    """Add effective CLI arguments, brain config, and their canonical SHA-256 hash.

    The hash covers these two recorded inputs, not implicit code defaults or
    the contents of files named by a path. The commit and dirty flag capture
    source provenance separately.
    """
    config = {
        "arguments": vars(args),
        "brain": brain_config.to_dict() if isinstance(brain_config, BrainConfig) else brain_config,
    }
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":"), default=_json_value, allow_nan=False)
    return {**environment, "config": json.loads(encoded), "config_sha256": hashlib.sha256(encoded.encode()).hexdigest()}


def plain_arguments(args) -> dict:
    """Return the CLI arguments as JSON values, in the form that the manifest records."""
    return json.loads(json.dumps(vars(args), default=_json_value, allow_nan=False))


def _json_value(value):
    """Encode supported non-JSON configuration values without hiding errors."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported configuration value: {type(value).__name__}")
