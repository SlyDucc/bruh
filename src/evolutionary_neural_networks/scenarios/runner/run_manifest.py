"""Capture provenance and effective configuration for stage runs."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import jax
import numpy as np

from evolutionary_neural_networks.brains.io import BrainConfig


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


def capture_run_environment(argv: list[str] | None = None) -> dict:
    """Capture provenance before a run writes output; retain argument boundaries."""
    commit, dirty = _git_state()
    command = list(sys.orig_argv) if argv is None else [sys.executable, sys.argv[0], *argv]
    return {
        "commit": commit,
        "dirty": dirty,
        "python_version": platform.python_version(),
        "jax_version": jax.__version__,
        "numpy_version": np.__version__,
        "devices": [
            {"id": str(device), "platform": device.platform, "kind": device.device_kind} for device in jax.devices()
        ],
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
