"""Capture provenance and effective configuration for stage runs."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import warnings
from pathlib import Path

import jax
import jaxlib
import numpy as np

from evolutionary_neural_networks.brains.io import BrainConfig
from sim import native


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
    """Keep the tracing settings with a checkpoint even if the run stops before its summary."""
    return {
        "schema": 1,
        "backend": jax.default_backend(),
        "device_kinds": [device.device_kind for device in jax.devices()],
        "jax": jax.__version__,
        "jaxlib": jaxlib.__version__,
        "jit": not jax.config.jax_disable_jit,
        "x64": jax.config.x64_enabled,
        "prng": jax.config.jax_default_prng_impl,
        "threefry_partitionable": jax.config.jax_threefry_partitionable,
        "matmul_precision": jax.config.jax_default_matmul_precision,
        # The flags can include private paths. Compare the text without putting it in shared checkpoints.
        "xla_flags_sha256": hashlib.sha256(os.fsencode(os.environ.get("XLA_FLAGS", ""))).hexdigest(),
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
    command = list(sys.orig_argv) if argv is None else [sys.executable, sys.argv[0], *argv]
    return {
        "commit": commit,
        "dirty": dirty,
        "python_version": platform.python_version(),
        "jax_version": jax.__version__,
        "numpy_version": np.__version__,
        "replay": capture_replay(),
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
