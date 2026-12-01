"""Save and load a whole JaxLife world state (all agents, genomes, terrain) with its config."""

from __future__ import annotations

import pathlib
import pickle

import jax

FORMAT = 1


def save(
    path, config: dict, brain_types, world_state, meta: dict | None = None, shares: dict | None = None
) -> pathlib.Path:
    """Writes {format, config, brain_types, shares, meta, world_state} as a pickle (arrays copied to the host).

    `shares` is the MixedBrain share of each brain type, or None for a plain JaxLife brain.
    """
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "format": FORMAT,
        "config": dict(config),
        "brain_types": list(brain_types),
        "shares": dict(shares) if shares else None,
        "meta": dict(meta or {}),
        "world_state": jax.device_get(world_state),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)
    return path


def load(path) -> dict:
    """Reads a snapshot written by save(). Only load files you trust: this is pickle."""
    with open(path, "rb") as f:
        data = pickle.load(f)  # noqa: S301 - local files written by save()
    if data.get("format") != FORMAT:
        raise ValueError(f"{path}: unknown snapshot format {data.get('format')!r}")
    return data
