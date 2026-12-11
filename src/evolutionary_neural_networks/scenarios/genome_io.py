"""Save and load evolved genomes as single `.npz` files (ADR 0013 replay).

One file holds a JSON metadata string under `meta_json` (the brain
config, the leaf keys, and caller metadata) plus one array per genome
leaf under `leaf__<key>`. Nested dict leaves flatten with `/` as the
separator. Saving uses `np.savez` with no pickling, and loading uses
`allow_pickle=False`, so a genome file is plain arrays plus JSON.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

_SEP = "/"


def _flatten(genome: dict, prefix: str = "") -> dict:
    """Flatten nested dict leaves into `a/b` keyed arrays."""
    flat: dict = {}
    for key, value in genome.items():
        full = f"{prefix}{_SEP}{key}" if prefix else str(key)
        if isinstance(value, dict):
            flat.update(_flatten(value, full))
        else:
            flat[full] = value
    return flat


def _unflatten(flat: dict) -> dict:
    """Rebuild the nested dict that `_flatten` split apart."""
    root: dict = {}
    for key, value in flat.items():
        node = root
        parts = key.split(_SEP)
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return root


def save_genome(path: Path, genome: dict, brain_config: dict, metadata: dict | None = None) -> Path:
    """Write `genome` plus its brain config to one `.npz` file and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flat = _flatten(genome)
    meta = {"brain_config": brain_config, "leaf_keys": sorted(flat), "metadata": metadata or {}}
    arrays = {"meta_json": np.asarray(json.dumps(meta))}
    for key, value in flat.items():
        arrays[f"leaf__{key}"] = np.asarray(value)
    np.savez(path, **arrays)
    return path


def load_genome(path: Path) -> tuple[dict, dict, dict]:
    """Load `(genome, brain_config, metadata)` from a `save_genome` file.

    Raises `FileNotFoundError` for a missing file and `ValueError`
    for a corrupt or incomplete one.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"genome file not found: {path}")
    try:
        with np.load(path, allow_pickle=False) as data:
            names = set(data.files)
            if "meta_json" not in names:
                raise ValueError("missing meta_json entry")
            meta = json.loads(str(data["meta_json"]))
            flat = {}
            for key in meta["leaf_keys"]:
                array_name = f"leaf__{key}"
                if array_name not in names:
                    raise ValueError(f"missing leaf array {array_name!r}")
                flat[key] = jnp.asarray(data[array_name])
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        raise ValueError(f"corrupt genome file {path}: {exc}") from exc
    return _unflatten(flat), meta.get("brain_config", {}), meta.get("metadata", {})


def tile_genome(genome: dict, count: int) -> dict:
    """Broadcast one single-agent genome to `count` agents along axis 0."""
    count = int(count)
    if count < 1:
        raise ValueError(f"count must be 1 or more, not {count}")
    return jax.tree.map(lambda x: jnp.broadcast_to(jnp.asarray(x), (count,) + jnp.asarray(x).shape), genome)
