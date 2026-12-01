"""Save and load a whole JaxLife world state (all agents, genomes, terrain) with its config, or only some genomes."""

from __future__ import annotations

import json
import pathlib
import pickle

import jax
import numpy as np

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
    return _upgrade_snapshot(data)


def _upgrade_snapshot(data: dict) -> dict:
    """Adds parts that newer brains have to the genomes and brain states of older snapshots.

    Hebbian agents saved before the memory or the starting weights existed get memory genes that do nothing,
    zero starting weights, and an empty memory state (brains/hebbian.py, upgrade_genome), so they act as before.
    """
    a = data["world_state"].agent_states
    genome, hidden = a.genome_params, a.hidden_state_params
    if not (isinstance(genome, dict) and "hebbian" in genome.get("params", {}) and "hebbian" in hidden):
        return data
    from evolutionary_neural_networks.brains.hebbian import n_inputs, upgrade_carry, upgrade_genome

    hebbian = upgrade_genome(genome["params"]["hebbian"], n_in=n_inputs(data["config"]))
    genome = {**genome, "params": {**genome["params"], "hebbian": hebbian}}
    hidden = {**hidden, "hebbian": upgrade_carry(hidden["hebbian"])}
    a = a.replace(genome_params=jax.device_get(genome), hidden_state_params=jax.device_get(hidden))
    return {**data, "world_state": data["world_state"].replace(agent_states=a)}


GENOMES_FORMAT = 1


def _flatten(tree, prefix: str) -> dict:
    """{"prefix/key/key": array} for a nested dict of arrays."""
    if isinstance(tree, dict) or hasattr(tree, "items"):
        out = {}
        for k, v in tree.items():
            if "/" in str(k):
                raise ValueError(f"genome key {k!r} contains '/'")
            out.update(_flatten(v, f"{prefix}/{k}"))
        return out
    return {prefix: np.asarray(tree)}


def _unflatten(flat: dict, prefix: str) -> dict:
    tree: dict = {}
    for key, value in flat.items():
        parts = key[len(prefix) + 1 :].split("/")
        node = tree
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    return tree


def save_genomes(
    path, config: dict, brain_types, genome_params, agents: list[dict], shares: dict | None = None, meta=None
) -> pathlib.Path:
    """Writes the genomes of some agents (no world) to an .npz file that load_genomes() reads.

    `genome_params` has the world's genome structure with one row for each entry of `agents` (dicts such as
    {"slot", "type", "food", "skill"}, JSON only). The config and brain types go in too, because a genome fits
    only a world with the same brain types, sizes, and observations. The file holds no pickle.
    """
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flat = _flatten(jax.device_get(genome_params), "genome")
    rows = {v.shape[0] if v.ndim else None for v in flat.values()}
    if rows != {len(agents)}:
        raise ValueError(f"genome arrays have {sorted(rows, key=str)} rows, but there are {len(agents)} agents")
    info = {
        "format": GENOMES_FORMAT,
        "config": dict(config),
        "brain_types": list(brain_types),
        "shares": dict(shares) if shares else None,
        "agents": list(agents),
        "meta": dict(meta or {}),
    }
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, info=np.array(json.dumps(info)), **flat)
    tmp.replace(path)
    return path


def load_genomes(path) -> dict:
    """Reads a file written by save_genomes(): {format, config, brain_types, shares, agents, meta, genome_params}.

    `genome_params` is a nested dict of numpy arrays with one row for each agent.
    """
    with np.load(path, allow_pickle=False) as z:
        info = json.loads(str(z["info"]))
        if info.get("format") != GENOMES_FORMAT:
            raise ValueError(f"{path}: unknown genome file format {info.get('format')!r}")
        flat = {k: z[k] for k in z.files if k.startswith("genome/")}
    genome = _unflatten(flat, "genome")
    if "hebbian" in genome.get("params", {}):
        from evolutionary_neural_networks.brains.hebbian import n_inputs, upgrade_genome

        hebbian = jax.device_get(upgrade_genome(genome["params"]["hebbian"], n_in=n_inputs(info["config"])))
        genome = {**genome, "params": {**genome["params"], "hebbian": hebbian}}
    return {**info, "genome_params": genome}
