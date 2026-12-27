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
from typing import Any

import numpy as np
import torch

from evolutionary_neural_networks.brains.io import BrainConfig, BrainObs
from evolutionary_neural_networks.tensors import as_numpy, tree_map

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


def _check_layers(genome: dict, config: BrainConfig) -> None:
    """Reject incomplete stacks before a migration can silently replace or drop a layer."""
    depth = config.residual_layers
    if not depth:
        if "layer_w" in genome or "layer_gate" in genome:
            raise ValueError("unexpected layer parameters for a brain with no residual layers")
        return
    m = config.hidden_max + config.n_outputs
    mask = genome.get("node_mask")
    if not isinstance(mask, (torch.Tensor, np.ndarray)) or mask.ndim not in (1, 2) or mask.shape[-1] != m:
        raise ValueError("node_mask does not match the residual layer width")
    layers = (*mask.shape[:-1], depth)
    for name, shape in (("layer_gate", layers), ("layer_w", (*layers, m, m))):
        value = genome.get(name)
        if not isinstance(value, (torch.Tensor, np.ndarray)) or value.shape != shape:
            raise ValueError(f"{name} must have shape {shape}")
        if torch.as_tensor(value).dtype != torch.float32:
            raise ValueError(f"{name} must have dtype float32")


def save_genome(path: Path, genome: dict, brain_config: BrainConfig, metadata: dict | None = None) -> Path:
    """Write `genome` plus its brain config to one `.npz` file and return the path."""
    _check_layers(genome, brain_config)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flat = _flatten(genome)
    meta = {"brain_config": brain_config.to_dict(), "leaf_keys": sorted(flat), "metadata": metadata or {}}
    arrays: dict[str, Any] = {"meta_json": np.asarray(json.dumps(meta))}
    for key, value in flat.items():
        array = as_numpy(value)
        if array.dtype.hasobject:
            raise ValueError(f"genome leaf {key!r} requires pickling")
        arrays[f"leaf__{key}"] = array
    np.savez(path, **arrays)
    return path


def load_genome(path: Path, *, defaults: BrainConfig | None = None) -> tuple[dict, BrainConfig, dict]:
    """Load `(genome, brain_config, metadata)` from a `save_genome` file.

    Raises `FileNotFoundError` for a missing file and `ValueError`
    for a corrupt or incomplete one.
    """
    genome, config, metadata = load_archive(path, defaults=defaults)
    if metadata.get("kind") == "population":
        raise ValueError("Use --init-population or --resume-population for a population archive")
    return genome, config, metadata


def load_archive(path: Path, *, defaults: BrainConfig | None = None) -> tuple[dict, BrainConfig, dict]:
    """Read a genome or a batch of genomes without modifying the leading axis."""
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
                flat[key] = torch.as_tensor(data[array_name])
    except (OSError, EOFError, ValueError, TypeError, KeyError, zipfile.BadZipFile) as exc:
        raise ValueError(f"corrupt genome file {path}: {exc}") from exc
    genome = _unflatten(flat)
    # A legacy archive has no layer weights even when the requested stage starts deeper.
    saved = {"GROW_RESIDUAL_LAYERS": 0, **(meta.get("brain_config") or {})}
    config = BrainConfig.from_dict(saved, defaults=defaults)
    _check_layers(genome, config)
    return genome, config, meta.get("metadata", {})


_NODE_VECTOR_LEAVES = ("node_mask", "retain", "oja", "stdp_f", "log_unit")
_NODE_MATRIX_LEAVES = (
    "abcde",
    "rule_offset",
    "hormone_emit",
    "hormone_rec_gain",
    "hormone_rec_bias",
    "hormone_rec_plast",
    "hormone_rec_phasic_bias",
    "hormone_rec_phasic_plast",
)
_DENSE_MATRIX_LEAVES = ("w0", "conn_mask")
# The settings that decide how many sight inputs come before the scalar inputs, and what each one means.
_SIGHT_FIELDS = (
    "spatial_cells",
    "spatial_channels",
    "retina",
    "retina_out_channels",
    "salience_far_heads",
    "salience_near_heads",
    "salience_far_rays",
)


def _dummy_obs(cfg: BrainConfig, *, device=None):
    """Return a zero observation shaped from `cfg` for template genome building."""
    return BrainObs.zeros(cfg, device=device)


def _node_blocks(old_h: int, new_h: int, old_out: int):
    return ((slice(0, old_h), slice(0, old_h)), (slice(old_h, old_h + old_out), slice(new_h, new_h + old_out)))


def _embed_layer_weights(old_arr, out, old_h: int, new_h: int, old_out: int):
    """Copy all four hidden/output blocks, leaving new coordinates at identity."""
    blocks = _node_blocks(old_h, new_h, old_out)
    for src_r, dst_r in blocks:
        for src_c, dst_c in blocks:
            out[: old_arr.shape[0], dst_r, dst_c] = old_arr[:, src_r, src_c]
    return out


def _embed_dense(
    name,
    old_arr,
    out,
    old_h: int,
    new_h: int,
    old_out: int,
    old_n_in: int,
    old_n_nodes: int,
    new_n_in: int,
):
    """Embed one dense `(m, n_nodes)` leaf, shifting outputs by `new_h - old_h` and node sources by input growth."""
    old_m = old_h + old_out
    if old_arr.shape != (old_m, old_n_nodes):
        raise ValueError(f"{name} shape {old_arr.shape} does not match old config")
    old_o_src = old_n_in + old_h
    new_o_src = new_n_in + new_h
    col_pairs = (
        (slice(0, old_n_in), slice(0, old_n_in)),
        (slice(old_n_in, old_o_src), slice(new_n_in, new_n_in + old_h)),
        (slice(old_o_src, old_n_nodes), slice(new_o_src, new_o_src + old_out)),
    )
    for src_r, dst_r in _node_blocks(old_h, new_h, old_out):
        for src_c, dst_c in col_pairs:
            out[dst_r, dst_c] = old_arr[src_r, src_c]
    return out


def _embed_node_vec(name, old_arr, out, old_h: int, new_h: int, old_out: int):
    """Embed one per-node vector leaf, shifting outputs to `new_h:` and activating every output in `node_mask`."""
    old_m = old_h + old_out
    if old_arr.ndim != 1 or old_arr.shape[0] != old_m:
        raise ValueError(f"{name} shape {old_arr.shape} does not match old config")
    out[:old_h] = old_arr[:old_h]
    out[new_h : new_h + old_out] = old_arr[old_h:old_m]
    if name == "node_mask":
        out[new_h:] = 1.0
    return out


def _embed_node_mat(name, old_arr, out, old_h: int, new_h: int, old_out: int):
    """Embed one per-node matrix leaf, shifting output columns from `old_h:` to `new_h:`."""
    old_m = old_h + old_out
    if old_arr.ndim != out.ndim or old_arr.shape[-1] != old_m or old_arr.shape[0] > out.shape[0]:
        raise ValueError(f"{name} shape {old_arr.shape} does not match old/new config")
    rows = old_arr.shape[0]
    out[:rows, ..., :old_h] = old_arr[..., :old_h]
    out[:rows, ..., new_h : new_h + old_out] = old_arr[..., old_h:old_m]
    return out


def _embed_pc(name, old_arr, out, old_h: int, new_h: int, old_out: int, old_n_in: int):
    old_m = old_h + old_out
    if name == "pc_P":
        if old_arr.shape != (old_n_in, old_m):
            raise ValueError(f"{name} shape {old_arr.shape} does not match old config")
        out[:old_n_in, :old_h] = old_arr[:, :old_h]
        out[:old_n_in, new_h : new_h + old_out] = old_arr[:, old_h:old_m]
        return out
    if old_arr.shape != (old_h, old_n_in):
        raise ValueError(f"{name} shape {old_arr.shape} does not match old config")
    out[:old_h, :old_n_in] = old_arr
    return out


def _embed_syn_index(name: str, old_arr, out, old_n_in: int, new_n_in: int, old_h: int, new_h: int):
    """Shift synapse-list `src`/`dst` (and `syn_src`/`syn_dst`) indices across grown input and hidden blocks."""
    if old_arr.ndim != 1 or old_arr.shape[0] > out.shape[0]:
        raise ValueError(f"cannot embed leaf {name!r} from shape {old_arr.shape} into {out.shape}")
    idx = old_arr.int()
    delta_in = new_n_in - old_n_in
    delta_h = new_h - old_h
    if name in ("src", "syn_src"):
        shifted = torch.where(
            idx >= old_n_in + old_h, idx + delta_in + delta_h, torch.where(idx >= old_n_in, idx + delta_in, idx)
        )
    else:
        shifted = torch.where(idx >= old_h, idx + delta_h, idx)
    out[: shifted.shape[0]] = shifted
    return out


def _rebuild_genome(old_node, new_node, embed):
    built: dict = {}
    for leaf_name, new_val in new_node.items():
        if isinstance(new_val, dict):
            old_child = old_node.get(leaf_name, {}) if isinstance(old_node, dict) else {}
            built[leaf_name] = _rebuild_genome(old_child if isinstance(old_child, dict) else {}, new_val, embed)
        elif isinstance(old_node, dict) and leaf_name in old_node:
            built[leaf_name] = embed(leaf_name, old_node[leaf_name], new_val)
        elif leaf_name in ("layer_w", "layer_gate"):
            # A plain template would broadcast one copy across the vmap batch (test_layer_io.py).
            mask = torch.as_tensor(old_node["node_mask"], device=new_val.device)
            built[leaf_name] = mask.new_empty(new_val.shape, dtype=new_val.dtype).copy_(new_val)
        else:
            built[leaf_name] = torch.zeros_like(new_val)
    return built


def _check_layout(old_brain, new_brain) -> None:
    """Refuse a new layout that is smaller, or that would move old links to another sense."""
    if new_brain.config.residual_layers < old_brain.config.residual_layers:
        raise ValueError("residual_layers shrinks")
    for name in ("h_max", "n_in", "n_out"):
        old, new = getattr(old_brain, name), getattr(new_brain, name)
        if new < old:
            raise ValueError(f"{name} shrinks: {old} -> {new}")
    for name in _SIGHT_FIELDS:
        if getattr(old_brain.config, name) != getattr(new_brain.config, name):
            raise ValueError(f"cannot upgrade a genome to another {name}")


def upgrade_genome_io(genome: dict, old_cfg: BrainConfig, new_cfg: BrainConfig, key) -> dict:
    """Embed a `GrowingBrain` genome built for `old_cfg` into the `new_cfg` shapes.

    Inputs and hidden slots keep their indices. Outputs move to `new_h_max:` in
    rows, columns, per-node vectors, hormone matrices, and synapse lists.
    New hidden slots start dormant. Every output is active. Residual layers
    start at identity on new coordinates. A new layer starts with a zero gate.
    Unpacked genomes stay unpacked.

    Raises `ValueError` if inputs, hidden slots, outputs or layer count shrink,
    if the sight layout changes, or if a leaf cannot fit without dropping entries.
    """
    if (old_cfg.architecture, new_cfg.architecture) != ("growing", "growing"):
        raise ValueError(f"cannot change the inputs or outputs of a {old_cfg.architecture} genome")
    from evolutionary_neural_networks.brains.growing import GrowingBrain

    _check_layers(genome, old_cfg)
    float_slots = genome["syn"]["on"].shape[0] if "syn" in genome and not old_cfg.synapse_levels else 0
    old_brain = GrowingBrain(old_cfg)
    new_brain = GrowingBrain(new_cfg, float_slots=float_slots)
    _check_layout(old_brain, new_brain)
    template = new_brain.init(key, new_brain.initialize_carry(key, None), _dummy_obs(new_cfg, device=key.device))
    if "syn" in genome:
        # The list needs room for the saved wiring only, regardless of the template's random links.
        template["conn_mask"].zero_()
        template = new_brain.prepare(template)
    old_h, new_h = int(old_brain.h_max), int(new_brain.h_max)
    old_out, old_n_in, new_n_in = int(old_brain.n_out), int(old_brain.n_in), int(new_brain.n_in)

    def embed(name: str, old_val, new_template):
        old_arr = torch.as_tensor(old_val, device=key.device)
        if name == "layer_w":
            out = old_arr.new_empty(new_template.shape).copy_(new_template)
            return _embed_layer_weights(old_arr, out, old_h, new_h, old_out)
        out = old_arr.new_zeros(new_template.shape, dtype=new_template.dtype)
        if name == "ends":
            return _embed_node_vec(name, old_arr, out.fill_(float_slots), old_h, new_h, old_out)
        if name in _DENSE_MATRIX_LEAVES and new_template.ndim == 2:
            return _embed_dense(name, old_arr, out, old_h, new_h, old_out, old_n_in, old_brain.n_nodes, new_n_in)
        if name in ("src", "dst", "syn_src", "syn_dst"):
            return _embed_syn_index(name, old_arr, out, old_n_in, new_n_in, old_h, new_h)
        if name in _NODE_VECTOR_LEAVES:
            return _embed_node_vec(name, old_arr, out, old_h, new_h, old_out)
        if name in _NODE_MATRIX_LEAVES:
            return _embed_node_mat(name, old_arr, out, old_h, new_h, old_out)
        if name in ("pc_P", "pc_Q"):
            return _embed_pc(name, old_arr, out, old_h, new_h, old_out, old_n_in)
        if old_arr.ndim == out.ndim and all(d <= n for d, n in zip(old_arr.shape, out.shape, strict=True)):
            slices = tuple(slice(0, d) for d in old_arr.shape)
            out[slices] = old_arr
            return out
        raise ValueError(f"cannot embed leaf {name!r} from shape {old_arr.shape} into {out.shape}")

    return _rebuild_genome(genome, template, embed)


def tile_genome(genome: dict, count: int) -> dict:
    """Broadcast one single-agent genome to `count` agents along axis 0."""
    count = int(count)
    if count < 1:
        raise ValueError(f"count must be 1 or more, not {count}")

    def tile(value):
        leaf = torch.as_tensor(value)
        return leaf.expand(count, *leaf.shape)

    return tree_map(tile, genome)


def load_init_genome(path: Path | None, brain_cfg: BrainConfig) -> tuple[dict | None, BrainConfig]:
    """Load an optional `--init-genome` and merge its saved brain config."""
    if path is None:
        return None, brain_cfg
    genome, loaded_cfg, _meta = load_genome(path, defaults=brain_cfg)
    return genome, loaded_cfg
