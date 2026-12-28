"""Check that saved residual layers keep their wiring through changes in brain capacity."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.genome_io import load_archive, load_genome, save_genome, upgrade_genome_io
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.tensors import tree_stack

KEY = randomness.key(13)


def _config(depth, **kwargs):
    return matter_brain_config(
        hidden_max=2, n_outputs=2, init_conns=4, residual_layers=depth, projection_width=0, **kwargs
    )


def _parent(cfg, offset=0):
    genome = GrowingBrain(cfg).init(KEY, None, None)
    if cfg.residual_layers:
        genome["layer_w"] = torch.arange(32, dtype=torch.float32).reshape(2, 4, 4) + offset
        genome["layer_gate"] = torch.tensor([-0.5, 0.25]) + offset
    return genome


def test_depth_growth_preserves_all_existing_genes():
    old = _config(2)
    parent = _parent(old)
    grown = upgrade_genome_io(parent, old, replace(old, residual_layers=4), KEY)
    assert torch.equal(grown["layer_w"][2:], torch.eye(4).repeat(2, 1, 1))
    assert torch.equal(grown["layer_gate"][2:], torch.zeros(2))
    assert parent["layer_count"] == 2 and grown["layer_count"] == 4
    for name, leaf in parent.items():
        if name == "layer_count":
            continue
        actual = grown[name][:2] if name in ("layer_w", "layer_gate") else grown[name]
        assert torch.equal(actual, leaf)


@pytest.mark.parametrize("packing", ["dense", "quantized", "float"])
def test_batched_growth_preserves_both_layer_axes_and_packed_wiring(packing):
    options = dict(synapse_levels=7, synapse_slots=8) if packing == "quantized" else {}
    slots = 8 if packing == "float" else 0
    old = _config(2, **options)
    new = replace(old, hidden_max=4, scalar_inputs=20, n_outputs=3, residual_layers=3, init_conns=12)
    before, after = (GrowingBrain(cfg, float_slots=slots) for cfg in (old, new))
    parents = [_parent(old, offset) for offset in (0, 100)]
    for parent in parents:
        parent["conn_mask"][2, -1] = 1.0
        parent["w0"][2, -1] = 0.5
    batch = tree_stack([before.prepare(parent) for parent in parents])
    grown = torch.vmap(lambda genome: upgrade_genome_io(genome, old, new, KEY))(batch)

    assert torch.equal(grown["layer_count"], torch.tensor([3, 3]))
    nodes = torch.tensor([0, 1, 4, 5])
    for i, parent in enumerate(parents):
        expected = torch.eye(7).repeat(3, 1, 1)
        expected[:2, nodes[:, None], nodes] = parent["layer_w"]
        assert torch.equal(grown["layer_w"][i], expected)
        assert torch.equal(grown["layer_gate"][i], torch.cat((parent["layer_gate"], torch.zeros(1))))
        repacked = after.prepare(upgrade_genome_io(parent, old, new, KEY))
        assert grown.keys() == repacked.keys()
        if packing != "dense":
            for name, leaf in repacked["syn"].items():
                assert torch.equal(grown["syn"][name][i], leaf)


def test_legacy_archive_starts_without_layers_even_with_deeper_stage_defaults(tmp_path):
    old, new = _config(0), _config(2)
    parent = _parent(old)
    saved = old.to_dict()
    del saved["GROW_RESIDUAL_LAYERS"]
    del saved["GROW_PROJECTION_WIDTH"]
    path = tmp_path / "legacy.npz"
    meta = {"brain_config": saved, "leaf_keys": sorted(parent)}
    np.savez(path, meta_json=json.dumps(meta), **{f"leaf__{k}": v for k, v in parent.items()})
    loaded, config, _ = load_genome(path, defaults=replace(new, projection_width=128))
    assert config == old
    assert not {"layer_w", "layer_gate", "layer_count", "input_w"} & loaded.keys()
    batch = tree_stack([loaded, loaded])
    grown = torch.vmap(lambda genome: upgrade_genome_io(genome, config, new, KEY))(batch)
    assert torch.equal(grown["layer_count"], torch.tensor([2, 2]))
    assert torch.equal(grown["layer_w"], torch.eye(4).repeat(2, 2, 1, 1))
    assert torch.equal(grown["layer_gate"], torch.zeros(2, 2))
    grown["layer_w"][0, 0].zero_()
    grown["layer_gate"][0, 0] = 1.0
    assert torch.equal(grown["layer_w"][1], torch.eye(4).repeat(2, 1, 1))
    assert torch.equal(grown["layer_gate"][1], torch.zeros(2))


@pytest.mark.parametrize("population", [False, True])
def test_layer_archive_round_trip(tmp_path, population):
    cfg = _config(2)
    genome = tree_stack([_parent(cfg), _parent(cfg, 100)]) if population else _parent(cfg)
    metadata = {"kind": "population"} if population else {}
    path = save_genome(tmp_path / "layers.npz", genome, cfg, metadata)
    actual, config, state = load_archive(path)
    assert config == cfg and state == metadata
    torch.testing.assert_close(actual, genome, atol=0, rtol=0)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("layer_w", None),
        ("layer_gate", None),
        ("layer_w", torch.ones(2, 3, 4)),
        ("layer_w", torch.ones(1, 4, 4)),
        ("layer_gate", torch.ones(2, 1)),
        ("layer_gate", torch.ones(2, dtype=torch.int32)),
    ],
)
def test_invalid_layer_layout_cannot_be_loaded_or_upgraded(tmp_path, name, value):
    cfg = _config(2)
    genome = _parent(cfg)
    if value is None:
        del genome[name]
    else:
        genome[name] = value
    path = tmp_path / "invalid.npz"
    with pytest.raises(ValueError):
        save_genome(path, genome, cfg)
    meta = {"brain_config": cfg.to_dict(), "leaf_keys": sorted(genome)}
    np.savez(path, meta_json=json.dumps(meta), **{f"leaf__{k}": v for k, v in genome.items()})
    with pytest.raises(ValueError):
        load_genome(path)
    with pytest.raises(ValueError):
        upgrade_genome_io(genome, cfg, cfg, KEY)


@pytest.mark.parametrize("old_depth", [0, 2])
def test_upgrade_cannot_discard_layers(old_depth):
    with pytest.raises(ValueError):
        upgrade_genome_io(_parent(_config(2)), _config(old_depth), _config(1), KEY)
