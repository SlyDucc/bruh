"""Check replay and expansion of populations with projected inputs and individually inherited depth."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.genome_io import load_archive, load_genome, save_genome, upgrade_genome_io
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.growing.config import set_layer_count
from evolutionary_neural_networks.brains.io import BrainObs, matter_brain_config
from evolutionary_neural_networks.tensors import tree_stack

KEY = randomness.key(13)


def _config(**kwargs):
    return matter_brain_config(spatial_cells=2, scalar_inputs=3, hidden_max=2, n_outputs=2, init_conns=4, **kwargs)


def _archive(path, genome, saved, **metadata):
    meta = {"brain_config": saved, "leaf_keys": sorted(genome), "metadata": metadata}
    np.savez(path, meta_json=json.dumps(meta), **{f"leaf__{k}": v.numpy() for k, v in genome.items()})


@pytest.mark.parametrize("population", [False, True])
def test_pre_projection_archive_infers_full_depth_only_for_old_layouts(tmp_path, population):
    old = _config(projection_width=0, residual_layers=3)
    parent = GrowingBrain(old).init(KEY, None, None)
    original = tree_stack([parent, parent]) if population else parent
    path = tmp_path / "legacy.npz"
    missing = {name: value for name, value in original.items() if name != "layer_count"}
    settings = old.to_dict()
    _archive(path, missing, settings)
    with pytest.raises(ValueError, match="layer_count"):
        load_archive(path)

    del settings["GROW_PROJECTION_WIDTH"]
    settings["GROW_RESIDUAL_LAYERS"] = settings.pop("GROW_HIDDEN_LAYERS")
    _archive(path, missing, settings)
    loaded, config, _ = load_archive(path, defaults=matter_brain_config())
    assert config == old
    torch.testing.assert_close(loaded, original, rtol=0, atol=0)


@pytest.mark.parametrize("depth", [0, 2])
@pytest.mark.parametrize("population", [False, True])
def test_projection_inclusive_archive_converts_depth_once_and_preserves_weights(tmp_path, depth, population):
    config = _config(projection_width=8, residual_layers=depth)
    genome = GrowingBrain(config).init(KEY, None, None)
    if population:
        genome = tree_stack([genome, genome])
        genome["layer_count"][0] = 0
    saved = config.to_dict()
    saved["GROW_RESIDUAL_LAYERS"] = saved.pop("GROW_HIDDEN_LAYERS") + 1
    legacy = dict(genome, layer_count=genome["layer_count"] + 1)
    path = tmp_path / "legacy.npz"
    _archive(path, legacy, saved, arguments={"residual_layers": depth + 1})
    loaded, restored, metadata = load_archive(path, defaults=matter_brain_config())
    assert restored == config == matter_brain_config(**saved)
    assert metadata["arguments"]["residual_layers"] == depth
    torch.testing.assert_close(loaded, genome, rtol=0, atol=0)

    save_genome(path, loaded, restored, metadata)
    reloaded, again, arguments = load_archive(path)
    assert again == config and arguments == metadata
    torch.testing.assert_close(reloaded, genome, rtol=0, atol=0)


@pytest.mark.parametrize("population", [False, True])
def test_old_projection_infers_zero_bias_and_replays_a_learned_offset(tmp_path, population):
    cfg = _config(projection_width=7, residual_layers=1)
    g = GrowingBrain(cfg).init(KEY, None, None)
    original = tree_stack([g, g]) if population else g
    path = tmp_path / "projected.npz"
    _archive(path, {k: v for k, v in original.items() if k != "input_bias"}, cfg.to_dict())
    restored, _, _ = load_archive(path)
    torch.testing.assert_close(restored, original, rtol=0, atol=0)
    restored["input_bias"][..., 1] = -0.75
    save_genome(path, restored, cfg)
    torch.testing.assert_close(load_archive(path)[0], restored, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("input_w", None),
        ("input_bias", torch.ones(1)),
        ("input_bias", torch.ones(8, dtype=torch.float64)),
        ("input_w", torch.ones(8, 10)),
        ("input_w", torch.ones(8, 11, dtype=torch.float64)),
        ("conn_mask", torch.ones(4, 11)),
        ("w0", torch.ones(4, 8, dtype=torch.int64)),
        ("layer_w", torch.ones(2, 4, 4)),
        ("layer_gate", torch.ones(2)),
        ("layer_count", None),
        ("layer_count", torch.tensor(1.0)),
        ("layer_count", torch.tensor([1])),
        ("layer_count", torch.tensor(-1)),
        ("layer_count", torch.tensor(4)),
    ],
)
def test_reject_invalid_projection_before_save_replay_and_expansion(tmp_path, name, value):
    config = _config(projection_width=8, residual_layers=3)
    genome = GrowingBrain(config).init(KEY, None, None)
    if value is None:
        del genome[name]
    else:
        genome[name] = value
    path = tmp_path / "broken.npz"
    with pytest.raises(ValueError, match=name):
        save_genome(path, genome, config)
    _archive(path, genome, config.to_dict())
    with pytest.raises(ValueError, match=name):
        load_genome(path)
    with pytest.raises(ValueError, match=name):
        upgrade_genome_io(genome, config, config, KEY)


def test_first_extra_layer_preserves_the_single_projection(tmp_path):
    config = matter_brain_config(residual_layers=0)
    genome = GrowingBrain(config).init(KEY, None, None)
    path = save_genome(tmp_path / "first.npz", genome, config)
    loaded, saved, _ = load_genome(path)
    assert saved == config
    assert loaded["layer_w"].shape == (0, 256, 256)
    grown = upgrade_genome_io(loaded, config, replace(config, residual_layers=1), KEY)
    assert grown["layer_count"] == 1
    assert torch.equal(grown["layer_w"][0], torch.eye(256))
    assert grown["layer_gate"].tolist() == [0.0]
    for name in genome.keys() - {"layer_w", "layer_gate", "layer_count"}:
        assert torch.equal(grown[name], genome[name])
    with pytest.raises(ValueError, match="projection_width"):
        upgrade_genome_io(loaded, config, replace(config, projection_width=0, camera=False, camera_grid=False), KEY)


def _population(brain):
    genomes = [brain.init(key, None, None) for key in randomness.split(KEY, 2)]
    for genome in genomes:
        genome["node_mask"][:2] = 1.0
        genome["log_noise"].fill_(-torch.inf)
        genome["conn_mask"][0, -1] = 1.0
        genome["w0"][0, -1] = 0.5
        genome["conn_mask"][2, -2] = 1.0
        genome["w0"][2, -2] = -0.5
    genomes[0]["layer_count"].fill_(1)
    genomes[1]["layer_gate"][0] = 0.5
    genomes[1]["layer_w"][0] *= 0.3
    return genomes


@pytest.mark.parametrize("packing", ["dense", "float", "quantized"])
def test_mixed_depth_population_replays_and_widens_past_projection_width(tmp_path, packing):
    options = dict(synapse_levels=7, synapse_slots=8) if packing == "quantized" else {}
    slots = 8 if packing == "float" else 0
    old = _config(projection_width=16, residual_layers=2, **options)
    new = replace(old, hidden_max=18, n_outputs=3, scalar_inputs=6, residual_layers=3)
    before, after = (GrowingBrain(config, float_slots=slots) for config in (old, new))
    parents = _population(before)
    batch = tree_stack([before.prepare(parent) for parent in parents])
    path = save_genome(tmp_path / "population.npz", batch, old, {"kind": "population"})
    replay, config, _ = load_archive(path)
    assert config == old
    torch.testing.assert_close(replay, batch, atol=0, rtol=0)
    grown = torch.vmap(lambda genome: upgrade_genome_io(genome, old, new, KEY))(replay)
    assert grown["layer_count"].tolist() == [2, 3]
    assert torch.equal(grown["layer_w"][:, 0], batch["layer_w"][:, 0])
    assert torch.equal(grown["layer_w"][1, 1], batch["layer_w"][1, 1])
    assert torch.equal(grown["layer_w"][0, 1], torch.eye(16))
    assert torch.equal(grown["layer_w"][:, 2], torch.eye(16).repeat(2, 1, 1))
    assert torch.equal(grown["layer_gate"][:, 0], batch["layer_gate"][:, 0])
    assert grown["layer_gate"][:, 1].tolist() == [0.0, 1.0]
    assert not grown["layer_gate"][:, 2].any()
    nodes = torch.tensor([0, 1, 18, 19])
    camera = after.state_start + after.m + torch.arange(96)
    cols = torch.cat((torch.arange(before.state_start), after.state_start + nodes, camera))
    assert torch.equal(grown["camera_filters"], batch["camera_filters"])
    assert torch.equal(grown["input_w"][:, :, cols], batch["input_w"])
    assert grown["input_w"].count_nonzero() == batch["input_w"].count_nonzero()
    if packing != "float":
        for name in ("w0", "conn_mask"):
            assert torch.equal(grown[name][:, nodes], batch[name])
            assert grown[name].count_nonzero() == batch[name].count_nonzero()
    if packing != "dense":
        assert torch.equal(grown["syn"]["src"], batch["syn"]["src"])
        assert torch.equal(grown["syn"]["dst"], nodes[batch["syn"]["dst"]])
        repacked = tree_stack([after.prepare(upgrade_genome_io(parent, old, new, KEY)) for parent in parents])
        torch.testing.assert_close(grown, repacked, rtol=0, atol=0)


@pytest.mark.parametrize("projection_width", [0, 8])
def test_depth_upgrade_clears_stale_padding_in_saved_population(tmp_path, projection_width):
    old = _config(projection_width=projection_width, residual_layers=3)
    new = replace(old, hidden_max=4, residual_layers=4)
    parents = tree_stack(_population(GrowingBrain(old)))
    parents["layer_gate"][:, -2:] = 0.75
    parents["layer_w"][:, -2:] = 0.25
    path = save_genome(tmp_path / "padded.npz", parents, old, {"kind": "population"})
    replay, config, _ = load_archive(path)
    grown = torch.vmap(lambda genome: upgrade_genome_io(genome, config, new, KEY))(replay)

    assert grown["layer_count"].tolist() == [2, 4]
    assert grown["layer_gate"][0, -3:].tolist() == [0.0, 0.0, 0.0]
    assert grown["layer_gate"][1, -3:].tolist() == [0.75, 0.75, 0.0]
    side = projection_width or new.hidden_max + new.n_outputs
    assert torch.equal(grown["layer_w"][0, -3:], torch.eye(side).repeat(3, 1, 1))
    assert torch.equal(grown["layer_w"][1, -1], torch.eye(side))
    assert grown["layer_w"][1, -2, 0, 0] == 0.25


def test_changing_depth_keeps_only_the_shared_active_prefix():
    old = _config(projection_width=8, residual_layers=3)
    parents = tree_stack(_population(GrowingBrain(old)))
    parents["layer_gate"][:, 1] = 0.75
    parents["layer_w"][:, 1] = 0.25

    changed = set_layer_count(parents, torch.tensor([3, 2]))
    assert changed["layer_count"].tolist() == [3, 2]
    assert changed["layer_gate"].tolist() == [[1.0, 0.0, 0.0], [0.5, 0.75, 0.0]]
    assert torch.equal(changed["layer_w"][:, 2], torch.eye(8).repeat(2, 1, 1))
    assert torch.equal(changed["layer_w"][0, 1], torch.eye(8))
    assert torch.equal(changed["layer_w"][1, 1], parents["layer_w"][1, 1])
    assert torch.equal(changed["layer_w"][1, 0], parents["layer_w"][1, 0])
    assert parents["layer_gate"][:, 1].tolist() == [0.75, 0.75]

    regrown = set_layer_count(changed, torch.tensor(3))
    assert regrown["layer_count"].tolist() == [3, 3]
    assert torch.equal(regrown["layer_gate"], changed["layer_gate"])
    assert torch.equal(regrown["layer_w"], changed["layer_w"])


def test_wider_policy_keeps_the_same_recurrent_actions():
    old = _config(projection_width=16, residual_layers=2)
    new = replace(old, hidden_max=18, n_outputs=3, scalar_inputs=6, residual_layers=3)
    before, after = GrowingBrain(old), GrowingBrain(new)
    genome = _population(before)[1]
    grown = upgrade_genome_io(genome, old, new, KEY)
    carry, wide_carry = (brain.initialize_carry(KEY, None) for brain in (before, after))
    obs = BrainObs.zeros(old).replace(scalar=torch.ones(3))
    for reward in torch.tensor([0.0, 3.0, -1.0, 5.0]):
        obs = obs.replace(reward_delta=reward)
        expected, carry = before.apply(genome, carry, obs)
        actual, wide_carry = after.apply(grown, wide_carry, obs.replace(scalar=torch.ones(6)))
        torch.testing.assert_close(actual.logits[:2], expected.logits, rtol=0, atol=1e-6)


@pytest.mark.parametrize(("leaf", "bad"), [("layer_count", 3), ("syn/src", 16), ("syn/dst", 4), ("syn/ends", 9)])
def test_replay_rejects_corrupt_packed_population_member(tmp_path, leaf, bad):
    config = _config(projection_width=16, residual_layers=2)
    brain = GrowingBrain(config, float_slots=8)
    batch = tree_stack([brain.prepare(parent) for parent in _population(brain)])
    path = save_genome(tmp_path / "batch.npz", batch, config, {"kind": "population"})
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    arrays[f"leaf__{leaf}"][1] = bad
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match=leaf.split("/")[-1]):
        load_archive(path)


def test_replay_rejects_legacy_projection_without_depth(tmp_path):
    config = _config(residual_layers=0)
    genome = GrowingBrain(config).init(KEY, None, None)
    path = tmp_path / "broken.npz"
    saved = config.to_dict()
    saved["GROW_RESIDUAL_LAYERS"] = saved.pop("GROW_HIDDEN_LAYERS")
    _archive(path, genome, saved)
    with pytest.raises(ValueError, match="at least one layer"):
        load_genome(path)
