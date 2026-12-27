"""Tests for genome save and load plus the viewer `--genome` flag (ADR 0013)."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from _brains_io_helpers import _live

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.genome_io import load_genome, save_genome, tile_genome, upgrade_genome_io
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import BrainConfig, BrainObs, matter_brain_config
from evolutionary_neural_networks.brains.mutate import growing_mutator
from evolutionary_neural_networks.tensors import tree_map, tree_stack


def _obs() -> BrainObs:
    """Return the zero matter observation used to initialise genomes."""
    return BrainObs.zeros(matter_brain_config())


def _genome(brain_config: BrainConfig) -> dict:
    """Return one single-agent genome for a brain built from `brain_config`."""
    brain = GrowingBrain(brain_config)
    return brain.init(randomness.key(0), brain.initialize_carry(randomness.key(0), None), _obs())


def test_round_trip_exact(tmp_path: Path) -> None:
    """A saved default-config genome loads back with exact array equality."""
    brain_config = matter_brain_config()
    genome = _genome(brain_config)
    metadata = {"gen": 3, "eval_food_plastic": 12.5, "seed": 7}
    path = save_genome(tmp_path / "genome.npz", genome, brain_config, metadata)
    assert path.is_file()
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive["meta_json"]))
        assert meta == {"brain_config": brain_config.to_dict(), "leaf_keys": sorted(genome), "metadata": metadata}
        for name, value in genome.items():
            np.testing.assert_array_equal(archive[f"leaf__{name}"], value.numpy(), strict=True)
    loaded, loaded_config, loaded_meta = load_genome(path)
    assert loaded_config == brain_config
    assert loaded_meta == metadata
    assert set(loaded) == set(genome)
    for key, value in genome.items():
        torch.testing.assert_close(loaded[key], value, rtol=0, atol=0)


def test_missing_and_corrupt_files(tmp_path: Path) -> None:
    """A missing file raises `FileNotFoundError` and garbage raises `ValueError`."""
    with pytest.raises(FileNotFoundError):
        load_genome(tmp_path / "missing.npz")
    bad = tmp_path / "bad.npz"
    bad.write_bytes(b"this is not an npz file")
    with pytest.raises(ValueError, match="corrupt genome file"):
        load_genome(bad)


def test_genome_refuses_arrays_that_require_pickling(tmp_path: Path) -> None:
    path = tmp_path / "invalid.npz"
    with pytest.raises(ValueError, match="pickling"):
        save_genome(path, {"gene": np.array([None], dtype=object)}, matter_brain_config(residual_layers=0))
    assert not path.exists()


def test_tile_genome_broadcasts() -> None:
    genome = _genome(matter_brain_config(GROW_HIDDEN_MAX=8, GROW_INIT_CONNS=6, GROW_HORMONES=0))
    tiled = tile_genome(genome, 3)
    for key, value in genome.items():
        arr = np.asarray(tiled[key])
        assert arr.shape == (3,) + np.asarray(value).shape
        for row in range(3):
            np.testing.assert_array_equal(arr[row], np.asarray(value))


@pytest.mark.slow
def test_matter_simulation_replays_genome(tmp_path: Path) -> None:
    from evolutionary_neural_networks.viewer.matter_sim import MatterSimConfig, MatterSimulation

    brain_config = matter_brain_config(GROW_HIDDEN_MAX=8, GROW_INIT_CONNS=6, GROW_HORMONES=0)
    path = save_genome(tmp_path / "replay.npz", _genome(brain_config), brain_config)
    config = MatterSimConfig(size_x=8, size_y=8, size_z=8, num_agents=2, seed=0, genome_path=path)
    sim = MatterSimulation(config)
    sim.reset_state()
    sim.step_once()
    assert sim.status()["step"] == 1
    assert len(sim.history()) == 1


def test_parse_args_genome() -> None:
    """`--genome` parses to a `Path` and defaults to None."""
    from evolutionary_neural_networks.viewer.matter import parse_args

    assert parse_args(["--genome", "foo.npz"]).genome == Path("foo.npz")
    assert parse_args([]).genome is None


@pytest.fixture
def legacy_checkpoint(tmp_path):
    """Write the original sparse metadata without the lifetime switch."""
    cfg = matter_brain_config(hidden_max=8, residual_layers=0)
    genome = _genome(cfg)
    saved = {"GROW_HIDDEN_MAX": 8, "GROW_SOCIAL": True}
    path = tmp_path / "legacy.npz"
    meta = {"brain_config": saved, "leaf_keys": sorted(genome)}
    np.savez(path, meta_json=json.dumps(meta), **{f"leaf__{k}": v for k, v in genome.items()})
    return path, genome, cfg


def test_legacy_overlay_and_fixed_seed_rollout(legacy_checkpoint):
    from evolutionary_neural_networks.brains.genome_io import load_init_genome

    path, original, expected = legacy_checkpoint
    loaded, actual = load_init_genome(path, matter_brain_config())
    assert actual == expected and actual.lifetime_rigl is False
    assert load_genome(path)[1].lifetime_rigl is True
    brain = GrowingBrain(actual)

    observations = tree_stack([_obs().replace(reward_delta=r) for r in torch.arange(4.0)])
    before, after = (_live(brain, genome, observations, randomness.key(17)) for genome in (original, loaded))
    tree_map(np.testing.assert_array_equal, before, after)


def test_config_validation():
    with pytest.raises(TypeError):
        BrainConfig(hormons=2)
    with pytest.raises(TypeError):
        matter_brain_config(GROW_HORMONS=2)
    for invalid in (dict(hormones=-1), dict(n_outputs=0), dict(mut_add_conn=1.1)):
        with pytest.raises(ValueError):
            BrainConfig(**invalid)


@pytest.mark.parametrize(
    "path",
    sorted((Path(__file__).resolve().parents[3] / "tests/fixtures/runs").glob("*/best_genome.npz")),
    ids=lambda path: path.parent.name if isinstance(path, Path) else None,
)
def test_saved_experiment_checkpoint(path):
    """Every tracked stage checkpoint must still fit its decoded brain."""
    genome, config, _ = load_genome(path, defaults=matter_brain_config())
    brain = GrowingBrain(config)
    assert genome["node_mask"].shape == (brain.m,)
    assert genome["conn_mask"].shape == (brain.m, brain.n_nodes)
    carry = brain.initialize_carry(randomness.key(1), None)
    action, _ = brain.apply(genome, carry, BrainObs.zeros(config))
    assert action.logits.shape == (config.n_outputs,) and torch.isfinite(action.logits).all()


def test_batched_mutation_and_widening_preserve_each_parent() -> None:
    config = matter_brain_config(hidden_max=4, mut_add_conn=1.0, mut_add_neuron=1.0)
    wide = matter_brain_config(hidden_max=8)
    keys = randomness.split(randomness.key(7), 3)
    brain = GrowingBrain(config)
    parents = [brain.init(key, None, None) for key in keys]
    batch = tree_stack(parents)
    mutate = growing_mutator(config)

    def child(key, parent):
        return upgrade_genome_io(mutate(key, parent, 0.05), config, wide, keys[0])

    children = torch.vmap(child)(keys, batch)
    expected = tree_stack([child(k, p) for k, p in zip(keys, parents, strict=True)])
    torch.testing.assert_close(children, expected, rtol=0, atol=0)
    torch.testing.assert_close(batch, tree_stack(parents), rtol=0, atol=0)


@pytest.mark.parametrize("depth", [0, 2])
def test_upgrade_genome_io_grows_hidden_max_preserving_rollout(depth) -> None:
    """Widening a brain with active hidden neurons and hormones preserves logits within float32 tolerance."""
    old_cfg = matter_brain_config(scalar_inputs=16, n_outputs=13, hidden_max=4, init_conns=12, residual_layers=depth)
    new_cfg = matter_brain_config(scalar_inputs=20, n_outputs=14, hidden_max=16, init_conns=12, residual_layers=depth)
    old_brain = GrowingBrain(old_cfg)
    new_brain = GrowingBrain(new_cfg)
    genome = _genome(old_cfg)
    # Activate two hidden neurons with recurrent & hormone weights, and disable stochastic noise for exact comparison.
    genome["node_mask"][:2] = 1.0
    genome["conn_mask"][:2, :4] = 1.0
    genome["conn_mask"][4:7, old_brain.n_in : old_brain.n_in + 2] = 1.0
    genome["w0"] = (0.3 * randomness.normal(randomness.key(9), genome["w0"].shape)) * genome["conn_mask"]
    genome["hormone_emit"] = 0.2 * randomness.normal(randomness.key(10), genome["hormone_emit"].shape)
    genome["hormone_rec_bias"] = 0.2 * randomness.normal(randomness.key(11), genome["hormone_rec_bias"].shape)
    genome["log_noise"] = torch.as_tensor(-torch.inf, dtype=torch.float32)
    if depth:
        genome["layer_w"] = 0.2 * randomness.normal(randomness.key(12), genome["layer_w"].shape)
        genome["layer_gate"] = torch.tensor([0.75, -0.5])

    upgraded = upgrade_genome_io(genome, old_cfg, new_cfg, randomness.key(7))
    assert upgraded["node_mask"].shape == (16 + 14,)
    np.testing.assert_array_equal(np.asarray(upgraded["node_mask"][:4]), np.asarray(genome["node_mask"][:4]))
    np.testing.assert_array_equal(np.asarray(upgraded["node_mask"][4:16]), np.zeros((12,), np.float32))
    np.testing.assert_array_equal(np.asarray(upgraded["node_mask"][16:]), np.ones((14,), np.float32))

    k_sp, k_sc, k_aim = randomness.split(randomness.key(19), 3)
    obs_old = BrainObs(
        spatial=0.4 * randomness.normal(k_sp, (54, 10)),
        scalar=0.4 * randomness.normal(k_sc, (16,)),
        aim_features=0.4 * randomness.normal(k_aim, (10,)),
        reward_delta=torch.tensor(0.0),
        born=torch.tensor(False),
    )
    obs_new = obs_old.replace(scalar=torch.cat([obs_old.scalar, torch.as_tensor([1.0, -1.0, 0.5, -0.5])]))
    rewards = torch.as_tensor([0.0, 40.0, 0.0, -10.0, 20.0], dtype=torch.float32)

    def logits(brain, g, obs):
        observations = tree_stack([obs.replace(reward_delta=r) for r in rewards])
        return _live(brain, g, observations, randomness.key(3))[1]

    logits_old, logits_new = logits(old_brain, genome, obs_old), logits(new_brain, upgraded, obs_new)
    np.testing.assert_allclose(np.asarray(logits_new[:, :13]), np.asarray(logits_old), atol=1e-5)

    with pytest.raises(ValueError, match="h_max shrinks"):
        upgrade_genome_io(upgraded, new_cfg, old_cfg, randomness.key(7))


@pytest.mark.parametrize("packed", [False, True], ids=["raw", "packed"])
def test_upgrade_genome_io_grows_hidden_max_for_synapse_list_brain(packed: bool) -> None:
    old_cfg = matter_brain_config(
        GROW_HIDDEN_MAX=4, GROW_INIT_CONNS=10, GROW_SYNAPSE_LEVELS=7, GROW_SYNAPSE_SLOTS=32, GROW_LIFETIME_RIGL=False
    )
    new_cfg = matter_brain_config(
        GROW_HIDDEN_MAX=12, GROW_INIT_CONNS=10, GROW_SYNAPSE_LEVELS=7, GROW_SYNAPSE_SLOTS=64, GROW_LIFETIME_RIGL=False
    )
    old_brain = GrowingBrain(old_cfg)
    new_brain = GrowingBrain(new_cfg)
    genome = _genome(old_cfg)
    genome["node_mask"][0] = 1.0
    genome["conn_mask"][0, 0] = genome["conn_mask"][4, old_brain.n_in] = 1.0
    genome["w0"][0, 0], genome["w0"][4, old_brain.n_in] = 0.5, -0.5
    genome["log_noise"] = torch.as_tensor(-torch.inf, dtype=torch.float32)
    if packed:
        genome = old_brain.prepare(genome)
    upgraded = upgrade_genome_io(genome, old_cfg, new_cfg, randomness.key(5))

    obs = _obs().replace(spatial=torch.ones((54, 10), dtype=torch.float32) * 0.25)
    act_old, _ = old_brain.apply(genome, old_brain.initialize_carry(randomness.key(1), None), obs)
    act_new, _ = new_brain.apply(upgraded, new_brain.initialize_carry(randomness.key(1), None), obs)
    assert act_old.logits.any()
    np.testing.assert_allclose(np.asarray(act_new.logits), np.asarray(act_old.logits), atol=1e-5)
    assert upgraded.keys() == genome.keys()
    if packed:
        assert upgraded["syn"]["src"].shape == (64,)
        assert upgraded["syn"]["dst"].shape == (64,)
