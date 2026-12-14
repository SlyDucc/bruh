"""Tests for genome save and load plus the viewer `--genome` flag (ADR 0013)."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.genome_io import load_genome, save_genome, tile_genome
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import BrainObs, matter_brain_config
from evolutionary_neural_networks.viewer.matter import parse_args
from evolutionary_neural_networks.viewer.matter_sim import MatterSimConfig, MatterSimulation


def _obs() -> BrainObs:
    """Return the zero matter observation used to initialise genomes."""
    return BrainObs(
        spatial=jnp.zeros((54, 10)),
        scalar=jnp.zeros((16,)),
        aim_features=jnp.zeros((10,)),
        reward_delta=jnp.zeros(()),
        born=jnp.zeros((), jnp.bool_),
    )


def _genome(brain_config: dict) -> dict:
    """Return one single-agent genome for a brain built from `brain_config`."""
    brain = GrowingBrain(brain_config)
    return brain.init(jax.random.PRNGKey(0), brain.initialize_carry(jax.random.PRNGKey(0), None), _obs())


def test_round_trip_exact(tmp_path: Path) -> None:
    """A saved default-config genome loads back with exact array equality."""
    brain_config = matter_brain_config()
    genome = _genome(brain_config)
    metadata = {"gen": 3, "eval_food_plastic": 12.5, "seed": 7}
    path = save_genome(tmp_path / "genome.npz", genome, brain_config, metadata)
    assert path.is_file()
    loaded, loaded_config, loaded_meta = load_genome(path)
    assert loaded_config == brain_config
    assert loaded_meta == metadata
    assert set(loaded) == set(genome)
    for key, value in genome.items():
        np.testing.assert_array_equal(np.asarray(loaded[key]), np.asarray(value))


def test_missing_and_corrupt_files(tmp_path: Path) -> None:
    """A missing file raises `FileNotFoundError` and garbage raises `ValueError`."""
    with pytest.raises(FileNotFoundError):
        load_genome(tmp_path / "missing.npz")
    bad = tmp_path / "bad.npz"
    bad.write_bytes(b"this is not an npz file")
    with pytest.raises(ValueError, match="corrupt genome file"):
        load_genome(bad)


def test_tile_genome_broadcasts() -> None:
    """Tiling repeats one genome along axis 0 without changing its values."""
    genome = _genome(matter_brain_config(GROW_HIDDEN_MAX=8, GROW_INIT_CONNS=6, GROW_HORMONES=0))
    tiled = tile_genome(genome, 3)
    for key, value in genome.items():
        arr = np.asarray(tiled[key])
        assert arr.shape == (3,) + np.asarray(value).shape
        for row in range(3):
            np.testing.assert_array_equal(arr[row], np.asarray(value))


@pytest.mark.slow
def test_matter_simulation_replays_genome(tmp_path: Path) -> None:
    """A simulation built from a saved genome resets and steps on CPU."""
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
    assert parse_args(["--genome", "foo.npz"]).genome == Path("foo.npz")
    assert parse_args([]).genome is None


@pytest.fixture
def legacy_checkpoint(tmp_path):
    """Write the original sparse metadata without the lifetime switch."""
    import json

    cfg = matter_brain_config(hidden_max=8)
    genome = _genome(cfg)
    saved = {"GROW_HIDDEN_MAX": 8, "GROW_SOCIAL": True}
    path = tmp_path / "legacy.npz"
    meta = {"brain_config": saved, "leaf_keys": sorted(genome)}
    np.savez(path, meta_json=json.dumps(meta), **{f"leaf__{k}": v for k, v in genome.items()})
    return path, genome, cfg


def test_legacy_overlay_and_fixed_seed_rollout(legacy_checkpoint):
    from evolutionary_neural_networks.scenarios.stage_runner import load_init_genome

    path, original, expected = legacy_checkpoint
    loaded, actual = load_init_genome(path, matter_brain_config())
    assert actual == expected and actual.lifetime_rigl is False
    assert load_genome(path)[1].lifetime_rigl is True
    brain = GrowingBrain(actual)

    @jax.jit
    def rollout(genome):
        def step(carry, reward):
            action, carry = brain.apply(genome, carry, _obs().replace(reward_delta=reward))
            return carry, action.logits

        return jax.lax.scan(step, brain.initialize_carry(jax.random.PRNGKey(17), None), jnp.arange(4.0))

    jax.tree.map(np.testing.assert_array_equal, rollout(original), rollout(loaded))


def test_config_validation():
    from evolutionary_neural_networks.brains.io import BrainConfig

    with pytest.raises(TypeError):
        BrainConfig(hormons=2)
    with pytest.raises(TypeError):
        matter_brain_config(GROW_HORMONS=2)
    for invalid in (dict(hormones=-1), dict(n_outputs=0), dict(mut_add_conn=1.1)):
        with pytest.raises(ValueError):
            BrainConfig(**invalid)


@pytest.mark.parametrize(
    "path",
    sorted((Path(__file__).resolve().parents[3] / "experiments/results").glob("*/best_genome.npz")),
    ids=lambda path: path.parent.name if isinstance(path, Path) else None,
)
def test_saved_experiment_checkpoint(path):
    """Every tracked stage checkpoint must still fit its decoded brain."""
    genome, config, _ = load_genome(path, defaults=matter_brain_config())
    brain = GrowingBrain(config)
    assert genome["node_mask"].shape == (brain.m,)
    assert genome["conn_mask"].shape == (brain.m, brain.n_nodes)
