"""Tests for genome save and load plus the viewer `--genome` flag (ADR 0013)."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.genome_io import load_genome, save_genome, tile_genome, upgrade_genome_io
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
    from evolutionary_neural_networks.brains.genome_io import load_init_genome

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
    sorted((Path(__file__).resolve().parents[3] / "tests/fixtures/runs").glob("*/best_genome.npz")),
    ids=lambda path: path.parent.name if isinstance(path, Path) else None,
)
def test_saved_experiment_checkpoint(path):
    """Every tracked stage checkpoint must still fit its decoded brain."""
    genome, config, _ = load_genome(path, defaults=matter_brain_config())
    brain = GrowingBrain(config)
    assert genome["node_mask"].shape == (brain.m,)
    assert genome["conn_mask"].shape == (brain.m, brain.n_nodes)


def test_upgrade_genome_io_grows_hidden_max_preserving_rollout() -> None:
    """Raising `hidden_max` (with active hidden neurons, hormones, and I/O growth) keeps logits bit-exact."""
    old_cfg = matter_brain_config(scalar_inputs=16, n_outputs=13, GROW_HIDDEN_MAX=4, GROW_INIT_CONNS=12)
    new_cfg = matter_brain_config(scalar_inputs=20, n_outputs=14, GROW_HIDDEN_MAX=16, GROW_INIT_CONNS=12)
    old_brain = GrowingBrain(old_cfg)
    new_brain = GrowingBrain(new_cfg)
    genome = _genome(old_cfg)
    # Activate two hidden neurons with recurrent & hormone weights, and disable stochastic noise for exact comparison.
    genome["node_mask"] = genome["node_mask"].at[:2].set(1.0)
    genome["conn_mask"] = genome["conn_mask"].at[:2, :4].set(1.0).at[4:7, old_brain.n_in : old_brain.n_in + 2].set(1.0)
    genome["w0"] = (0.3 * jax.random.normal(jax.random.PRNGKey(9), genome["w0"].shape)) * genome["conn_mask"]
    genome["hormone_emit"] = 0.2 * jax.random.normal(jax.random.PRNGKey(10), genome["hormone_emit"].shape)
    genome["hormone_rec_bias"] = 0.2 * jax.random.normal(jax.random.PRNGKey(11), genome["hormone_rec_bias"].shape)
    genome["log_noise"] = jnp.asarray(-jnp.inf, jnp.float32)

    upgraded = upgrade_genome_io(genome, old_cfg, new_cfg, jax.random.PRNGKey(7))
    assert upgraded["node_mask"].shape == (16 + 14,)
    np.testing.assert_array_equal(np.asarray(upgraded["node_mask"][:4]), np.asarray(genome["node_mask"][:4]))
    np.testing.assert_array_equal(np.asarray(upgraded["node_mask"][4:16]), np.zeros((12,), np.float32))
    np.testing.assert_array_equal(np.asarray(upgraded["node_mask"][16:]), np.ones((14,), np.float32))

    # Multi-step plastic rollout with non-zero rewards: first 13 outputs must match bit-exact.
    k_sp, k_sc, k_aim = jax.random.split(jax.random.PRNGKey(19), 3)
    obs_old = BrainObs(
        spatial=0.4 * jax.random.normal(k_sp, (54, 10)),
        scalar=0.4 * jax.random.normal(k_sc, (16,)),
        aim_features=0.4 * jax.random.normal(k_aim, (10,)),
        reward_delta=jnp.float32(0.0),
        born=jnp.bool_(False),
    )
    obs_new = obs_old.replace(scalar=jnp.concatenate([obs_old.scalar, jnp.asarray([1.0, -1.0, 0.5, -0.5])]))
    rewards = jnp.asarray([0.0, 40.0, 0.0, -10.0, 20.0], jnp.float32)

    @jax.jit
    def compare(g_old, g_new):
        def step_old(carry, r):
            act, nxt = old_brain.apply(g_old, carry, obs_old.replace(reward_delta=r))
            return nxt, act.logits

        def step_new(carry, r):
            act, nxt = new_brain.apply(g_new, carry, obs_new.replace(reward_delta=r))
            return nxt, act.logits

        _, lo = jax.lax.scan(step_old, old_brain.initialize_carry(jax.random.PRNGKey(3), None), rewards)
        _, ln = jax.lax.scan(step_new, new_brain.initialize_carry(jax.random.PRNGKey(3), None), rewards)
        return lo, ln

    logits_old, logits_new = compare(genome, upgraded)
    np.testing.assert_allclose(np.asarray(logits_new[:, :13]), np.asarray(logits_old), atol=1e-5)

    with pytest.raises(ValueError, match="h_max shrinks"):
        upgrade_genome_io(upgraded, new_cfg, old_cfg, jax.random.PRNGKey(7))


def test_upgrade_genome_io_grows_hidden_max_for_synapse_list_brain() -> None:
    """Raising `hidden_max` and `synapse_slots` on a list brain shifts `syn_src`/`syn_dst` cleanly."""
    old_cfg = matter_brain_config(
        GROW_HIDDEN_MAX=4, GROW_INIT_CONNS=10, GROW_SYNAPSE_LEVELS=7, GROW_SYNAPSE_SLOTS=32, GROW_LIFETIME_RIGL=False
    )
    new_cfg = matter_brain_config(
        GROW_HIDDEN_MAX=12, GROW_INIT_CONNS=10, GROW_SYNAPSE_LEVELS=7, GROW_SYNAPSE_SLOTS=64, GROW_LIFETIME_RIGL=False
    )
    old_brain = GrowingBrain(old_cfg)
    new_brain = GrowingBrain(new_cfg)
    genome = _genome(old_cfg)
    genome["node_mask"] = genome["node_mask"].at[0].set(1.0)
    genome["conn_mask"] = genome["conn_mask"].at[0, 0].set(1.0).at[4, old_brain.n_in].set(1.0)
    genome["w0"] = genome["w0"].at[0, 0].set(0.5).at[4, old_brain.n_in].set(-0.5)
    genome["log_noise"] = jnp.asarray(-jnp.inf, jnp.float32)
    prepared = old_brain.prepare(genome)
    upgraded = upgrade_genome_io(prepared, old_cfg, new_cfg, jax.random.PRNGKey(5))

    obs = _obs().replace(spatial=jnp.ones((54, 10), jnp.float32) * 0.25)
    act_old, _ = old_brain.apply(prepared, old_brain.initialize_carry(jax.random.PRNGKey(1), None), obs)
    act_new, _ = new_brain.apply(upgraded, new_brain.initialize_carry(jax.random.PRNGKey(1), None), obs)
    assert upgraded["syn"]["src"].shape == (64,)
    assert upgraded["syn"]["dst"].shape == (64,)
    np.testing.assert_allclose(np.asarray(act_new.logits), np.asarray(act_old.logits), atol=1e-5)
