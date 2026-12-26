"""Check that chunked rollouts with an early stop match one full `run_steps` rollout bit for bit."""

from unittest.mock import Mock

import flax.struct
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.io import BrainAction
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.matter.world import WorldConfig, init_world, run_steps
from evolutionary_neural_networks.matter.world import step as world_step
from evolutionary_neural_networks.scenarios.runner import chunked_rollout
from evolutionary_neural_networks.scenarios.runner.chunked_rollout import (
    ChunkedRollout,
    _schedule_residue,
    chunk_length,
)

pytestmark = pytest.mark.xdist_group("world")

AGENTS = 2


class _RandomBrain:
    """Draws new logits each step from its carry key, so bodies move, eat, dig, and place."""

    def initialize_carry(self, key, obs=None):
        return {"key": key}

    def apply(self, params, carry, obs):
        del params, obs
        key, draw = jax.random.split(carry["key"])
        return BrainAction(logits=3.0 * jax.random.normal(draw, (13,), jnp.float32)), {"key": key}


@pytest.fixture(scope="module")
def chem():
    return compile_catalog()


@pytest.fixture(scope="module")
def brain():
    return _RandomBrain()


def _batch(chem, brain, cfg, health):
    """Return stacked worlds; a body that starts below full health also starts without energy, so it starves."""
    health = jnp.asarray(health, jnp.float32)
    count = int(health.shape[0])
    worlds = [init_world(cfg, chem, brain, jax.random.PRNGKey(seed)) for seed in range(1, count + 1)]
    states = jax.tree.map(lambda *xs: jnp.stack(xs), *worlds)
    energy = jnp.where(health < 100.0, 0.0, states.bodies.energy)
    return states.replace(bodies=states.bodies.replace(health=health, energy=energy)), jnp.zeros((count, AGENTS))


def _reference(chem, brain, cfg, steps, states, genomes):
    """Sum the metrics of one full rollout, as the Stage 1 evaluator did before chunking."""
    run = jax.jit(jax.vmap(lambda s, g: run_steps(s, g, chem, brain, cfg, steps, rate_start_tick=0)))
    _final, stacked = run(states, genomes)
    return (
        np.asarray(stacked["food_energy_gain"].sum(axis=1), dtype=np.float32),
        np.asarray(stacked["alive"].sum(axis=1), dtype=np.float32),
    )


@pytest.mark.parametrize(
    ("physics_ticks", "chunk", "health", "stops_early"),
    [
        (1, 8, [[100.0, 100.0], [100.0, 100.0]], False),
        # Compare with a static reference and a short last chunk, then a traced reference.
        pytest.param(4, 16, [[100.0, 100.0], [100.0, 100.0]], False, marks=pytest.mark.slow),
        pytest.param(3, 8, [[100.0, 100.0], [100.0, 100.0]], False, marks=pytest.mark.slow),
        (1, 8, [[6.0, 10.0], [3.0, 0.5]], True),  # every body starves early: the rollout stops
        (1, 8, [[6.0, 10.0], [3.0, 100.0]], False),  # one body lives on, so the batch runs to the end
    ],
)
def test_chunked_rollout_matches_full_rollout(chem, brain, physics_ticks, chunk, health, stops_early):
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=AGENTS, physics_ticks=physics_ticks, use_pass_rates=True)
    steps = 40
    states, genomes = _batch(chem, brain, cfg, health)
    want_food, want_alive = _reference(chem, brain, cfg, steps, states, genomes)
    rollout = ChunkedRollout(chem, cfg, steps, chunk_steps=chunk)
    food, alive = rollout.food_alive(brain, states, genomes)
    np.testing.assert_array_equal(food, want_food)
    np.testing.assert_array_equal(alive, want_alive)
    stats = rollout.take_stats()
    assert stats["steps_planned"] == 2 * steps
    assert (stats["steps_run"] < stats["steps_planned"]) is stops_early
    assert stats["compile_s"] > 0.0
    assert rollout.take_stats() == {"compile_s": 0.0, "steps_run": 0, "steps_planned": 0}


def test_dead_chunk_advances_like_idle_physics_without_an_inner_alive_check(chem, brain, monkeypatch):
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=AGENTS, physics_ticks=1)
    states, genomes = _batch(chem, brain, cfg, [[100.0, 100.0], [100.0, 100.0]])
    states = states.replace(
        bodies=states.bodies.replace(alive=jnp.zeros_like(states.bodies.alive)),
        last_reward_delta=jnp.ones_like(states.last_reward_delta),
    )
    tick = jnp.asarray(5, jnp.int32)
    idle = jax.jit(jax.vmap(lambda state: world_step._idle_step(state, chem, cfg, tick, 1)))
    expected, _ = idle(states)

    # Exercise the accelerator policy on CPU without changing the backend for native calls.
    backend = Mock(wraps=jax)
    backend.default_backend.return_value = "gpu"
    monkeypatch.setattr(world_step, "jax", backend)
    monkeypatch.setattr(world_step, "_any_alive", Mock(side_effect=AssertionError("per-step check")))
    run = ChunkedRollout(chem, cfg, 1)._program(brain, 1, 1)
    actual, metrics = jax.jit(run)(states, genomes, tick)
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for new, old in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(new, old, strict=True)
    for value in metrics.values():
        np.testing.assert_array_equal(value, jnp.zeros_like(value))

    long = chunked_rollout.CHUNK_STEPS + 1
    run = ChunkedRollout(chem, cfg, long, chunk_steps=long)._program(brain, long, 1)
    with pytest.raises(AssertionError, match="per-step check"):
        jax.make_jaxpr(run)(states, genomes, tick)


def test_chunks_reuse_one_compiled_rollout(chem, brain):
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=AGENTS, physics_ticks=1, use_pass_rates=True)
    # The CPU loop takes the schedule from the traced tick, even across different residues.
    rollout = ChunkedRollout(chem, cfg, 24, chunk_steps=6 if jax.default_backend() == "cpu" else 8)
    states, genomes = _batch(chem, brain, cfg, [[100.0, 100.0], [100.0, 100.0]])
    expected = _reference(chem, brain, cfg, 24, states, genomes)
    for _ in range(2):
        np.testing.assert_array_equal(rollout.food_alive(brain, states, genomes), expected)
    assert len(rollout._compiled) == 1
    assert all(kept is brain for kept, _executable in rollout._compiled.values())


@pytest.mark.parametrize("steps", [40, 42])
def test_different_early_stops_reuse_metric_shapes(chem, brain, steps):
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=AGENTS, physics_ticks=1)
    rollout = ChunkedRollout(chem, cfg, steps, chunk_steps=4)
    early, genomes = _batch(chem, brain, cfg, [[1.0, 1.0]] * 3)
    late = early.replace(bodies=early.bodies.replace(health=jnp.full_like(early.bodies.health, 17.0)))
    _, alive = rollout.food_alive(brain, late, genomes)
    np.testing.assert_array_equal(alive, np.full((3, AGENTS), 4))
    assert rollout.take_stats()["steps_run"] == 3 * 8

    with jax.no_tracing():
        food, alive = rollout.food_alive(brain, early, genomes)
    np.testing.assert_array_equal(food, np.zeros((3, AGENTS)))
    np.testing.assert_array_equal(alive, np.zeros((3, AGENTS)))
    assert rollout.take_stats()["steps_run"] == 3 * 4


def test_non_cpu_schedule_residue_matches_full_rollout(chem, brain, monkeypatch):
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=AGENTS, physics_ticks=1, use_pass_rates=True)
    assert _schedule_residue(cfg, 6, backend="cpu") is None
    assert _schedule_residue(cfg, 6, backend="gpu") == 0
    assert _schedule_residue(cfg, 5, backend="gpu") == 1
    assert _schedule_residue(WorldConfig(grid=Config(8, 8, 8), use_pass_rates=False), 6, backend="gpu") is None
    monkeypatch.setattr(chunked_rollout, "_schedule_residue", lambda c, step: _schedule_residue(c, step, backend="gpu"))
    rollout = ChunkedRollout(chem, cfg, 16, chunk_steps=8)
    states, genomes = _batch(chem, brain, cfg, [[100.0, 100.0], [100.0, 100.0]])
    expected = _reference(chem, brain, cfg, 16, states, genomes)
    np.testing.assert_array_equal(rollout.food_alive(brain, states, genomes), expected)
    assert [key[2] for key in rollout._compiled] == [0]


def test_zero_steps_give_zero_sums_without_a_rollout(chem, brain):
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=AGENTS, physics_ticks=1, use_pass_rates=True)
    rollout = ChunkedRollout(chem, cfg, 0)
    states, genomes = _batch(chem, brain, cfg, [[100.0, 100.0], [100.0, 100.0]])
    food, alive = rollout.food_alive(brain, states, genomes)
    np.testing.assert_array_equal(food, np.zeros((2, AGENTS)))
    np.testing.assert_array_equal(alive, np.zeros((2, AGENTS)))
    assert rollout._compiled == {}
    with pytest.raises(ValueError, match="chunk_steps"):
        ChunkedRollout(chem, cfg, 10, chunk_steps=0)


@pytest.mark.parametrize(("steps", "expected"), [(4000, 200), (4096, 128), (4100, 200), (100, 100), (36, 36), (5, 5)])
def test_chunk_length_is_a_period_multiple_that_divides_the_steps(steps, expected):
    assert chunk_length(steps) == expected


@pytest.mark.parametrize(
    ("name", "steps", "chunk", "health", "buckets", "expect_smaller_steps", "expect_shapes"),
    [
        (
            "staggered_death",
            40,
            8,
            [[1.0, 2.0], [100.0, 1.0], [2.0, 3.0], [1.0, 100.0], [3.0, 4.0], [100.0, 100.0]],
            (2, 4),
            True,
            [4, 6],
        ),
        (
            "noncontiguous_survivors",
            40,
            8,
            [[1.0, 1.0], [100.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 100.0], [1.0, 1.0]],
            (2, 4),
            True,
            [2, 6],
        ),
        (
            "no_deaths",
            24,
            8,
            [[100.0, 100.0], [100.0, 100.0], [100.0, 100.0], [100.0, 100.0]],
            (1, 2),
            False,
            [4],
        ),
        (
            "all_deaths",
            40,
            8,
            [[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]],
            (1, 2),
            True,
            [4],
        ),
        (
            "short_tail_with_padding",
            28,
            8,
            [[1.0, 1.0], [1.0, 1.0], [100.0, 1.0], [1.0, 1.0]],
            (2,),
            True,
            [2, 4],
        ),
    ],
)
def test_compaction_matches_full_rollout_byte_for_byte(
    chem, brain, name, steps, chunk, health, buckets, expect_smaller_steps, expect_shapes
):
    del name
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=AGENTS, physics_ticks=1, use_pass_rates=True)
    states, genomes = _batch(chem, brain, cfg, health)
    want_food, want_alive = _reference(chem, brain, cfg, steps, states, genomes)
    rollout = ChunkedRollout(chem, cfg, steps, chunk_steps=chunk, compact_sizes=buckets)
    food, alive = rollout.food_alive(brain, states, genomes)
    assert food.tobytes() == want_food.tobytes()
    assert alive.tobytes() == want_alive.tobytes()
    stats = rollout.take_stats()
    assert stats["steps_planned"] == len(health) * steps
    assert (stats["steps_run"] < stats["steps_planned"]) is expect_smaller_steps
    assert rollout.compiled_batch_sizes() == expect_shapes


def test_compaction_rejects_non_positive_bucket_sizes(chem):
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=AGENTS, physics_ticks=1, use_pass_rates=True)
    with pytest.raises(ValueError, match="compact_sizes"):
        ChunkedRollout(chem, cfg, 16, chunk_steps=8, compact_sizes=(0, 4))


def _fruit_inputs(chem, brain):
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=AGENTS, physics_ticks=1, use_pass_rates=True)
    state = init_world(
        cfg,
        chem,
        brain,
        jax.random.PRNGKey(0),
        spawn_pos=np.array([[1, 2, 2], [1, 2, 4]], dtype=np.int32),
    )
    material = state.cells.material.at[2, 2, 2:5:2].set(chem.names.index("fruit"))
    material = material.at[1, 1, 2:5:2].set(chem.names.index("rock"))
    state = state.replace(
        cells=state.cells.replace(material=material),
        bodies=state.bodies.replace(energy=jnp.array([150.0, 140.0], jnp.float32)),
    )
    states = jax.tree.map(lambda x: x[None], state)
    eat = jnp.zeros((1, AGENTS, 13), jnp.float32).at[:, :, 8].set(1.0)
    return cfg, states, eat


def test_rollout_credits_only_retained_fruit_energy(chem, canonical_logit_brain):
    cfg, states, eat = _fruit_inputs(chem, canonical_logit_brain)
    rollout = ChunkedRollout(chem, cfg, steps=1)
    food, alive = rollout.food_alive(canonical_logit_brain, states, eat)
    np.testing.assert_array_equal(food, [[0.0, 10.0]])
    np.testing.assert_array_equal(alive, [[1, 1]])


def test_rollout_distinguishes_same_shape_genomes_with_different_keys(chem):
    class OptionalAction(_RandomBrain):
        def apply(self, params, carry, obs):
            logits = params.get("eat", jnp.zeros((13,), jnp.float32))
            return BrainAction(logits=logits), carry

    brain = OptionalAction()
    cfg, states, eat = _fruit_inputs(chem, brain)
    rollout = ChunkedRollout(chem, cfg, steps=1)
    for key, gain in (("eat", 10.0), ("idle", 0.0), ("eat", 10.0)):
        food, _ = rollout.food_alive(brain, states, {key: eat})
        np.testing.assert_array_equal(food, [[0.0, gain]])


def test_rollout_distinguishes_weak_and_strong_parameters(chem):
    class ThresholdBrain(_RandomBrain):
        def apply(self, params, carry, obs):
            # A weak float rounds to the float16 threshold. A strong float stays above it.
            delta = params - jnp.float16(1.0)
            logits = jnp.zeros((13,), jnp.float32).at[8].set((delta > 0).astype(jnp.float32))
            return BrainAction(logits=logits), carry

    brain = ThresholdBrain()
    cfg, states, _ = _fruit_inputs(chem, brain)
    rollout = ChunkedRollout(chem, cfg, steps=1)
    weak = jnp.full((1, AGENTS), 1.0002)
    for params, gain in ((weak, 0.0), (weak.astype(weak.dtype), 10.0), (weak, 0.0)):
        food, _ = rollout.food_alive(brain, states, params)
        np.testing.assert_array_equal(food, [[0.0, gain]])


def test_repeated_compaction_keeps_bucket_shapes_and_drops_padding():
    """A second gather still routes survivors to their original worlds, even after a padded first gather."""
    states = jnp.arange(6)
    genomes = {"tag": states + 10}
    original = np.arange(6, dtype=np.int32)
    for alive, target, expected in [
        ([False, True, True, False, True, False], 4, [0, 11, 12, 0, 14, 0]),
        ([False, False, True, False], 2, [0, 0, 0, 0, 14, 0]),
    ]:
        states, genomes, original = chunked_rollout._compact_batch(
            states, genomes, np.array(alive), original, target, 6
        )
        assert original.shape == states.shape == (target,)
        np.testing.assert_array_equal(genomes["tag"], states + 10)
        placed = chunked_rollout._place_chunk(6, original, genomes)
        np.testing.assert_array_equal(placed["tag"], expected)


def test_chunk_starts_and_step_counts_with_dying_worlds(chem, monkeypatch):
    """The food of a chunk is its start tick, and world `i` dies after chunk `i`."""

    def run(state, genome, chem, brain, cfg, length, rate_start_tick, rate_start_mod):
        left = state.bodies.left - 1
        food = jnp.zeros((length, 1), jnp.float32).at[0].set(rate_start_tick)
        return States(BodiesLeft(left)), {"food_energy_gain": food, "alive": jnp.ones((length, 1), jnp.float32)}

    monkeypatch.setattr(chunked_rollout, "_run_chunk", run)
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=1, physics_ticks=4)
    rollout = ChunkedRollout(chem, cfg, 15, chunk_steps=5, compact_sizes=(1,))
    food, _alive = rollout.food_alive(object(), States(BodiesLeft(jnp.array([[1], [9]]))), jnp.zeros((2, 1)))
    np.testing.assert_array_equal(food, [[0], [0 + 20 + 40]])
    assert rollout.take_stats()["steps_run"] == 2 * 5 + 5 + 5
    assert _schedule_residue(cfg, 1, backend="gpu") == 4


def test_chunk_sums_keep_the_full_episode_reduction_order(chem, monkeypatch):
    """Fusing a concatenation into the reduction can change the last bits of the food totals."""

    def run(state, genome, chem, brain, cfg, length, rate_start_tick, rate_start_mod):
        food = jax.lax.dynamic_slice_in_dim(genome, rate_start_tick, length)
        return state, {"food_energy_gain": food, "alive": jnp.ones_like(food, dtype=bool)}

    monkeypatch.setattr(chunked_rollout, "_run_chunk", run)
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=4, physics_ticks=1)
    rollout = ChunkedRollout(chem, cfg, 40, chunk_steps=4)
    rng = np.random.default_rng(44592)
    gains = jnp.asarray(np.exp2(rng.uniform(-26, 8, size=(2, 40, 4))), dtype=jnp.float32)
    states = States(BodiesLeft(jnp.ones((2, 4), dtype=jnp.int32)))
    food, alive = rollout.food_alive(object(), states, gains)
    np.testing.assert_array_equal(food, gains.sum(axis=1))
    np.testing.assert_array_equal(alive, np.full((2, 4), 40))


@flax.struct.dataclass
class BodiesLeft:
    """Bodies that live for `left` more chunks."""

    left: jax.Array

    @property
    def alive(self):
        return self.left > 0


@flax.struct.dataclass
class States:
    bodies: BodiesLeft
