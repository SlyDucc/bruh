"""Check that chunked rollouts with an early stop match one full `run_steps` rollout bit for bit."""

import numpy as np
import pytest
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.io import BrainAction
from evolutionary_neural_networks.scenarios.runner import chunked_rollout
from evolutionary_neural_networks.scenarios.runner.chunked_rollout import (
    ChunkedRollout,
    chunk_length,
)
from evolutionary_neural_networks.scenarios.world import WorldConfig, init_world, run_steps
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.tensors import TensorRecord, as_numpy, tensor_record, tree_map, tree_stack

pytestmark = pytest.mark.xdist_group("world")

AGENTS = 2


class _RandomBrain:
    """Draws new logits each step from its carry key, so bodies move, eat, dig, and place."""

    def initialize_carry(self, key, obs=None):
        return {"key": key}

    def apply(self, params, carry, obs):
        del params, obs
        key, draw = rng.split(carry["key"])
        return BrainAction(logits=3.0 * rng.normal(draw, (13,), torch.float32)), {"key": key}


@pytest.fixture(scope="module")
def chem():
    return compile_catalog()


@pytest.fixture(scope="module")
def brain():
    return _RandomBrain()


def _batch(chem, brain, cfg, health):
    """Return stacked worlds; a body that starts below full health also starts without energy, so it starves."""
    health = torch.as_tensor(health, dtype=torch.float32)
    count = int(health.shape[0])
    worlds = [init_world(cfg, chem, brain, rng.key(seed)) for seed in range(1, count + 1)]
    states = tree_stack(worlds)
    energy = torch.where(health < 100.0, 0.0, states.bodies.energy)
    return states.replace(bodies=states.bodies.replace(health=health, energy=energy)), torch.zeros((count, AGENTS))


def _reference(chem, brain, cfg, steps, states, genomes):
    """Sum the metrics of one full rollout, as the Stage 1 evaluator did before chunking."""
    _final, stacked = run_steps(states, genomes, chem, brain, cfg, steps, rate_start_tick=0)
    return (
        as_numpy(stacked["food_energy_gain"].sum(dim=1), dtype=np.float32),
        as_numpy(stacked["alive"].sum(dim=1), dtype=np.float32),
    )


@pytest.mark.parametrize(
    ("physics_ticks", "chunk", "health", "stops_early"),
    [
        (1, 8, [[100.0, 100.0], [100.0, 100.0]], False),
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
    assert rollout.take_stats() == {"steps_run": 0, "steps_planned": 0}


def test_dead_worlds_earn_nothing_and_stop_after_one_chunk(chem, canonical_logit_brain):
    cfg, states, eat = _fruit_inputs(chem, canonical_logit_brain)
    states = states.replace(
        bodies=states.bodies.replace(alive=torch.zeros_like(states.bodies.alive)),
        last_reward_delta=torch.ones_like(states.last_reward_delta),
    )
    rollout = ChunkedRollout(chem, cfg, 40, chunk_steps=8)
    food, alive = rollout.food_alive(canonical_logit_brain, states, eat)
    np.testing.assert_array_equal(food, [[0.0, 0.0]])
    np.testing.assert_array_equal(alive, [[0.0, 0.0]])
    assert rollout.take_stats() == {"steps_run": 8, "steps_planned": 40}


@pytest.mark.parametrize("chunk", (5, 6, 8))
def test_repeated_rollouts_follow_the_schedule_across_chunk_boundaries(chem, brain, chunk):
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=AGENTS, physics_ticks=1, use_pass_rates=True)
    rollout = ChunkedRollout(chem, cfg, 24, chunk_steps=chunk)
    states, genomes = _batch(chem, brain, cfg, [[100.0, 100.0], [100.0, 100.0]])
    expected = _reference(chem, brain, cfg, 24, states, genomes)
    for _ in range(2):
        np.testing.assert_array_equal(rollout.food_alive(brain, states, genomes), expected)


@pytest.mark.parametrize("steps", [40, 42])
def test_different_early_stops_reuse_metric_shapes(chem, brain, steps):
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=AGENTS, physics_ticks=1)
    rollout = ChunkedRollout(chem, cfg, steps, chunk_steps=4)
    early, genomes = _batch(chem, brain, cfg, [[1.0, 1.0]] * 3)
    late = early.replace(bodies=early.bodies.replace(health=torch.full_like(early.bodies.health, 17.0)))
    _, alive = rollout.food_alive(brain, late, genomes)
    np.testing.assert_array_equal(alive, np.full((3, AGENTS), 4))
    assert rollout.take_stats()["steps_run"] == 3 * 8

    food, alive = rollout.food_alive(brain, early, genomes)
    np.testing.assert_array_equal(food, np.zeros((3, AGENTS)))
    np.testing.assert_array_equal(alive, np.zeros((3, AGENTS)))
    assert rollout.take_stats()["steps_run"] == 3 * 4


def test_zero_steps_give_zero_sums_without_a_rollout(chem, brain):
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=AGENTS, physics_ticks=1, use_pass_rates=True)
    rollout = ChunkedRollout(chem, cfg, 0)
    states, genomes = _batch(chem, brain, cfg, [[100.0, 100.0], [100.0, 100.0]])
    food, alive = rollout.food_alive(brain, states, genomes)
    np.testing.assert_array_equal(food, np.zeros((2, AGENTS)))
    np.testing.assert_array_equal(alive, np.zeros((2, AGENTS)))
    assert rollout.take_stats() == {"steps_run": 0, "steps_planned": 0}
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
    chem, brain, name, steps, chunk, health, buckets, expect_smaller_steps, expect_shapes, monkeypatch
):
    del name
    widths = set()

    def run(states, *args, **kwargs):
        widths.add(states.bodies.alive.shape[0])
        return run_steps(states, *args, **kwargs)

    monkeypatch.setattr(chunked_rollout, "run_steps", run)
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
    assert sorted(widths) == expect_shapes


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
        rng.key(0),
        spawn_pos=np.array([[1, 2, 2], [1, 2, 4]], dtype=np.int32),
    )
    material = state.cells.material.clone()
    material[2, 2, 2:5:2] = chem.names.index("fruit")
    material[1, 1, 2:5:2] = chem.names.index("rock")
    state = state.replace(
        cells=state.cells.replace(material=material),
        bodies=state.bodies.replace(energy=torch.tensor([150.0, 140.0])),
    )
    states = tree_map(lambda x: x[None], state)
    eat = torch.zeros((1, AGENTS, 13))
    eat[:, :, 8] = 1.0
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
            logits = params.get("eat", torch.zeros(13))
            return BrainAction(logits=logits), carry

    brain = OptionalAction()
    cfg, states, eat = _fruit_inputs(chem, brain)
    rollout = ChunkedRollout(chem, cfg, steps=1)
    for key, gain in (("eat", 10.0), ("idle", 0.0), ("eat", 10.0)):
        food, _ = rollout.food_alive(brain, states, {key: eat})
        np.testing.assert_array_equal(food, [[0.0, gain]])


def test_rollout_preserves_parameter_precision(chem):
    class ThresholdBrain(_RandomBrain):
        def apply(self, params, carry, obs):
            logits = (torch.arange(13) == 8).float() * (params > 1.0)
            return BrainAction(logits=logits), carry

    brain = ThresholdBrain()
    cfg, states, _ = _fruit_inputs(chem, brain)
    rollout = ChunkedRollout(chem, cfg, steps=1)
    values = torch.full((1, AGENTS), 1.0002)
    for params, gain in ((values.half(), 0.0), (values, 10.0), (values.half(), 0.0)):
        food, _ = rollout.food_alive(brain, states, params)
        np.testing.assert_array_equal(food, [[0.0, gain]])


def test_repeated_compaction_keeps_bucket_shapes_and_drops_padding(chem, monkeypatch):
    """A second gather still routes survivors to their original worlds, even after a padded first gather."""
    widths = []

    def run(state, genome, chem, brain, cfg, length, rate_start_tick):
        widths.append(len(state.bodies.left))
        left = state.bodies.left - 1
        metrics = {"food_energy_gain": genome["tag"].unsqueeze(1), "alive": state.bodies.alive.unsqueeze(1)}
        return States(BodiesLeft(left)), metrics

    monkeypatch.setattr(chunked_rollout, "run_steps", run)
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=1, physics_ticks=1)
    rollout = ChunkedRollout(chem, cfg, 3, chunk_steps=1, compact_sizes=(2, 4))
    states = States(BodiesLeft(torch.tensor([[1], [2], [2], [1], [3], [1]])))
    food, alive = rollout.food_alive(object(), states, {"tag": torch.arange(10.0, 16.0)[:, None]})
    assert widths == [6, 4, 2]
    np.testing.assert_array_equal(food, [[10], [22], [24], [13], [42], [15]])
    np.testing.assert_array_equal(alive, [[1], [2], [2], [1], [3], [1]])


def test_chunk_starts_and_step_counts_with_dying_worlds(chem, monkeypatch):
    """The food of a chunk is its start tick, and world `i` dies after chunk `i`."""

    def run(state, genome, chem, brain, cfg, length, rate_start_tick):
        left = state.bodies.left - 1
        food = torch.zeros((len(left), length, 1))
        food[:, 0] = rate_start_tick
        return States(BodiesLeft(left)), {"food_energy_gain": food, "alive": torch.ones_like(food)}

    monkeypatch.setattr(chunked_rollout, "run_steps", run)
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=1, physics_ticks=4)
    rollout = ChunkedRollout(chem, cfg, 15, chunk_steps=5, compact_sizes=(1,))
    food, _alive = rollout.food_alive(object(), States(BodiesLeft(torch.tensor([[1], [9]]))), torch.zeros((2, 1)))
    np.testing.assert_array_equal(food, [[0], [0 + 20 + 40]])
    assert rollout.take_stats()["steps_run"] == 2 * 5 + 5 + 5


def test_chunk_sums_keep_the_full_episode_reduction_order(chem, monkeypatch):
    """Summing within each chunk first can change the last bits of the food totals."""

    def run(state, genome, chem, brain, cfg, length, rate_start_tick):
        food = genome[:, rate_start_tick : rate_start_tick + length]
        return state, {"food_energy_gain": food, "alive": torch.ones_like(food, dtype=bool)}

    monkeypatch.setattr(chunked_rollout, "run_steps", run)
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=4, physics_ticks=1)
    rollout = ChunkedRollout(chem, cfg, 40, chunk_steps=4)
    samples = np.random.default_rng(44592)
    gains = torch.as_tensor(np.exp2(samples.uniform(-26, 8, size=(2, 40, 4))), dtype=torch.float32)
    states = States(BodiesLeft(torch.ones((2, 4), dtype=torch.int32)))
    food, alive = rollout.food_alive(object(), states, gains)
    np.testing.assert_array_equal(food, gains.sum(axis=1))
    np.testing.assert_array_equal(alive, np.full((2, 4), 40))


@tensor_record
class BodiesLeft(TensorRecord):
    """Bodies that live for `left` more chunks."""

    left: torch.Tensor

    @property
    def alive(self):
        return self.left > 0


@tensor_record
class States(TensorRecord):
    bodies: BodiesLeft
