"""Shared catalog builders and constants for the communication-stage test modules."""

import numpy as np
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.genome_io import tile_genome
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import BrainAction, BrainConfig, BrainObs
from evolutionary_neural_networks.scenarios.scripted.comm import ScriptedScout
from evolutionary_neural_networks.scenarios.tasks.comm import (
    build_comm_cells,
    comm_chem,
    food_side_draw,
)
from evolutionary_neural_networks.scenarios.world import WorldConfig, act_step, init_world
from evolutionary_neural_networks.sim_adapter.agents.bodies import BodyConfig
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.tensors import tree_leaves, tree_stack

GRID_MIN = Config(14, 8, 14)
NEAR_AHEAD = 22
_FWD_XZ = ((1, 0), (0, 1), (-1, 0), (0, -1))


def _make_chem() -> Chemistry:
    """Return the compiled shipped catalog."""
    return compile_catalog()


def _make_chem_c(chem: Chemistry) -> Chemistry:
    """Return the comm chemistry (no fruit rot, glass hardness 80)."""
    return comm_chem(chem)


def _mid(chem: Chemistry, name: str) -> int:
    """Return the material id for a name in a compiled catalog."""
    return chem.names.index(name)


class _StubBrain:
    """Idle brain for the two-channel communication world."""

    def initialize_carry(self, key, obs=None):
        return {"key": key}

    def default_params(self) -> dict:
        return {}

    def apply(self, params, carry, obs):
        return BrainAction(logits=torch.zeros((14,), dtype=torch.float32)), carry


class _CounterListener:
    """Noop listener whose carry counts applies (`carry["n"] + 1` per step).

    One-field carry for the listener-carry test in
    `test_comm_rollout.py`: after `trials=2, steps_per_trial=2` the
    final count is 4 only if the rollout keeps the listener carry
    across trials (a per-trial reset would leave 2). Logits are
    zeros of width 14, matching the scout's channel count.
    """

    def initialize_carry(self, key, obs=None):
        return {"n": torch.zeros((), dtype=torch.int32)}

    def default_params(self) -> dict:
        return {}

    def apply(self, params, carry, obs):
        return BrainAction(logits=torch.zeros((14,), dtype=torch.float32)), {"n": carry["n"] + 1}


def _logits(specs, width):
    arr = np.zeros((len(specs), width), dtype=np.float32)
    for i, spec in enumerate(specs):
        for index, value in spec.items():
            arr[i, index] = value
    return torch.as_tensor(arr)


_GENOMES: dict = {}


def _fresh_genome(brain_cfg: BrainConfig, seed: int):
    """Return one `GrowingBrain` genome built the way `test_genome_io` does.

    Cached per (config, seed): the build is deterministic and callers
    never mutate the genome arrays in place.
    """
    key = (brain_cfg, seed)
    if key not in _GENOMES:
        brain = GrowingBrain(brain_cfg)
        obs = _matter_obs(brain_cfg.scalar_inputs, seed=21)
        genome = brain.init(rng.key(seed), brain.initialize_carry(rng.key(seed), None), obs)
        _GENOMES[key] = (brain, genome)
    return _GENOMES[key]


def _fruit_rgb(chem: Chemistry) -> np.ndarray:
    """Return the normalised fruit colour from the compiled catalog."""
    return np.asarray(chem.color[_mid(chem, "fruit")], dtype=np.float32) / 255.0


def _min_fruit_dist(spatial_agent, fruit_rgb: np.ndarray) -> float:
    """Return the least RGB distance to fruit over sensed cells."""
    rgb = np.asarray(spatial_agent)[..., 0:3].reshape(-1, 3)
    return float(np.linalg.norm(rgb - fruit_rgb[None, :], axis=1).min())


def _apply(cells, bodies, logits, key, *, chem, cfg):
    """Resolve native actions before physics and settlement."""
    return act_step(cells, bodies, logits, chem, cfg, key).resolved[:3]


def _comm_setup(chem_c, worlds: int, *, listener=None, genome=None):
    """Build the same rotated rooms, spawns and keys for a counter or a growing brain."""
    brain_listener = listener if listener is not None else _CounterListener()
    init_keys = [rng.key(9300 + w) for w in range(worlds)]
    wcfg = WorldConfig(grid=GRID_MIN, body=BodyConfig(signal_channels=2), max_agents=2, physics_ticks=1)
    states_list, west_list, east_list, food_list = [], [], [], []
    for w in range(worlds):
        cells, spawn, meta = build_comm_cells(GRID_MIN, chem_c, seed=9200 + w, side=w % 4, food_side=w % 2)
        state = init_world(wcfg, chem_c, brain_listener, init_keys[w], spawn, cells)
        state = state.replace(
            bodies=state.bodies.replace(facing=torch.as_tensor(meta["init_facing"], dtype=torch.int32))
        )
        states_list.append(state)
        west_list.append(np.asarray(meta["west_mask"]))
        east_list.append(np.asarray(meta["east_mask"]))
        food_list.append(int(meta["food_side"]))
    states = tree_stack(states_list)
    return {
        "brain_listener": brain_listener,
        "wcfg": wcfg,
        "states": states,
        "scout_genomes": tile_genome(ScriptedScout().default_params(), worlds),
        "listener_genomes": tile_genome(genome, worlds) if genome is not None else torch.zeros((worlds, 1)),
        "init_keys": init_keys,
        "west": torch.as_tensor(np.stack(west_list)),
        "east": torch.as_tensor(np.stack(east_list)),
        "food0": torch.as_tensor(food_list, dtype=torch.int32),
        "rng_keys": rng.split(rng.key(12345), worlds),
        "worlds": worlds,
    }


def _assert_rollout_outputs(out, worlds: int, steps_per_trial: int, trials: int) -> None:
    """Pin all 9 rollout outputs: shapes, dtypes, and value bounds.

    Group food sums the per-trial food, per-trial food is never negative,
    the scout signal mean is finite, alive steps stay within the
    total step count, and a correct final choice implies some
    chamber was entered.
    """
    assert len(out) == 9
    group_food, alive, scout_sig, correct, chose_any, t_correct, t_food, food_seq, _carry = out
    assert np.asarray(group_food).shape == (worlds,) and np.asarray(group_food).dtype == np.float32
    assert np.asarray(alive).shape == (worlds, 2) and np.asarray(alive).dtype == np.float32
    assert np.asarray(scout_sig).shape == (worlds, trials, 2) and np.asarray(scout_sig).dtype == np.float32
    assert np.asarray(correct).shape == (worlds,) and np.asarray(correct).dtype == np.bool_
    assert np.asarray(chose_any).shape == (worlds,) and np.asarray(chose_any).dtype == np.bool_
    assert np.asarray(t_correct).shape == (worlds, trials) and np.asarray(t_correct).dtype == np.bool_
    assert np.asarray(t_food).shape == (worlds, trials) and np.asarray(t_food).dtype == np.float32
    assert np.asarray(food_seq).shape == (worlds, trials) and np.asarray(food_seq).dtype == np.int32
    np.testing.assert_allclose(np.asarray(group_food), np.asarray(t_food).sum(axis=1), atol=1e-3)
    assert bool(np.all(np.asarray(t_food) >= 0.0))
    assert bool(np.all(np.isfinite(np.asarray(scout_sig))))
    total = steps_per_trial * trials
    assert bool(np.all(np.asarray(alive) >= 0.0) and np.all(np.asarray(alive) <= total))
    assert bool(np.all(~np.asarray(correct) | np.asarray(chose_any)))


def _assert_food_seq(setup, out) -> None:
    """Pin the 2-trial food sequence: trial 0 passed sides, trial 1 the draw."""
    food_seq = np.asarray(out[7])
    assert food_seq.shape == (setup["worlds"], 2) and food_seq.dtype == np.int32
    np.testing.assert_array_equal(food_seq[:, 0], np.asarray(setup["food0"]))
    keys = np.asarray(setup["rng_keys"])
    for w in range(setup["worlds"]):
        assert int(food_seq[w, 1]) == int(food_side_draw(torch.as_tensor(keys[w]), 1))


def _assert_rerun_equal(out, out_b) -> None:
    """Pin a rerun: the first 8 outputs and every final-carry leaf match."""
    for idx in range(8):
        np.testing.assert_array_equal(np.asarray(out[idx]), np.asarray(out_b[idx]))
    for leaf_a, leaf_b in zip(tree_leaves(out[8]), tree_leaves(out_b[8]), strict=True):
        np.testing.assert_array_equal(np.asarray(leaf_a), np.asarray(leaf_b))


def _matter_obs(scalar_len: int, seed: int) -> BrainObs:
    """Return a fixed non-zero matter observation for genome tests."""
    draw = np.random.default_rng(seed)
    return BrainObs(
        spatial=torch.as_tensor(draw.normal(0.0, 0.5, (54, 10)), dtype=torch.float32),
        scalar=torch.linspace(-0.5, 0.5, scalar_len),
        aim_features=torch.zeros((10,), dtype=torch.float32),
        reward_delta=torch.zeros((), dtype=torch.float32),
        born=torch.zeros((), dtype=torch.bool),
    )
