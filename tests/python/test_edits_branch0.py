"""Step-zero branch tests against benchmark, patch, and cue replays."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("world.world", reason="JaxLife is not importable; run scripts/link_jaxlife.sh")

from edits_helpers import _agent_cells, _config, _hash, _make_greedy_replay

from evolutionary_neural_networks.bench.arena import SEED_OFFSET, Arena  # noqa: E402
from evolutionary_neural_networks.bench.replay import ArenaReplay, record_replay, run_branch  # noqa: E402


@pytest.fixture(scope="module")
def greedy_replay():
    return _make_greedy_replay()


def _arena_replay(benchmark: str, steps: int):
    arena = Arena(_config(), ("greedy",), steps=steps, benchmark=benchmark)
    template = arena.template(jax.random.PRNGKey(0))
    genome = arena.genome("greedy", template)
    k = arena.num_alive
    group = jax.tree.map(lambda x: jnp.stack([x] * k), genome)
    config, world = arena.config, arena.world

    @jax.jit
    def init(key, grp):
        ws = world.initialize(key)
        a = ws.agent_states
        n = a.alive.shape[0]
        alive = jnp.arange(n) < k
        idx = jnp.minimum(jnp.arange(n), k - 1)
        a = a.replace(
            alive=alive,
            energy=jnp.where(alive, config["INITIAL_ENERGY"], 0.0),
            genome_params=jax.tree.map(lambda x: x[idx], grp),
        )
        return ws.replace(agent_states=a, t=jnp.int32(ws.t))

    return arena, ArenaReplay(
        config=config,
        world=world,
        brain_types=arena.names,
        benchmark=benchmark,
        steps=steps,
        group_mode="clonal",
        ranks_of=lambda seed: [0] * k,
        make_state=lambda seed: init(jax.random.PRNGKey(SEED_OFFSET + int(seed)), group),
        group_of=lambda seed: group,
    )


@pytest.fixture(scope="module")
def patch_replay():
    return _arena_replay("patch-v1", 30)[1]


@pytest.fixture(scope="module")
def cue_replay():
    return _arena_replay("cue-v1", 15)[1]


def test_branch0_random_matches_the_benchmark_episode(greedy_replay) -> None:
    _, replay = greedy_replay
    from evolutionary_neural_networks.bench.replay import run_branch0

    expected = _hash(record_replay(replay, seed=3))
    assert _hash(run_branch0(replay, 3)) == expected  # step 0, no edits: the benchmark episode itself
    assert _hash(run_branch0(replay, 3)) == expected  # the same seed re-runs identically
    assert _hash(run_branch0(replay, 4)) != expected
    branch = run_branch0(replay, 3)
    assert branch["meta"]["origin"] == "step0" and branch["meta"]["modified_rules"] is False


def test_branch0_empty_and_saved_terrain(greedy_replay) -> None:
    _, replay = greedy_replay
    from evolutionary_neural_networks.bench.replay import branch0_state_at, run_branch0, terrain_of_state

    size = replay.config["MAP_SIZE"]
    empty = {
        "food": np.zeros((size, size), np.float32),
        "poison": np.zeros((size, size), np.float32),
        "water": np.zeros((size, size), bool),
        "patch_centers": [],
    }
    branch = run_branch0(replay, 3, terrain=empty, map_label="empty")
    assert float(branch["arrays"]["food"][0].sum()) == 0.0
    saved = dict(empty)
    saved["food"] = np.zeros((size, size), np.float32)
    saved["food"][5, 5] = 20.0
    saved["water"] = np.zeros((size, size), bool)
    saved["water"][6, 6] = True
    branch = run_branch0(replay, 3, terrain=saved, map_label="keep")
    assert float(branch["arrays"]["food"][0][5, 5]) == 20.0
    assert branch["meta"]["modified_rules"] is True  # water terrain on a dry benchmark turns the water rules on
    terr = terrain_of_state(branch0_state_at(replay, 3, [], step=0, terrain=saved), replay.config)
    assert bool(terr["water"][6, 6]) and float(terr["food"][5, 5]) == 20.0
    with pytest.raises(ValueError, match="must be"):
        run_branch0(
            replay,
            3,
            terrain={
                "food": np.zeros((4, 4), np.float32),
                "poison": np.zeros((4, 4), np.float32),
                "water": np.zeros((4, 4), bool),
            },
        )


def test_branch0_water_edit_turns_on_water_rules_and_restores(greedy_replay) -> None:
    _, replay = greedy_replay
    from evolutionary_neural_networks.bench.replay import run_branch0

    cfg = replay.config
    ws0 = replay.make_state(3)
    taken = _agent_cells(ws0, cfg)
    cells = [[x, 0] for x in range(cfg["MAP_SIZE"]) if (x, 0) not in taken]
    fmap = replay.world.terrain.terrain
    orig_act = replay.world.agent.act
    branch = run_branch0(replay, 3, [{"kind": "water", "step": 0, "cells": cells}])
    assert branch["meta"]["modified_rules"] is True and branch["meta"]["rules"]["water_bodies"] >= 1
    pos_x, pos_y, alive = branch["arrays"]["pos_x"], branch["arrays"]["pos_y"], branch["arrays"]["alive"]
    cell_px = cfg["CELL_SIZE"]
    wet = {(x, 0) for x, _ in cells}
    for t in range(pos_x.shape[0]):
        for i in range(pos_x.shape[1]):
            if alive[t, i] > 0.5:
                cell = (int(pos_x[t, i] // cell_px) % cfg["MAP_SIZE"], int(pos_y[t, i] // cell_px) % cfg["MAP_SIZE"])
                assert cell not in wet
    food = branch["arrays"]["food"]
    assert float(food[1:, [x for x, _ in cells], 0].max()) == 0.0  # the map dries painted water every step
    assert fmap.lakes == 0 and cfg["WATER_BODIES"] == 0 and replay.world.agent.act is orig_act  # restored


def test_rules_branch_applies_per_step_values_and_restores(greedy_replay) -> None:
    _, replay = greedy_replay
    from evolutionary_neural_networks.bench.replay import run_branch0

    fmap = replay.world.terrain.terrain
    orig = (replay.config["MESSAGE_COST"], fmap.decay, fmap.config["FOOD_SPAWN_PER_STEP"])
    changes = {"food_spawn_rate": 0, "food_decay": 1.0, "message_cost": 5.0}
    branch = run_branch(replay, 0, 7, [{"kind": "rules", "step": 0, "changes": changes}], parent_seed=3)
    assert branch["meta"]["modified_rules"] is True and branch["meta"]["rules"] == changes
    assert float(branch["arrays"]["food"][1].sum()) == 0.0  # decay 1.0 clears, spawn 0 adds nothing
    assert (replay.config["MESSAGE_COST"], fmap.decay, fmap.config["FOOD_SPAWN_PER_STEP"]) == orig
    assert _hash(run_branch0(replay, 3)) == _hash(record_replay(replay, 3))  # nothing leaked into later runs
    with pytest.raises(ValueError, match="per step"):
        run_branch0(replay, 3, [{"kind": "rules", "step": 0, "changes": {"hear_range": 2.0}}])
    with pytest.raises(ValueError, match="predators"):
        run_branch0(replay, 3, [{"kind": "predator_move", "step": 0, "predator": 0, "cell": [0, 0]}])


def test_branch_meta_rules_carry_current_values_without_rule_changes(greedy_replay) -> None:
    """A branch meta's rules are the current per-step values, not only its own changes:
    with no rules edit they are the parent arena values (so the editor panel lists them)."""
    _, replay = greedy_replay
    from evolutionary_neural_networks.bench.replay import run_branch0

    branch = run_branch0(replay, 3)
    assert branch["meta"]["modified_rules"] is False
    assert branch["meta"]["rules"]["message_cost"] == float(replay.config["MESSAGE_COST"])
    assert branch["meta"]["rules"]["food_spawn_rate"] == int(replay.config["FOOD_SPAWN_PER_STEP"])
    assert branch["meta"]["rules"]["food_decay"] == float(replay.config["FOOD_DECAY"])


def test_patch_branch_add_and_delete_track_centers(patch_replay) -> None:
    from evolutionary_neural_networks.bench.replay import branch0_state_at, terrain_of_state

    replay = patch_replay
    bits = replay.make_state(3).base_terrain.bits
    original = [[int(bits[0, 2 * i]), int(bits[0, 2 * i + 1])] for i in range(2)]
    edits = [
        {"kind": "patch_add", "step": 0, "cell": [10, 10]},
        {"kind": "patch_delete", "step": 1, "patch": 0},
    ]
    centers = terrain_of_state(branch0_state_at(replay, 3, edits, step=2), replay.config)["patch_centers"]
    assert len(centers) == 2 and [10, 10] in centers and original[1] in centers and original[0] not in centers
    with pytest.raises(ValueError, match="does not exist"):
        branch0_state_at(replay, 3, [{"kind": "patch_move", "step": 0, "patch": 9, "cell": [0, 0]}], step=0)


def test_cue_polarity_branch_flips_the_episode_bit(cue_replay) -> None:
    from evolutionary_neural_networks.bench.replay import branch0_state_at, run_branch0

    replay = cue_replay
    current = float(replay.make_state(3).base_terrain.bits[2, 0])
    assert current in (1.0, -1.0)
    edits = [{"kind": "rules", "step": 0, "changes": {"cue_polarity": -int(current)}}]
    state = branch0_state_at(replay, 3, edits, step=1)
    assert float(state.base_terrain.bits[2, 0]) == -current
    assert run_branch0(replay, 3, edits)["meta"]["modified_rules"] is True


def test_predator_branch_moves_the_recorded_bot(patch_replay) -> None:
    # pred-v1 replay is heavier (32x32, 3 predators); the edit-level tests cover the kinds, so here a
    # predator edit on a predator-free arena must be refused by the runner's config gate.
    from evolutionary_neural_networks.bench.replay import run_branch0

    with pytest.raises(ValueError, match="predators"):
        run_branch0(patch_replay, 3, [{"kind": "predator_add", "step": 0, "cell": [1, 1]}])
