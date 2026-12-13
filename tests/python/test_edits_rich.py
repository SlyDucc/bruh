"""Direct world-edit tests for poison, water, land, patches, predators, and rules."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("world.world", reason="JaxLife is not importable; run scripts/link_jaxlife.sh")

from edits_helpers import _agent_cells, _free_cell, _with_food

from evolutionary_neural_networks.bench.edits import apply_edit, validate_edit  # noqa: E402
from evolutionary_neural_networks.world.config import WATER_MOVE_COST, food_world_config  # noqa: E402
from evolutionary_neural_networks.world.setup import build_world  # noqa: E402


def _rich_config(**food):
    base = {
        "FOOD_CUES": True,
        "FOOD_PATCHES": 2,
        "PREDATORS": 2,
        "NUM_BOTS": 2,
        "BOT_STEP_RATIO": 1,
        "AGENT_NUM_VIEW_BOTS": 1,
    }
    return food_world_config(num_agents=16, map_size=16, seed=0, food={**base, **food})


@pytest.fixture(scope="module")
def rich_world_and_state():
    world = build_world(_rich_config(), food=True, shares={"mlp": 0.5, "greedy": 0.5})
    return world, world.initialize(jax.random.PRNGKey(0))


@pytest.fixture(scope="module")
def dry_world_and_state():
    cfg = food_world_config(num_agents=16, map_size=16, seed=0, food={"FOOD_PATCHES": 0})
    world = build_world(cfg, food=True, shares={"mlp": 0.5, "greedy": 0.5})
    return world, world.initialize(jax.random.PRNGKey(0))


def test_poison_adds_amount_with_the_poison_cue(rich_world_and_state) -> None:
    _, ws = rich_world_and_state
    cfg = _rich_config()
    polarity = float(ws.base_terrain.bits[2, 0])
    poison_cue = 2.0 if polarity >= 0 else 1.0  # type B is poison at +1, type A at -1
    taken = _agent_cells(ws, cfg)
    cell = next(
        (x, y)
        for x in range(cfg["MAP_SIZE"])
        for y in range(cfg["MAP_SIZE"])
        if (x, y) not in taken
        and float(ws.terrain.energy_amt[x, y]) == 0.0
        and float(ws.terrain.energy_gain[x, y]) == 0.0
    )
    out = apply_edit(ws, {"kind": "poison", "cells": [list(cell)]}, cfg)  # default amount = FOOD_AMOUNT
    assert float(out.terrain.energy_amt[cell]) == cfg["FOOD_AMOUNT"]
    assert float(out.terrain.energy_gain[cell]) == poison_cue
    out = apply_edit(out, {"kind": "poison", "cells": [list(cell)], "amount": 10.0}, cfg)
    assert float(out.terrain.energy_amt[cell]) == cfg["FOOD_AMOUNT"] + 10.0  # same cue accumulates
    # Switching a food cell's type drops its old amount first (as RandomFood._apply_cue_batch does).
    food_cue = 1.0 if poison_cue == 2.0 else 2.0
    ws2 = ws.replace(
        terrain=ws.terrain.replace(
            energy_amt=ws.terrain.energy_amt.at[cell].set(9.0),
            energy_gain=ws.terrain.energy_gain.at[cell].set(food_cue),
        )
    )
    out = apply_edit(ws2, {"kind": "poison", "cells": [list(cell)], "amount": 5.0}, cfg)
    assert float(out.terrain.energy_amt[cell]) == 5.0
    out = apply_edit(out, {"kind": "poison", "cells": [list(cell)], "amount": -100.0}, cfg)
    assert float(out.terrain.energy_amt[cell]) == 0.0 and float(out.terrain.energy_gain[cell]) == 0.0


def test_poison_gated_without_food_cues(dry_world_and_state) -> None:
    _, ws = dry_world_and_state
    cfg = food_world_config(num_agents=16, map_size=16, seed=0, food={"FOOD_PATCHES": 0})
    with pytest.raises(ValueError, match="FOOD_CUES"):
        validate_edit({"kind": "poison", "cells": [[0, 0]]}, cfg)
    with pytest.raises(ValueError, match="FOOD_CUES"):
        apply_edit(ws, {"kind": "poison", "cells": [[0, 0]]}, cfg)


def test_water_clears_food_and_refuses_a_cell_with_an_agent(rich_world_and_state) -> None:
    _, ws = rich_world_and_state
    cfg = _rich_config()
    cell = _free_cell(ws, cfg)
    ws = _with_food(ws, cell[0], cell[1], 20.0).replace(
        terrain=ws.terrain.replace(energy_gain=ws.terrain.energy_gain.at[cell].set(2.0))
    )
    out = apply_edit(ws, {"kind": "water", "cells": [list(cell)]}, cfg)
    assert float(out.terrain.move_cost[cell]) == WATER_MOVE_COST
    assert float(out.terrain.energy_amt[cell]) == 0.0 and float(out.terrain.energy_gain[cell]) == 0.0
    agent_cell = sorted(_agent_cells(ws, cfg))[0]
    with pytest.raises(ValueError, match="has an agent"):
        apply_edit(ws, {"kind": "water", "cells": [list(agent_cell)]}, cfg)
    # A dead agent's cell may be painted.
    dead = apply_edit(ws, {"kind": "agent_delete", "agent": 0}, cfg)
    dead_cell = (
        int(float(dead.agent_states.pos_x[0]) // cfg["CELL_SIZE"]) % cfg["MAP_SIZE"],
        int(float(dead.agent_states.pos_y[0]) // cfg["CELL_SIZE"]) % cfg["MAP_SIZE"],
    )
    apply_edit(dead, {"kind": "water", "cells": [list(dead_cell)]}, cfg)


def test_land_restores_only_water_cells(rich_world_and_state) -> None:
    _, ws = rich_world_and_state
    cfg = _rich_config()
    cell = _free_cell(ws, cfg)
    wet = apply_edit(ws, {"kind": "water", "cells": [list(cell)]}, cfg)
    out = apply_edit(wet, {"kind": "land", "cells": [list(cell)]}, cfg)
    assert float(out.terrain.move_cost[cell]) == 1.0
    custom = ws.replace(terrain=ws.terrain.replace(move_cost=ws.terrain.move_cost.at[cell].set(1.5)))
    out = apply_edit(custom, {"kind": "land", "cells": [list(cell)]}, cfg)
    assert float(out.terrain.move_cost[cell]) == 1.5  # a non-water terrain cost is untouched


def test_patch_move_add_delete_and_capacity(rich_world_and_state) -> None:
    _, ws = rich_world_and_state
    cfg = _rich_config()
    bits = ws.base_terrain.bits
    first = [int(bits[0, 0]), int(bits[0, 1])]
    out = apply_edit(ws, {"kind": "patch_move", "patch": 0, "cell": [3, 4]}, cfg)
    assert [int(out.base_terrain.bits[0, 0]), int(out.base_terrain.bits[0, 1])] == [3, 4]
    # The config has 2 centers; adding makes the stored count authoritative.
    out = apply_edit(out, {"kind": "patch_add", "cell": [5, 6]}, cfg)
    assert float(out.base_terrain.bits[1, 1]) == 3.0
    assert [int(out.base_terrain.bits[0, 4]), int(out.base_terrain.bits[0, 5])] == [5, 6]
    # Deleting patch 0 moves the last center into its index.
    out = apply_edit(out, {"kind": "patch_delete", "patch": 0}, cfg)
    assert float(out.base_terrain.bits[1, 1]) == 2.0
    assert [int(out.base_terrain.bits[0, 0]), int(out.base_terrain.bits[0, 1])] == [5, 6]
    assert first not in [
        [int(out.base_terrain.bits[0, 2 * i]), int(out.base_terrain.bits[0, 2 * i + 1])] for i in range(2)
    ]
    # Deleting every center stores -1 (the config count would otherwise win again).
    out = apply_edit(out, {"kind": "patch_delete", "patch": 0}, cfg)
    out = apply_edit(out, {"kind": "patch_delete", "patch": 0}, cfg)
    assert float(out.base_terrain.bits[1, 1]) == -1.0
    with pytest.raises(ValueError, match="does not exist"):
        apply_edit(out, {"kind": "patch_move", "patch": 0, "cell": [0, 0]}, cfg)
    # The bits row of a 16-cell map holds at most 8 centers.
    state = ws
    for _ in range(6):
        state = apply_edit(state, {"kind": "patch_add", "cell": [1, 1]}, cfg)
    with pytest.raises(ValueError, match="no free patch slot"):
        apply_edit(state, {"kind": "patch_add", "cell": [1, 1]}, cfg)


def test_patch_gated_without_food_patches(dry_world_and_state) -> None:
    _, ws = dry_world_and_state
    cfg = food_world_config(num_agents=16, map_size=16, seed=0, food={"FOOD_PATCHES": 0})
    for edit in (
        {"kind": "patch_move", "patch": 0, "cell": [0, 0]},
        {"kind": "patch_add", "cell": [0, 0]},
        {"kind": "patch_delete", "patch": 0},
    ):
        with pytest.raises(ValueError, match="FOOD_PATCHES"):
            validate_edit(edit, cfg)
        with pytest.raises(ValueError, match="FOOD_PATCHES"):
            apply_edit(ws, edit, cfg)


def test_predator_move_delete_add(rich_world_and_state) -> None:
    _, ws = rich_world_and_state
    cfg = _rich_config()
    cell = cfg["CELL_SIZE"]
    out = apply_edit(ws, {"kind": "predator_move", "predator": 0, "cell": [2, 2]}, cfg)
    assert float(out.bot_states.pos_x[0]) == 2.5 * cell and float(out.bot_states.pos_y[0]) == 2.5 * cell
    out = apply_edit(ws, {"kind": "predator_delete", "predator": 1}, cfg)
    assert not bool(out.bot_states.alive[1]) and float(out.bot_states.energy[1]) == 0.0
    revived = apply_edit(out, {"kind": "predator_add", "cell": [7, 7]}, cfg)
    assert bool(revived.bot_states.alive[1]) and float(revived.bot_states.energy[1]) == cfg["PRED_INITIAL_ENERGY"]
    assert float(revived.bot_states.pos_x[1]) == 7.5 * cell
    assert float(revived.bot_states.memory[1, 0]) == 0.0  # respawn timer cleared: it is placed, not respawning
    with pytest.raises(ValueError, match="no off-map predator"):
        apply_edit(ws, {"kind": "predator_add", "cell": [1, 1]}, cfg)  # both predators are active
    with pytest.raises(ValueError, match="does not exist"):
        apply_edit(ws, {"kind": "predator_move", "predator": 9, "cell": [1, 1]}, cfg)


def test_predator_gated_without_predators(dry_world_and_state) -> None:
    _, ws = dry_world_and_state
    cfg = food_world_config(num_agents=16, map_size=16, seed=0, food={"FOOD_PATCHES": 0})
    with pytest.raises(ValueError, match="predators"):
        validate_edit({"kind": "predator_move", "predator": 0, "cell": [0, 0]}, cfg)
    with pytest.raises(ValueError, match="predators"):
        apply_edit(ws, {"kind": "predator_delete", "predator": 0}, cfg)


def test_rules_validation_restricts_to_per_step_keys(rich_world_and_state) -> None:
    _, ws = rich_world_and_state
    cfg = _rich_config()
    validate_edit(
        {
            "kind": "rules",
            "changes": {"cue_polarity": -1, "food_spawn_rate": 0, "food_decay": 0.5, "message_cost": 2.0},
        },
        cfg,
    )
    for changes, match in (
        ({"hear_range": 3.0}, "hear_range"),
        ({"vision_range": 1}, "unknown rules"),
        ({}, "non-empty"),
        ({"cue_polarity": 0}, "cue_polarity"),
        ({"cue_polarity": True}, "cue_polarity"),
        ({"food_spawn_rate": -1}, "food_spawn_rate"),
        ({"food_spawn_rate": 1.5}, "food_spawn_rate"),
        ({"food_decay": -0.1}, "food_decay"),
        ({"message_cost": -1.0}, "message_cost"),
    ):
        with pytest.raises(ValueError, match=match):
            validate_edit({"kind": "rules", "changes": changes}, cfg)
    dry = food_world_config(num_agents=16, map_size=16, seed=0, food={"FOOD_PATCHES": 0})
    with pytest.raises(ValueError, match="FOOD_CUES"):
        validate_edit({"kind": "rules", "changes": {"cue_polarity": 1}}, dry)
    # The polarity is a state bit; the other keys leave the state unchanged (the runner consumes them).
    current = int(float(ws.base_terrain.bits[2, 0]))
    out = apply_edit(ws, {"kind": "rules", "changes": {"cue_polarity": -current, "food_spawn_rate": 0}}, cfg)
    assert float(out.base_terrain.bits[2, 0]) == float(-current)
    assert float(out.terrain.energy_amt.sum()) == float(ws.terrain.energy_amt.sum())


def test_clean_edits_gating_uses_config_when_present() -> None:
    from evolutionary_neural_networks.dashboard.replays import Replays

    # MAP_SIZE from the parent meta config bounds cells at the API layer.
    with pytest.raises(ValueError, match="outside"):
        Replays._clean_edits([{"kind": "food", "cells": [[99, 0]], "amount": 1.0}], 0, {"MAP_SIZE": 32})
    # A gating key present and falsy gates; absent keys defer to the child (no rejection here).
    with pytest.raises(ValueError, match="FOOD_CUES"):
        Replays._clean_edits([{"kind": "poison", "cells": [[0, 0]]}], 0, {"MAP_SIZE": 32, "FOOD_CUES": False})
    assert Replays._clean_edits([{"kind": "poison", "cells": [[0, 0]]}], 0, {"MAP_SIZE": 32})[0]["kind"] == "poison"
    # No config at all: structural validation only, as before.
    assert Replays._clean_edits([{"kind": "food", "cells": [[99, 0]], "amount": 1.0}], 0)[0]["step"] == 0
