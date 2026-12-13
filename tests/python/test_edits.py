"""Direct world-edit tests for food, agents, and edit validation on a built world."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("world.world", reason="JaxLife is not importable; run scripts/link_jaxlife.sh")

from edits_helpers import _config, _with_food

from evolutionary_neural_networks.bench.edits import apply_edit, validate_edit  # noqa: E402
from evolutionary_neural_networks.world.config import WATER_MOVE_COST  # noqa: E402
from evolutionary_neural_networks.world.setup import build_world  # noqa: E402


@pytest.fixture(scope="module")
def world_and_state():
    world = build_world(_config(), food=True, shares={"mlp": 0.5, "greedy": 0.5})
    return world, world.initialize(jax.random.PRNGKey(0))


def test_food_edit_clamps_and_never_goes_negative(world_and_state) -> None:
    _, ws = world_and_state
    cfg = _config()
    ws = _with_food(ws, 2, 3, 60.0)
    out = apply_edit(ws, {"kind": "food", "cells": [[2, 3]], "amount": 100.0}, cfg)
    assert float(out.terrain.energy_amt[2, 3]) == cfg["FOOD_MAX_PER_CELL"] == 64.0
    out = apply_edit(ws, {"kind": "food", "cells": [[2, 3]], "amount": -1000.0}, cfg)
    assert float(out.terrain.energy_amt[2, 3]) == 0.0
    assert float(ws.terrain.energy_amt[2, 3]) == 60.0  # the input state is untouched (pure)


def test_erase_clears_food_and_cue(world_and_state) -> None:
    _, ws = world_and_state
    ws = _with_food(ws, 1, 1, 20.0).replace(
        terrain=ws.terrain.replace(energy_gain=ws.terrain.energy_gain.at[1, 1].set(2.0))
    )
    out = apply_edit(ws, {"kind": "erase", "cells": [[1, 1]]}, _config())
    assert float(out.terrain.energy_amt[1, 1]) == 0.0 and float(out.terrain.energy_gain[1, 1]) == 0.0


def test_no_food_on_water_and_no_agent_on_water(world_and_state) -> None:
    _, ws = world_and_state
    terrain = ws.terrain.replace(move_cost=ws.terrain.move_cost.at[3, 3].set(WATER_MOVE_COST))
    ws = ws.replace(terrain=terrain)
    out = apply_edit(ws, {"kind": "food", "cells": [[3, 3]], "amount": 50.0}, _config())
    assert float(out.terrain.energy_amt[3, 3]) == 0.0
    with pytest.raises(ValueError, match="water"):
        apply_edit(ws, {"kind": "agent_move", "agent": 0, "cell": [3, 3]}, _config())
    with pytest.raises(ValueError, match="water"):
        apply_edit(ws, {"kind": "agent_add", "rank": 0, "cell": [3, 3], "genome": {}}, _config())


def test_agent_move_delete_and_energy(world_and_state) -> None:
    _, ws = world_and_state
    cfg = _config()
    cell = cfg["CELL_SIZE"]
    out = apply_edit(ws, {"kind": "agent_move", "agent": 1, "cell": [2, 5]}, cfg)
    assert float(out.agent_states.pos_x[1]) == 2.5 * cell and float(out.agent_states.pos_y[1]) == 5.5 * cell
    out = apply_edit(out, {"kind": "agent_energy", "agent": 1, "energy": -4.0}, cfg)
    assert float(out.agent_states.energy[1]) == 0.0 and not bool(out.agent_states.alive[1])
    out = apply_edit(ws, {"kind": "agent_delete", "agent": 2}, cfg)
    assert not bool(out.agent_states.alive[2]) and float(out.agent_states.energy[2]) == 0.0
    with pytest.raises(ValueError, match="does not exist"):
        apply_edit(ws, {"kind": "agent_move", "agent": 999, "cell": [0, 0]}, cfg)


def test_agent_add_fills_a_dead_slot_with_the_given_genome(world_and_state) -> None:
    _, ws = world_and_state
    cfg = _config()
    genome = jax.tree.map(lambda x: x[0], ws.agent_states.genome_params)
    dead = apply_edit(ws, {"kind": "agent_delete", "agent": 5}, cfg)
    out = apply_edit(dead, {"kind": "agent_add", "rank": 3, "slot": 5, "cell": [4, 4], "genome": genome}, cfg)
    assert bool(out.agent_states.alive[5]) and float(out.agent_states.energy[5]) == cfg["INITIAL_ENERGY"]
    assert float(out.agent_states.pos_x[5]) == 4.5 * cfg["CELL_SIZE"]
    moved = jax.tree.map(lambda x: np.asarray(x[5]), out.agent_states.genome_params)
    genome_np = jax.tree.map(lambda x: np.asarray(x), genome)
    for a, b in zip(jax.tree.leaves(moved), jax.tree.leaves(genome_np), strict=True):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError, match="genome"):
        apply_edit(dead, {"kind": "agent_add", "rank": 3, "cell": [4, 4]}, cfg)


def test_unknown_and_malformed_edits_raise(world_and_state) -> None:
    _, ws = world_and_state
    cfg = _config()
    with pytest.raises(ValueError, match="unknown edit kind"):
        apply_edit(ws, {"kind": "teleport"}, cfg)
    with pytest.raises(ValueError, match="unknown edit kind"):
        validate_edit({"kind": "teleport"})
    with pytest.raises(ValueError, match="outside"):
        apply_edit(ws, {"kind": "food", "cells": [[99, 0]], "amount": 1.0}, cfg)
    with pytest.raises(ValueError, match="amount"):
        validate_edit({"kind": "food", "cells": [[0, 0]]})
    with pytest.raises(ValueError, match="messages"):
        validate_edit({"kind": "ablation", "messages": "loud"})
    out = apply_edit(ws, {"kind": "ablation", "step": 1, "messages": "zero"}, cfg)
    assert float(out.terrain.energy_amt.sum()) == float(ws.terrain.energy_amt.sum())  # a flag, not a mutation


def test_erase_honors_target_food_poison_both(world_and_state) -> None:
    _, ws = world_and_state
    ws = _with_food(ws, 1, 1, 20.0)
    ws = ws.replace(terrain=ws.terrain.replace(energy_gain=ws.terrain.energy_gain.at[1, 1].set(2.0)))
    cfg = _config()
    out = apply_edit(ws, {"kind": "erase", "cells": [[1, 1]], "target": "food"}, cfg)
    assert float(out.terrain.energy_amt[1, 1]) == 0.0 and float(out.terrain.energy_gain[1, 1]) == 2.0
    out = apply_edit(ws, {"kind": "erase", "cells": [[1, 1]], "target": "poison"}, cfg)
    assert float(out.terrain.energy_amt[1, 1]) == 20.0 and float(out.terrain.energy_gain[1, 1]) == 0.0
    out = apply_edit(ws, {"kind": "erase", "cells": [[1, 1]], "target": "both"}, cfg)
    assert float(out.terrain.energy_amt[1, 1]) == 0.0 and float(out.terrain.energy_gain[1, 1]) == 0.0
    with pytest.raises(ValueError, match="target"):
        validate_edit({"kind": "erase", "cells": [[1, 1]], "target": "everything"})


def test_validate_rejects_non_numeric_or_bool_amount_and_energy() -> None:
    bad = [
        {"kind": "food", "cells": [[0, 0]], "amount": "5"},
        {"kind": "food", "cells": [[0, 0]], "amount": True},
        {"kind": "food", "cells": [[0, 0], [1, 1]], "amounts": [1.0, None]},
        {"kind": "food", "cells": [[0, 0]], "amounts": [False]},
        {"kind": "agent_energy", "agent": 0, "energy": "5"},
        {"kind": "agent_energy", "agent": 0, "energy": False},
        {"kind": "agent_add", "rank": 0, "cell": [0, 0], "energy": "x"},
    ]
    for edit in bad:
        with pytest.raises(ValueError, match="number"):
            validate_edit(edit)
    validate_edit({"kind": "food", "cells": [[0, 0]], "amount": 2.5})  # plain numbers still pass
