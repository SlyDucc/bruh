"""Shared config and replay builders for the world-edit and branch test modules."""

import hashlib
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("world.world", reason="JaxLife is not importable; run scripts/link_jaxlife.sh")

from evolutionary_neural_networks.bench.arena import SEED_OFFSET, Arena  # noqa: E402
from evolutionary_neural_networks.bench.replay import ArenaReplay  # noqa: E402
from evolutionary_neural_networks.world.config import food_world_config  # noqa: E402


def _config():
    return food_world_config(num_agents=16, map_size=16, seed=0)


def _with_food(ws, x, y, amount):
    energy = ws.terrain.energy_amt.at[x, y].set(amount)
    return ws.replace(terrain=ws.terrain.replace(energy_amt=energy))


def _make_greedy_replay():
    """A clonal greedy ArenaReplay built the way bench.replay.arena_replay builds one (seed = SEED_OFFSET + s)."""
    steps = 40
    arena = Arena(_config(), ("greedy",), steps=steps, benchmark="food-v1")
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

    replay = ArenaReplay(
        config=config,
        world=world,
        brain_types=arena.names,
        benchmark="food-v1",
        steps=steps,
        group_mode="clonal",
        ranks_of=lambda seed: [0] * k,
        make_state=lambda seed: init(jax.random.PRNGKey(SEED_OFFSET + int(seed)), group),
        group_of=lambda seed: group,
    )
    return arena, replay


def _hash(recording) -> str:
    h = hashlib.sha256()
    for k in sorted(recording["arrays"]):
        h.update(k.encode())
        h.update(np.ascontiguousarray(recording["arrays"][k]).tobytes())
    return h.hexdigest()


def _agent_cells(ws, cfg):
    cells = set()
    for i in range(int(ws.agent_states.alive.shape[0])):
        if bool(ws.agent_states.alive[i]):
            cells.add(
                (
                    int(float(ws.agent_states.pos_x[i]) // cfg["CELL_SIZE"]) % cfg["MAP_SIZE"],
                    int(float(ws.agent_states.pos_y[i]) // cfg["CELL_SIZE"]) % cfg["MAP_SIZE"],
                )
            )
    return cells


def _free_cell(ws, cfg):
    taken = _agent_cells(ws, cfg)
    for x in range(cfg["MAP_SIZE"]):
        for y in range(cfg["MAP_SIZE"]):
            if (x, y) not in taken:
                return x, y
    raise AssertionError("no free cell")
