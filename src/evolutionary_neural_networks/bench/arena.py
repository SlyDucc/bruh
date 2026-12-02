"""The arena benchmarks (food-v1, patch-v1/v2, water-v1/v2, cue-v1, flip-v1): one agent alone, no births.

Each arena is a JaxLife food world with only the agent under test alive. The agent can move and eat but not
reproduce; nothing new is born. The arena keeps the observation shape of the world the agent evolved in
(same AGENT_NUM_VIEW_AGENTS, bots, and view range), so its genome fits. Food layout, food spawns, and the
start position depend only on the seed, so every brain meets the same conditions on the same seed.

All arenas in a batch run in parallel: vmap over arenas, scan over steps.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.world.setup import build_world

BENCHMARK = "food-v1"  # the default benchmark
# The arena of each benchmark: map and food settings over the source world's config. Change a benchmark's settings
# only together with its name.
BENCHMARKS = {
    # The food density and value that the food world had when food-v1 was made (4 new items per 4,096 cells per
    # step), on a 32 x 32 map, with no food decay, at random cells.
    "food-v1": {
        "MAP_SIZE": 32,
        "FOOD_INITIAL_CELLS": 64,
        "FOOD_SPAWN_PER_STEP": 1,
        "FOOD_AMOUNT": 32.0,
        "FOOD_MAX_PER_CELL": 64.0,
        "FOOD_DECAY": 0.0,
        "FOOD_PATCHES": 0,
        "WATER_BODIES": 0,
        "FOOD_CUES": False,
        "MOTOR_FLIP": False,
    },
    # The same food value and spawn rate, but in 2 patches that each jump to a new place every 100 steps on
    # average (about 4 jumps for each patch in a 400-step arena). Food left behind goes away at 1% per step. An
    # agent must find a patch, stay at it, and find it again after it moves: a world that changes during a life.
    "patch-v1": {
        "MAP_SIZE": 32,
        "FOOD_INITIAL_CELLS": 32,
        "FOOD_SPAWN_PER_STEP": 1,
        "FOOD_AMOUNT": 32.0,
        "FOOD_MAX_PER_CELL": 64.0,
        "FOOD_DECAY": 0.01,
        "FOOD_PATCHES": 2,
        "FOOD_PATCH_RADIUS": 1.5,
        "FOOD_PATCH_MOVE_EVERY": 100.0,
        "FOOD_PATCH_MIN_DISTANCE": 0.0,
        "WATER_BODIES": 0,
        "FOOD_CUES": False,
        "MOTOR_FLIP": False,
    },
    # patch-v1 with 3 lakes of mean radius 3 cells (about 10% to 15% of the map) that agents cannot enter. An agent
    # must go around water to reach a patch.
    "water-v1": {
        "MAP_SIZE": 32,
        "FOOD_INITIAL_CELLS": 32,
        "FOOD_SPAWN_PER_STEP": 1,
        "FOOD_AMOUNT": 32.0,
        "FOOD_MAX_PER_CELL": 64.0,
        "FOOD_DECAY": 0.01,
        "FOOD_PATCHES": 2,
        "FOOD_PATCH_RADIUS": 1.5,
        "FOOD_PATCH_MOVE_EVERY": 100.0,
        "WATER_BODIES": 3,
        "WATER_RADIUS": 3.0,
        "FOOD_PATCH_MIN_DISTANCE": 0.0,
        "FOOD_CUES": False,
        "MOTOR_FLIP": False,
    },
    # patch-v1 and water-v1 with the two patch centers always at least 10 cells apart (a 32 x 32 map wraps, so
    # the farthest two cells can be is about 22). The two patches never overlap, at the start or after a jump.
    "patch-v2": {
        "MAP_SIZE": 32,
        "FOOD_INITIAL_CELLS": 32,
        "FOOD_SPAWN_PER_STEP": 1,
        "FOOD_AMOUNT": 32.0,
        "FOOD_MAX_PER_CELL": 64.0,
        "FOOD_DECAY": 0.01,
        "FOOD_PATCHES": 2,
        "FOOD_PATCH_RADIUS": 1.5,
        "FOOD_PATCH_MOVE_EVERY": 100.0,
        "FOOD_PATCH_MIN_DISTANCE": 10.0,
        "WATER_BODIES": 0,
        "FOOD_CUES": False,
        "MOTOR_FLIP": False,
    },
    "water-v2": {
        "MAP_SIZE": 32,
        "FOOD_INITIAL_CELLS": 32,
        "FOOD_SPAWN_PER_STEP": 1,
        "FOOD_AMOUNT": 32.0,
        "FOOD_MAX_PER_CELL": 64.0,
        "FOOD_DECAY": 0.01,
        "FOOD_PATCHES": 2,
        "FOOD_PATCH_RADIUS": 1.5,
        "FOOD_PATCH_MOVE_EVERY": 100.0,
        "FOOD_PATCH_MIN_DISTANCE": 10.0,
        "WATER_BODIES": 3,
        "WATER_RADIUS": 3.0,
        "FOOD_CUES": False,
        "MOTOR_FLIP": False,
    },
    # Winnable patch/water arenas: same layout and moving patches as v2, but the agent starts on an empty land cell
    # within 1..3 cells of a rich patch cluster so every seed has visible food at step 0 (0% unwinnable spawns,
    # still = 0, and moving patches still require search and lake navigation).
    "patch-v3": {
        "MAP_SIZE": 32,
        "FOOD_INITIAL_CELLS": 32,
        "FOOD_SPAWN_PER_STEP": 1,
        "FOOD_AMOUNT": 32.0,
        "FOOD_MAX_PER_CELL": 64.0,
        "FOOD_DECAY": 0.01,
        "FOOD_PATCHES": 2,
        "FOOD_PATCH_RADIUS": 1.5,
        "FOOD_PATCH_MOVE_EVERY": 100.0,
        "FOOD_PATCH_MIN_DISTANCE": 10.0,
        "WATER_BODIES": 0,
        "START_NEAR_FOOD": 3,
        "FOOD_CUES": False,
        "MOTOR_FLIP": False,
    },
    "water-v3": {
        "MAP_SIZE": 32,
        "FOOD_INITIAL_CELLS": 32,
        "FOOD_SPAWN_PER_STEP": 1,
        "FOOD_AMOUNT": 32.0,
        "FOOD_MAX_PER_CELL": 64.0,
        "FOOD_DECAY": 0.01,
        "FOOD_PATCHES": 2,
        "FOOD_PATCH_RADIUS": 1.5,
        "FOOD_PATCH_MOVE_EVERY": 100.0,
        "FOOD_PATCH_MIN_DISTANCE": 10.0,
        "WATER_BODIES": 3,
        "WATER_RADIUS": 3.0,
        "START_NEAR_FOOD": 3,
        "FOOD_CUES": False,
        "MOTOR_FLIP": False,
    },
    # Two-cue food-vs-poison reversal arena: equal Type A (+food in Hebbian view) and Type B (-food) items; one
    # is food (+32) and the other is poison (-1x eat_gain), chosen 50/50 per seed and swapped at step 200.
    "cue-v1": {
        "MAP_SIZE": 32,
        "FOOD_INITIAL_CELLS": 128,
        "FOOD_SPAWN_PER_STEP": 2,
        "FOOD_AMOUNT": 32.0,
        "FOOD_MAX_PER_CELL": 64.0,
        "FOOD_DECAY": 0.0,
        "FOOD_PATCHES": 0,
        "WATER_BODIES": 0,
        "FOOD_CUES": True,
        "FOOD_CUE_RANDOM": False,
        "FOOD_CUE_FLIP_EVERY": 200.0,
        "FOOD_POISON_RATIO": 1.0,
        "MOTOR_FLIP": False,
    },
    # food-v1 with random per-episode movement-axis signs (sx, sy in {-1, +1}^2) that negate at step 200.
    "flip-v1": {
        "MAP_SIZE": 32,
        "FOOD_INITIAL_CELLS": 64,
        "FOOD_SPAWN_PER_STEP": 1,
        "FOOD_AMOUNT": 32.0,
        "FOOD_MAX_PER_CELL": 64.0,
        "FOOD_DECAY": 0.0,
        "FOOD_PATCHES": 0,
        "WATER_BODIES": 0,
        "FOOD_CUES": False,
        "MOTOR_FLIP": True,
        "MOTOR_FLIP_EVERY": 200.0,
    },
}


def _on_a_64_map(name: str) -> dict:
    """The 32 x 32 arena `name` on a 64 x 64 map with the same food density: 4 times the initial food, the spawns,
    the patches, and the lakes. Patch centers stay at least 12 cells apart (the open world's default), and every
    rule key is set, so nothing comes in from the source world.
    """
    small = BENCHMARKS[name]
    big = {
        "FOOD_PATCH_MIN_DISTANCE": 0.0,
        "FOOD_CUES": False,
        "FOOD_CUE_RANDOM": False,
        "MOTOR_FLIP": False,
        **small,
        "MAP_SIZE": 64,
    }
    for key in ("FOOD_INITIAL_CELLS", "FOOD_SPAWN_PER_STEP", "FOOD_PATCHES", "WATER_BODIES"):
        big[key] = small.get(key, 0) * 4
    if big["FOOD_PATCHES"]:
        big["FOOD_PATCH_MIN_DISTANCE"] = 12.0
    return big


# The same tests on a 64 x 64 map (the open world's size). On 32 x 32, the map wraps after 4 views across, so an
# agent soon meets its own path again, and a patch that jumps often lands near the old place.
for _small, _big in (("food-v1", "food-64"), ("patch-v2", "patch-64"), ("water-v2", "water-64"),
                     ("patch-v3", "patch-64-v2"), ("water-v3", "water-64-v2"),
                     ("cue-v1", "cue-64"), ("flip-v1", "flip-64")):  # fmt: skip
    BENCHMARKS[_big] = _on_a_64_map(_small)

# cue-v1 with mild poison: a poison bite costs a quarter of the energy it shows (FOOD_POISON_RATIO 0.25), not all of
# it. A mistake does not kill, so evolution can see small gains while agents learn which cue is safe (a curriculum
# step before cue-v1).
BENCHMARKS["cue-mild-v1"] = {**BENCHMARKS["cue-v1"], "FOOD_POISON_RATIO": 0.25}
BENCHMARKS["cue-mild-64"] = _on_a_64_map("cue-mild-v1")

# Random-appearance cue arena: each life draws two random colours in [-1, -0.25] U [0.25, 1] at least 0.5 apart
# (away from 0 so colour * amount never hides food in the 83-input Hebbian view); one is food and one is mild
# poison (FOOD_POISON_RATIO 0.25), chosen 50/50 per life with no mid-life swap.
BENCHMARKS["cue-rand-v1"] = {
    **BENCHMARKS["cue-mild-v1"],
    "FOOD_CUE_RANDOM": True,
    "FOOD_CUE_FLIP_EVERY": 0.0,
}
BENCHMARKS["cue-rand-64"] = _on_a_64_map("cue-rand-v1")

ARENA = BENCHMARKS[BENCHMARK]
STEPS = 400
SEED_OFFSET = 1_000_000  # benchmark seeds stay away from the small seeds used for evolving worlds
# `forager` goes last so JAX's PRNG split gives earlier brains the exact same keys as before.
REFERENCE_BRAINS = ("random", "still", "greedy", "forager")
ARENA_ACTIONS = ("x_move", "y_move", "eat")


def food_spawned(config: dict, steps: int) -> float:
    """Nominal edible food energy spawned in an arena over `steps` steps (including initial food).

    With FOOD_CUES, half of the spawned items are poison and excluded from the edible food budget.
    Agent-independent and reference-independent, so `food_share = food / food_spawned` stays in [0, 1].
    """
    items = float(config["FOOD_INITIAL_CELLS"]) + float(steps) * float(config["FOOD_SPAWN_PER_STEP"])
    edible = 0.5 * items if config.get("FOOD_CUES") else items
    return edible * float(config["FOOD_AMOUNT"])


def arena_config(source_config: dict, benchmark: str = BENCHMARK) -> dict:
    """The source world's config with the arena map and food, room for the viewed agents, and no spawning."""
    if benchmark not in BENCHMARKS:
        raise ValueError(f"unknown benchmark {benchmark!r}; known: {sorted(BENCHMARKS)}")
    if "FOOD_AMOUNT" not in source_config:
        raise ValueError(f"{benchmark} needs agents from the food world")
    config = dict(source_config)
    config["FOOD_CUE_RANDOM"] = False
    config["START_NEAR_FOOD"] = 0
    config.update(BENCHMARKS[benchmark])
    config["NUM_AGENTS"] = config["AGENT_NUM_VIEW_AGENTS"] + 1  # one agent under test + empty viewed slots
    config["MIN_AGENTS"] = 0  # no random agents appear when the agent dies
    # Fast path (patch 0004): requires <= 1 living agent, MIN_AGENTS == 0, and reproduce masked off (ARENA_ACTIONS).
    # Note: metrics["actions/*"] omits dead slots (unused here), and NO_BIRTHS keeps dead slots in fixed order
    # instead of reversing each step (only affects MLP/LSTM obs.agents if two dead slots are equidistant).
    config["ACT_SLOTS"] = 1
    config["NO_BIRTHS"] = True
    return config


@dataclasses.dataclass
class ArenaResult:
    """Per-arena results, each an array over arenas."""

    food: np.ndarray  # total food eaten
    steps_alive: np.ndarray
    food_first_half: np.ndarray
    food_second_half: np.ndarray
    final_energy: np.ndarray


class Arena:
    def __init__(
        self, source_config: dict, source_types: tuple[str, ...], steps: int = STEPS, benchmark: str = BENCHMARK
    ):
        self.benchmark = benchmark
        self.config = arena_config(source_config, benchmark)
        self.steps = steps
        self.names = tuple(source_types) + tuple(r for r in REFERENCE_BRAINS if r not in source_types)
        self.world = build_world(
            self.config, food=True, shares=dict.fromkeys(self.names, 1.0), allowed_actions=ARENA_ACTIONS
        )
        self.net = self.world.agent.network
        self._run = jax.jit(jax.vmap(self._run_one))

    def template(self, rng) -> dict:
        """A complete genome with freshly initialized parameters for every brain type."""
        from world.structs import AgentObservation  # JaxLife

        carry = self.net.initialize_carry(rng, (self.config["HSIZE"],))
        return self.net.init(rng, carry, AgentObservation.dummy_obs(self.config))

    def genome(self, brain: str, template: dict, params: dict | None = None) -> dict:
        """A genome of type `brain`: the template's parameters, with `params` ({type: params}) swapped in."""
        merged = {**template["params"], **(params or {})}
        return {"type": jnp.int32(self.names.index(brain)), "params": merged}

    def _run_one(self, genome, key):
        ws = self.world.initialize(key)
        a = ws.agent_states
        n = a.alive.shape[0]
        alive = jnp.arange(n) == 0
        a = a.replace(
            alive=alive,
            energy=jnp.where(alive, self.config["INITIAL_ENERGY"], 0.0),
            genome_params=jax.tree.map(lambda x: jnp.broadcast_to(x, (n, *jnp.shape(x))), genome),
        )
        ws = ws.replace(agent_states=a, t=jnp.int32(ws.t))

        def body(ws, _):
            ws, metrics = self.world.step(ws, None)
            s = ws.agent_states
            return ws, (metrics["eat_gain"].sum(), s.alive.any(), (s.energy * s.alive).sum())

        _, (food, alive_t, energy_t) = jax.lax.scan(body, ws, None, self.steps)
        half = self.steps // 2
        return food.sum(), alive_t.sum(), food[:half].sum(), food[half:].sum(), energy_t[-1]

    def run(self, genomes: list[dict], seeds: list[int], batch: int = 64) -> ArenaResult:
        """Runs every genome on every seed; results are ordered genome-major (all seeds of genome 0 first)."""
        jobs = [(g, s) for g in range(len(genomes)) for s in seeds]
        outs = []
        for start in range(0, len(jobs), batch):
            part = jobs[start : start + batch]
            padded = part + [part[-1]] * (batch - len(part))  # one compiled shape for every batch
            g_batch = jax.tree.map(lambda *xs: jnp.stack(xs), *(genomes[g] for g, _ in padded))
            keys = jnp.stack([jax.random.PRNGKey(SEED_OFFSET + s) for _, s in padded])
            res = jax.device_get(self._run(g_batch, keys))
            outs.append([np.asarray(r)[: len(part)] for r in res])
        cols = [np.concatenate([o[i] for o in outs]).astype(np.float64) for i in range(5)]
        return ArenaResult(*cols)
