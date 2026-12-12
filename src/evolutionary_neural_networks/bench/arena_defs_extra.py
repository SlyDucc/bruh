"""Registers the remaining arena benchmarks and arena settings."""

from __future__ import annotations

from evolutionary_neural_networks.bench.arena_defs import BENCHMARK, BENCHMARKS

# ADR 0005 Step 5: 2-generation cultural transmission arena (`culture-v1`) and solo orphan control (`culture-v1-ctrl`).
# Two fixed-cue colours (+1 / -1) have random polarity per episode so newborns cannot know the edible colour innately.
# GROW_IMITATION wires visible neighbour actions (x_move, y_move, eat) and an evolved imitation term in M(t).
BENCHMARKS["culture-v1"] = {
    **BENCHMARKS["coop-v1"],
    "GROW_CROP_VISION": True,
    "GROW_IMITATION": True,
    "GROW_VIEW_AGENTS": 1,
    "FOOD_CUES": True,
    "FOOD_CUE_RANDOM": False,
    "FOOD_POISON_RATIO": 0.5,
    "ARENA_NUM_ALIVE": 2,
}
BENCHMARKS["culture-v1-ctrl"] = {**BENCHMARKS["culture-v1"], "ARENA_NUM_ALIVE": 1}

# Unseen specialized drop-in mid-life reversal worlds (rules invert at step 200 of 400):
# no fixed static weight matrix can solve both halves, providing a clean drop-in plasticity proof test.
BENCHMARKS["reversal-cue-v1"] = {
    **BENCHMARKS["cue-mild-v1"],
    "FOOD_CUE_FLIP_EVERY": 200.0,
    "START_NEAR_FOOD": 1,
}
BENCHMARKS["reversal-flip-v1"] = {
    **BENCHMARKS["flip-v1"],
    "MOTOR_FLIP_EVERY": 200.0,
    "START_NEAR_FOOD": 1,
}

# Cooperative provisioning & costly-reproduction arena (`provision-v1`):
# Bounded stomach (MAX_ENERGY=104 vs REPRODUCE_THRESHOLD=96, REPRODUCE_COST=76 -> parent drops to 20..28 energy),
# 1 per-agent storage slot (ALLOW_CARRY=True, CARRY_CAPACITY=32, CARRY_MOVE_COST=0.1), and peer-death shock
# (DEATH_PENALTY=8.0) on ephemeral patches. Controls: solo (`provision-v1-ctrl`) and no-carry (`provision-v1-nocarry`).
BENCHMARKS["provision-v1"] = {
    **BENCHMARKS["coop-v1"],
    "GROW_CROP_VISION": True,
    "GROW_VIEW_AGENTS": 1,
    "ARENA_NUM_ALIVE": 2,
    "MAX_ENERGY": 104.0,
    "REPRODUCE_THRESHOLD": 96.0,
    "REPRODUCE_COST": 76.0,
    "ALLOW_CARRY": True,
    "CARRY_CAPACITY": 32.0,
    "CARRY_MOVE_COST": 0.1,
    "DEATH_PENALTY": 8.0,
}
BENCHMARKS["provision-v1-ctrl"] = {**BENCHMARKS["provision-v1"], "ARENA_NUM_ALIVE": 1}
BENCHMARKS["provision-v1-nocarry"] = {**BENCHMARKS["provision-v1"], "ALLOW_CARRY": False}

# Information-asymmetry referential signaling arena (`signal-cue-v1`):
# Two clonal agents on a uniform cue-poison map (FOOD_POISON_RATIO=1.5, random +/-1 episode polarity).
# Slot 0 (scout) privately senses episode polarity (+1/-1); slot 1 (receiver) senses (0, 0) and spawns 4..7 cells away
# (outside VISION_RANGE=2 so visual copying is impossible at start, inside HEAR_RANGE=10 so vocal calls reach).
BENCHMARKS["signal-cue-v1"] = {
    "MAP_SIZE": 32,
    "FOOD_INITIAL_CELLS": 128,
    "FOOD_SPAWN_PER_STEP": 4,
    "FOOD_AMOUNT": 32.0,
    "FOOD_MAX_PER_CELL": 64.0,
    "FOOD_DECAY": 0.005,
    "FOOD_PATCHES": 0,
    "WATER_BODIES": 0,
    "START_NEAR_FOOD": 0,
    "FOOD_CUES": True,
    "FOOD_CUE_RANDOM": False,
    "FOOD_CUE_FLIP_EVERY": 0.0,
    "FOOD_POISON_RATIO": 1.5,
    "MOTOR_FLIP": False,
    "GROW_SOCIAL": True,
    "GROW_VIEW_AGENTS": 1,
    "GROW_MSG_CHANNELS": 2,
    "VISION_RANGE": 2,
    "GROW_CROP_VISION": True,
    "HEAR_RANGE": 10.0,
    "MESSAGE_COST": 0.02,
    "ASYM_CUE_POLARITY": True,
    "SPAWN_MIN_SEP": 4.0,
    "SPAWN_MAX_SEP": 7.0,
    "DEATH_PENALTY": 8.0,
    "ARENA_NUM_ALIVE": 2,
}
BENCHMARKS["signal-cue-v1-ctrl"] = {**BENCHMARKS["signal-cue-v1"], "ARENA_NUM_ALIVE": 1}

# Information-asymmetry predator scout arena (`scout-pred-v1`):
# Based on pred-v2 with near-blind peers (VISION_RANGE=1, 3x3) and one long-range scout in slot 0
# (SCOUT_VISION_RANGE=4, full 9x9) plus HEAR_RANGE=10 and DEATH_PENALTY=8.
BENCHMARKS["scout-pred-v1"] = {
    **BENCHMARKS["pred-v2"],
    "GROW_CROP_VISION": False,
    "VISION_RANGE": 1,
    "SCOUT_VISION_RANGE": 4,
    "HEAR_RANGE": 10.0,
    "DEATH_PENALTY": 8.0,
}
BENCHMARKS["scout-pred-v1-ctrl"] = {**BENCHMARKS["scout-pred-v1"], "ARENA_NUM_ALIVE": 1}

# `scout-pred-v2`: scout-pred-v1 with 1 predator instead of 3, so one threat at a time is worth reporting.
BENCHMARKS["scout-pred-v2"] = {**BENCHMARKS["scout-pred-v1"], "PREDATORS": 1, "NUM_BOTS": 1}
BENCHMARKS["scout-pred-v2-ctrl"] = {**BENCHMARKS["scout-pred-v2"], "ARENA_NUM_ALIVE": 1}

# `scout-pred-v2-wide`: scout-pred-v2 with more social inputs, not new wiring. Each agent reads all 3 groupmates
# (GROW_VIEW_AGENTS 3) and 4 message channels (GROW_MSG_CHANNELS 4) instead of 2 and 2.
BENCHMARKS["scout-pred-v2-wide"] = {**BENCHMARKS["scout-pred-v2"], "GROW_VIEW_AGENTS": 3, "GROW_MSG_CHANNELS": 4}
BENCHMARKS["scout-pred-v2-wide-ctrl"] = {**BENCHMARKS["scout-pred-v2-wide"], "ARENA_NUM_ALIVE": 1}

# Recruitment arena (`recruit-v1`): a call is worth more than in scout-pred-v2, with no change to the brains.
# - All food is in 1 rich patch that jumps every 100 steps on average (4 items per step, cells hold up to 128).
#   The patch makes more food than 4 agents can eat, so groupmates do not compete for it.
# - Peers see 1 cell around them (3 x 3) and the scout in slot 0 sees 4 (9 x 9), so the scout finds the patch first.
# - HEAR_RANGE 32 is longer than the largest wrapped distance on the 32-cell map (about 22.6 cells), so every
#   groupmate hears every call, fainter with distance. A call is the only information that reaches a far peer.
# - No predators. DEATH_PENALTY 8 makes a peer that starves cost the whole group.
# `recruit-v1-near` keeps the 10-cell hearing of the scout arenas, and `recruit-v1-ctrl` is the solo scout.
BENCHMARKS["recruit-v1"] = {
    "MAP_SIZE": 32,
    "FOOD_INITIAL_CELLS": 32,
    "FOOD_SPAWN_PER_STEP": 4,
    "FOOD_AMOUNT": 32.0,
    "FOOD_MAX_PER_CELL": 128.0,
    "FOOD_DECAY": 0.025,
    "FOOD_PATCHES": 1,
    "FOOD_PATCH_RADIUS": 1.5,
    "FOOD_PATCH_MOVE_EVERY": 100.0,
    "FOOD_PATCH_MIN_DISTANCE": 0.0,
    "WATER_BODIES": 0,
    "START_NEAR_FOOD": 0,
    "FOOD_CUES": False,
    "MOTOR_FLIP": False,
    "GROW_SOCIAL": True,
    "GROW_VIEW_AGENTS": 2,
    "GROW_MSG_CHANNELS": 2,
    "VISION_RANGE": 1,
    "SCOUT_VISION_RANGE": 4,
    "GROW_CROP_VISION": False,
    "HEAR_RANGE": 32.0,
    "MESSAGE_COST": 0.02,
    "DEATH_PENALTY": 8.0,
    "ARENA_NUM_ALIVE": 4,
}
BENCHMARKS["recruit-v1-near"] = {**BENCHMARKS["recruit-v1"], "HEAR_RANGE": 10.0}
BENCHMARKS["recruit-v1-ctrl"] = {**BENCHMARKS["recruit-v1"], "ARENA_NUM_ALIVE": 1}

ARENA = BENCHMARKS[BENCHMARK]
STEPS = 400
SEED_OFFSET = 1_000_000  # benchmark seeds stay away from the small seeds used for evolving worlds
# `forager` goes last so JAX's PRNG split gives earlier brains the exact same keys as before.
REFERENCE_BRAINS = ("random", "still", "greedy", "forager")
ARENA_ACTIONS = ("x_move", "y_move", "eat")
SOCIAL_ARENA_ACTIONS = (*ARENA_ACTIONS, "message_other", "self_message", "other_message")


def food_spawned(config: dict, steps: int) -> float:
    """Nominal edible food energy spawned in an arena over `steps` steps (including initial food).

    With FOOD_CUES, half of the spawned items are poison and excluded from the edible food budget.
    Agent-independent and reference-independent, so `food_share = food / food_spawned` stays in [0, 1].
    """
    items = float(config["FOOD_INITIAL_CELLS"]) + float(steps) * float(config["FOOD_SPAWN_PER_STEP"])
    edible = 0.5 * items if config.get("FOOD_CUES") else items
    return edible * float(config["FOOD_AMOUNT"])


def arena_config(source_config: dict, benchmark: str = BENCHMARK, *, num_alive: int | None = None) -> dict:
    """The source world's config with the arena map and food, room for the viewed agents, and no spawning.

    `num_alive` sets both the number of living agents in the arena and `ACT_SLOTS` on the fast path (patch 0004),
    so multi-agent arenas (`num_alive > 1`) never silently drop active slots. Defaults to the benchmark's
    `ARENA_NUM_ALIVE` (1 for all solo arenas).
    """
    if benchmark not in BENCHMARKS:
        raise ValueError(f"unknown benchmark {benchmark!r}; known: {sorted(BENCHMARKS)}")
    if "FOOD_AMOUNT" not in source_config:
        raise ValueError(f"{benchmark} needs agents from the food world")
    bench_spec = BENCHMARKS[benchmark]
    k_alive = int(bench_spec.get("ARENA_NUM_ALIVE", 1)) if num_alive is None else int(num_alive)
    if k_alive < 1:
        raise ValueError(f"num_alive must be at least 1, not {k_alive}")
    config = dict(source_config)
    config["FOOD_CUE_RANDOM"] = False
    config["START_NEAR_FOOD"] = 0
    config["PREDATORS"] = 0
    config["HIT_AGENTS"] = True
    config["HIT_MAX"] = 0.0
    config.update(bench_spec)
    config["ARENA_NUM_ALIVE"] = k_alive
    if int(config.get("PREDATORS", 0)) == 0:
        config["NUM_BOTS"] = 0
        config["AGENT_NUM_VIEW_BOTS"] = 0
        config["BOT_STEP_RATIO"] = 0
    if config.get("GROW_SOCIAL"):
        # Ensure at least GROW_VIEW_AGENTS neighbour slots exist even if source_config came from a tiny world.
        min_view = int(config.get("GROW_VIEW_AGENTS", 2))
        if int(config.get("AGENT_NUM_VIEW_AGENTS", 0)) < min_view:
            config["AGENT_NUM_VIEW_AGENTS"] = min_view
    config["NUM_AGENTS"] = config["AGENT_NUM_VIEW_AGENTS"] + k_alive
    config["MIN_AGENTS"] = 0  # no random agents appear when agents die
    # Fast path (patch 0004): requires <= ACT_SLOTS living agents, MIN_AGENTS == 0, and reproduce masked off.
    # Setting ACT_SLOTS = k_alive keeps the fast path exact for both solo (1) and cooperative (> 1) arenas.
    config["ACT_SLOTS"] = k_alive
    config["NO_BIRTHS"] = True
    return config
