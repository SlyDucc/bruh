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

from evolutionary_neural_networks.brains.actions import food_world_actions
from evolutionary_neural_networks.world.setup import build_world, fast_food_arena_step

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

# ADR 0005 Step 2: cooperative clonal arena (`coop-v1`, 4 clones) and matched-input solo control (`coop-v1-ctrl`).
# Limited vision (r_vis=2, 5x5 inside 9x9), longer-range sound calls (r_hear=10), small message cost, and ephemeral
# super-patches (deep 128-energy cells with 2.5% decay and jumps every 90 steps so a single agent cannot drain a
# patch before it decays). Both share identical 97-input / 9-output GrowingBrain shapes for the social-brain test.
BENCHMARKS["coop-v1"] = {
    "MAP_SIZE": 32,
    "FOOD_INITIAL_CELLS": 64,
    "FOOD_SPAWN_PER_STEP": 3,
    "FOOD_AMOUNT": 32.0,
    "FOOD_MAX_PER_CELL": 128.0,
    "FOOD_DECAY": 0.025,
    "FOOD_PATCHES": 2,
    "FOOD_PATCH_RADIUS": 1.8,
    "FOOD_PATCH_MOVE_EVERY": 90.0,
    "FOOD_PATCH_MIN_DISTANCE": 10.0,
    "WATER_BODIES": 0,
    "START_NEAR_FOOD": 1,
    "FOOD_CUES": False,
    "MOTOR_FLIP": False,
    "GROW_SOCIAL": True,
    "GROW_VIEW_AGENTS": 2,
    "GROW_MSG_CHANNELS": 2,
    "VISION_RANGE": 2,
    "HEAR_RANGE": 10.0,
    "MESSAGE_COST": 0.02,
    "ARENA_NUM_ALIVE": 4,
}
BENCHMARKS["coop-v1-ctrl"] = {**BENCHMARKS["coop-v1"], "ARENA_NUM_ALIVE": 1}

# ADR 0005 Step 3: cooperative predator-defense arena (`pred-v1`, 4 agents, 2 physical hit-based predators) and
# matched-input solo control (`pred-v1-ctrl`, 1 agent, identical 101-in / 10-out brain and predators).
# No magic neighbor-count flee rules: prey physically damage predators via `action.hit`; 1 prey struggles 1-on-1
# against `PRED_DAMAGE` + `PRED_REGEN`, while 2+ prey hitting together drive off or kill the predator for 120 steps.
BENCHMARKS["pred-v1"] = {
    **BENCHMARKS["coop-v1"],
    "GROW_CROP_VISION": True,
    "PREDATORS": 3,
    "NUM_BOTS": 3,
    "AGENT_NUM_VIEW_BOTS": 1,
    "BOT_STEP_RATIO": 1,
    "HIT_STRENGTH": 8.0,
    "HIT_COST": 0.2,
    "HIT_DISTANCE_DECAY": 0.08,
    "HIT_STEAL_FRACTION": 0.0,
    "PRED_SPEED": 1.6,
    "PRED_SIGHT_RANGE": 12.0,
    "PRED_ATTACK_RANGE": 1.5,
    "PRED_DAMAGE": 6.0,
    "PRED_INITIAL_ENERGY": 24.0,
    "PRED_RETREAT_ENERGY": 8.0,
    "PRED_REGEN": 1.0,
    "PRED_RESPAWN_STEPS": 120,
    "PRED_SPAWN_MIN_DIST": 8.0,
}
BENCHMARKS["pred-v1-ctrl"] = {**BENCHMARKS["pred-v1"], "ARENA_NUM_ALIVE": 1}

# Stag Hunt predator arena (`pred-v2`): higher HIT_COST eliminates Stage B's constant melee-aura spam,
# higher predator HP/regen makes 1v1 solo kills physically impossible, and killing a predator drops a
# physical 256-energy food carcass onto the grid that 2+ hunters split.
BENCHMARKS["pred-v2"] = {
    **BENCHMARKS["pred-v1"],
    "FOOD_SPAWN_PER_STEP": 2,
    "HIT_STRENGTH": 7.0,
    "HIT_COST": 1.5,
    "HIT_DISTANCE_DECAY": 0.08,
    "HIT_STEAL_FRACTION": 0.0,
    "PRED_SPEED": 1.6,
    "PRED_DAMAGE": 7.0,
    "PRED_INITIAL_ENERGY": 44.0,
    "PRED_RETREAT_ENERGY": 8.0,
    "PRED_REGEN": 4.0,
    "PRED_RESPAWN_STEPS": 100,
    "PRED_CARCASS_FOOD": 256.0,
}
BENCHMARKS["pred-v2-ctrl"] = {**BENCHMARKS["pred-v2"], "ARENA_NUM_ALIVE": 1}

# Group-hunt arenas (ADR 0011). Bots never bite (`PRED_BEHAVIOR` "flee" or "static"), and `HIT_AGENTS` False makes a
# hit harmless to agents, so an agent pays only HIT_COST (1.5 energy a step at full hit; `HIT_MAX` 1.0 caps the hit).
# Hit damage to a bot is `hit * HIT_STRENGTH * exp(-(d + 0.1) * HIT_DISTANCE_DECAY)` with `d` in world units
# (pixels, 8 per cell; `agent_diffs` and `bot_diffs` are pixel norms) and `hit` 1.0 at full strength. For
# HIT_STRENGTH 7 and decay 0.08, an agent on top of the bot (d = 0) deals 7 * exp(-0.008) = 6.94 per step, one cell
# away (d = 8) 7 * exp(-0.648) = 3.66. Each step has this order: the hits subtract the summed damage D, then the bot
# dies if its health is 0, and only a living bot regains PRED_REGEN (up to its full health). So 1 agent deals at most
# 6.94 and 2 agents 13.89, and the net loss per step is D - regen until the health is below D.
# hunt-v1: regen 14 >= 13.89, so 1 or 2 agents never kill a prey. 3 agents deal 20.83. Health 34 -> 13.2 -> +14 =
# 27.2 -> 6.3 -> +14 = 20.3 -> 0: the prey dies at step 3. The hits cost 3 * 3 * 1.5 = 13.5 energy for 256 food.
# nut-v1: regen 7 >= 6.94, so 1 agent never cracks a nut. 2 agents deal 13.89 (net 6.89 per step), and health 100
# falls by 6.89 a step to 10.4 after 13 steps, so the nut cracks at step 14. The hits cost 2 * 14 * 1.5 = 42 energy
# in all (21 for each agent) for 256 food.
# Base food is the pred-v2 food (2 items per step, 2 patches), so the group food is a gain on top of it. The carcass
# lands on a plus of 5 cells (64 in the middle, 48 on each side) and each cell is capped at FOOD_MAX_PER_CELL (128),
# so the excess is lost where a cell already holds more than 64 (or 80 at a side).
_GROUP_HUNT = {
    **BENCHMARKS["pred-v2"],
    "SPAWN_MIN_SEP": 1.0,  # the group starts together (cells), so it can find a bot together
    "SPAWN_MAX_SEP": 3.0,
    "VISION_RANGE": 4,  # bots show only inside this radius, so a wider view helps agents find them
    "PRED_SIGHT_RANGE": 10.0,
    "PRED_CARCASS_FOOD": 256.0,
    "PRED_RESPAWN_STEPS": 100,
    "HIT_AGENTS": False,  # a hit never hurts an agent: allies that hit one bot together must not hurt each other
    "HIT_MAX": 1.0,  # no brain can hit harder than 1.0, so an LSTM cannot crack a nut alone with a big logit
}
BENCHMARKS["hunt-v1"] = {
    **_GROUP_HUNT,
    "PRED_BEHAVIOR": "flee",
    "PRED_SIGHT_RANGE": 3.0,  # prey notices agents inside 24 px, less than the 36 px at which agents see it
    "PREDATORS": 6,
    "NUM_BOTS": 6,
    "PRED_SPEED": 1.0,
    "PRED_INITIAL_ENERGY": 34.0,
    "PRED_REGEN": 14.0,
}
BENCHMARKS["hunt-v1-ctrl"] = {**BENCHMARKS["hunt-v1"], "ARENA_NUM_ALIVE": 1}
BENCHMARKS["nut-v1"] = {
    **_GROUP_HUNT,
    "PRED_BEHAVIOR": "static",
    "PREDATORS": 12,
    "NUM_BOTS": 12,
    "PRED_SPEED": 0.0,
    "PRED_INITIAL_ENERGY": 100.0,
    "PRED_REGEN": 7.0,
}
BENCHMARKS["nut-v1-ctrl"] = {**BENCHMARKS["nut-v1"], "ARENA_NUM_ALIVE": 1}

# v2 (ADR 0011 gate, 2026-12-10): the v1 gate failed because base food was plentiful, so a carcass was a small part
# of the group food (kill episodes ate 1.33x in hunt-v1 and 1.05x in nut-v1). v2 halves the base food, removes the
# patches, and raises the carcass to 384 (96 in the middle, 72 on each side, under the 160 cap, so none is lost).
# nut-v2 health 60: 2 agents net 6.89 a step, so 60 -> 4.9 after 8 steps and the nut cracks at step 9
# (2 * 9 * 1.5 = 27 hit energy in all). 1 agent still never cracks it (regen 7 >= 6.94).
_SCARCE_HUNT = {
    "FOOD_SPAWN_PER_STEP": 1,
    "FOOD_PATCHES": 0,
    "FOOD_INITIAL_CELLS": 32,
    "FOOD_DECAY": 0.01,
    "FOOD_MAX_PER_CELL": 160.0,
    "PRED_CARCASS_FOOD": 384.0,
}
BENCHMARKS["hunt-v2"] = {**BENCHMARKS["hunt-v1"], **_SCARCE_HUNT}
BENCHMARKS["hunt-v2-ctrl"] = {**BENCHMARKS["hunt-v2"], "ARENA_NUM_ALIVE": 1}
BENCHMARKS["nut-v2"] = {**BENCHMARKS["nut-v1"], **_SCARCE_HUNT, "PRED_INITIAL_ENERGY": 60.0}
BENCHMARKS["nut-v2-pair"] = {**BENCHMARKS["nut-v2"], "ARENA_NUM_ALIVE": 2}
BENCHMARKS["nut-v2-ctrl"] = {**BENCHMARKS["nut-v2"], "ARENA_NUM_ALIVE": 1}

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


@dataclasses.dataclass
class GroupArenaResult:
    """Per-agent results for multi-agent arenas (`num_alive >= 1`), shape `(groups * seeds, num_alive)`."""

    food: np.ndarray  # food eaten per agent slot 0..num_alive-1
    steps_alive: np.ndarray
    final_energy: np.ndarray


@dataclasses.dataclass
class TwoGenArenaResult:
    """2-generation cultural transmission results (ADR 0005 Step 5): demonstrator + naive newborn learner."""

    learner_food: np.ndarray  # (pairs * seeds,) total learner food in phase 2
    learner_steps_alive: np.ndarray  # (pairs * seeds,)
    demo_food: np.ndarray  # (pairs * seeds,) demonstrator food in phase 2
    demo_steps_alive: np.ndarray  # (pairs * seeds,)
    learner_food_t: np.ndarray  # (pairs * seeds, learn_steps) per-step learner food
    learner_alive_t: np.ndarray  # (pairs * seeds, learn_steps) per-step learner alive mask
    learner_poison_t: np.ndarray  # (pairs * seeds, learn_steps) per-step learner poison bite indicator (0 or 1)


@dataclasses.dataclass
class ArenaResult:
    """Per-arena results, each an array over arenas."""

    food: np.ndarray  # total food eaten
    steps_alive: np.ndarray
    food_first_half: np.ndarray
    food_second_half: np.ndarray
    final_energy: np.ndarray


def _plastic_delta_single(brain_name: str, brain_obj, genome: dict, final_carry: dict):
    """Mean `|w_final - w_init|` over one agent's synaptic weights (0 without in-life weight change).

    `w_init` is the weight the genome starts the life with: the clipped starting weights for `hebbian`
    (recurrent weights start at 0) and for float `growing`, or `level0 * unit` for level and synapse-list
    `growing` brains. `w_final` is the same matrix in the carry after the last step. Only synaptic weights
    count; traces, hormones, retina, and predictive-coding state are not part of the descriptor. In-life
    plasticity stays on: this only reads the weights before and after the rollout.
    """
    if brain_name == "hebbian":
        from evolutionary_neural_networks.brains.hebbian import W_MAX

        total = jnp.asarray(0.0, jnp.float32)
        count = 0
        for key, init_key in (("w1", "w1_0"), ("w2", "w2_0")):
            diff = jnp.abs(final_carry[key].astype(jnp.float32) - jnp.clip(genome[init_key], -W_MAX, W_MAX))
            total = total + diff.sum()
            count += int(diff.size)
        diff = jnp.abs(final_carry["wr"].astype(jnp.float32))
        return (total + diff.sum()) / max(count + int(diff.size), 1)
    if brain_name == "growing":
        if getattr(brain_obj, "slots", 0):
            syn = genome.get("syn") or brain_obj.synapse_list(genome)
            unit = brain_obj._unit(genome)
            if getattr(brain_obj, "list_rigl", False):
                dst_f, on_f = final_carry["syn_dst"], final_carry["syn_on"]
            else:
                dst_f, on_f = syn["dst"], syn["on"]
            w_init = syn["level0"].astype(jnp.float32) * unit[syn["dst"]] * syn["on"]
            w_final = final_carry["syn_level"].astype(jnp.float32) * unit[dst_f] * on_f
            return jnp.mean(jnp.abs(w_final - w_init))
        mask = (genome["conn_mask"] > 0.5).astype(jnp.float32)
        if getattr(brain_obj, "levels", 0):
            unit = brain_obj._unit(genome)[:, None]
            w_init = brain_obj.genome_levels(genome, mask) * unit
            final_mask = final_carry["conn_mask"].astype(jnp.float32) if "conn_mask" in final_carry else mask
            w_final = final_carry["level"].astype(jnp.float32) * unit * final_mask
            return jnp.mean(jnp.abs(w_final - w_init))
        from evolutionary_neural_networks.brains.growing import W_MAX

        w_init = jnp.clip(genome["w0"], -W_MAX, W_MAX) * mask
        return jnp.mean(jnp.abs(final_carry["w"].astype(jnp.float32) - w_init))
    return jnp.asarray(0.0, jnp.float32)


class Arena:
    def __init__(
        self,
        source_config: dict,
        source_types: tuple[str, ...],
        steps: int = STEPS,
        benchmark: str = BENCHMARK,
        *,
        num_alive: int | None = None,
    ):
        self.benchmark = benchmark
        self.config = (
            arena_config(source_config, benchmark)
            if num_alive is None
            else arena_config(source_config, benchmark, num_alive=num_alive)
        )
        self.num_alive = int(self.config["ARENA_NUM_ALIVE"])
        self.steps = steps
        self.names = tuple(source_types) + tuple(r for r in REFERENCE_BRAINS if r not in source_types)
        # Compact dead agent padding slots only when every brain ignores extra obs.agents slots
        # (LSTM and MLP flatten obs.agents into their input layer, so their weights depend on AGENT_NUM_VIEW_AGENTS).
        # Keep at least num_alive - 1 view slots so broadcasts/hits still reach every living neighbour identically.
        if set(self.names) <= {"growing", "hebbian", "greedy", "forager", "hunter", "still", "random"}:
            min_view = max(
                int(self.config.get("GROW_VIEW_AGENTS", 2)) if self.config.get("GROW_SOCIAL") else 1,
                self.num_alive - 1,
            )
            if int(self.config["AGENT_NUM_VIEW_AGENTS"]) > min_view:
                self.config["AGENT_NUM_VIEW_AGENTS"] = min_view
                self.config["NUM_AGENTS"] = min_view + self.num_alive
        actions = food_world_actions(self.config, allow_reproduce=False)
        self.world = build_world(self.config, food=True, shares=dict.fromkeys(self.names, 1.0), allowed_actions=actions)
        self.net = self.world.agent.network
        can_fast = (
            bool(self.config.get("NO_BIRTHS", False))
            and float(self.config.get("PUSH_SPEED", 0.0)) == 0.0
            and float(self.config.get("ACT_TERRAIN_ENERGY_GAIN", 0.0)) == 0.0
            and float(self.config.get("ACT_TERRAIN_MOVE_COST", 0.0)) == 0.0
        )
        grow_idx = self.names.index("growing") if "growing" in self.names else None
        self._step_fast = fast_food_arena_step(self.world, self.config, grow_idx) if can_fast else None
        self._run = jax.jit(jax.vmap(self._run_one))
        self._run_grp = jax.jit(jax.vmap(self._run_group))

    def template(self, rng) -> dict:
        """A complete genome with freshly initialized parameters for every brain type."""
        from world.structs import AgentObservation  # JaxLife

        carry = self.net.initialize_carry(rng, (self.config["HSIZE"],))
        return self.net.init(rng, carry, AgentObservation.dummy_obs(self.config))

    def genome(self, brain: str, template: dict, params: dict | None = None) -> dict:
        """A genome of type `brain`: the template's parameters, with `params` ({type: params}) swapped in."""
        merged = {**template["params"], **(params or {})}
        return {"type": jnp.int32(self.names.index(brain)), "params": merged}

    def _prepare(self, genome: dict) -> dict:
        """The run form of one genome: each brain with a `prepare` step builds it once, before the steps."""
        params = dict(genome["params"])
        for name, brain in self.net.brains.items():
            if name in params and hasattr(brain, "prepare"):
                params[name] = brain.prepare(params[name])
        return {**genome, "params": params}

    def _run_one(self, genome, key):
        ws = self.world.initialize(key)
        a = ws.agent_states
        n = a.alive.shape[0]
        alive = jnp.arange(n) == 0
        use_fast = self._step_fast is not None and bool(self.config.get("NO_BIRTHS", False))
        if use_fast:
            k = self.num_alive
            active_genomes = jax.tree.map(lambda x: jnp.broadcast_to(x, (k, *jnp.shape(x))), self._prepare(genome))
            a = a.replace(alive=alive, energy=jnp.where(alive, self.config["INITIAL_ENERGY"], 0.0), genome_params=None)
            ws = ws.replace(agent_states=a, t=jnp.int32(ws.t))

            def body(ws, _):
                ws, eat_k = self._step_fast(ws, active_genomes)
                s = ws.agent_states
                return ws, (eat_k[0], s.alive[0], jnp.where(s.alive[0], s.energy[0], 0.0))

            _, (food, alive_t, energy_t) = jax.lax.scan(body, ws, None, self.steps)
            half = self.steps // 2
            return food.sum(), alive_t.sum(), food[:half].sum(), food[half:].sum(), energy_t[-1]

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

    def _run_group(self, group_genomes, key):
        """Runs `self.num_alive` living agents together (`group_genomes` has leading axis `num_alive`)."""
        ws = self.world.initialize(key)
        a = ws.agent_states
        n = a.alive.shape[0]
        k = self.num_alive
        alive = jnp.arange(n) < k
        no_births = bool(self.config.get("NO_BIRTHS", False))
        if self._step_fast is not None and no_births:
            # Fast path: keep read-only group_genomes out of the scan carry and skip full-world diffs.
            group_genomes = jax.vmap(self._prepare)(group_genomes)
            a = a.replace(alive=alive, energy=jnp.where(alive, self.config["INITIAL_ENERGY"], 0.0), genome_params=None)
            ws = ws.replace(agent_states=a, t=jnp.int32(ws.t))

            def body(ws, _):
                ws, eat_k = self._step_fast(ws, group_genomes)
                s = ws.agent_states
                return ws, (eat_k, s.alive[:k].astype(jnp.float32), s.energy[:k] * s.alive[:k])

            _, (food, alive_t, energy_t) = jax.lax.scan(body, ws, None, self.steps)
            return food.sum(axis=0), alive_t.sum(axis=0), energy_t[-1]

        # Place the k group genomes in slots 0..k-1 and pad remaining dead slots with slot 0's shape/values.
        idx = jnp.minimum(jnp.arange(n), k - 1)
        gp = jax.tree.map(lambda x: x[idx], group_genomes)
        a = a.replace(
            alive=alive,
            energy=jnp.where(alive, self.config["INITIAL_ENERGY"], 0.0),
            genome_params=gp,
        )
        ws = ws.replace(agent_states=a, t=jnp.int32(ws.t))
        init_ids = ws.agent_states.id[:k, :-3]

        def body(ws, _):
            if no_births:
                ws, metrics = self.world.step(ws, None)
                s = ws.agent_states
                return ws, (metrics["eat_gain"][:k], s.alive[:k].astype(jnp.float32), s.energy[:k] * s.alive[:k])
            # Slow path (NO_BIRTHS=False) sorts and reverses agent slots each step; track via immutable id[:-3].
            pre_idx = jnp.argmax(jnp.all(ws.agent_states.id[:, None, :-3] == init_ids[None, :, :], axis=-1), axis=0)
            ws, metrics = self.world.step(ws, None)
            s = ws.agent_states
            post_idx = jnp.argmax(jnp.all(s.id[:, None, :-3] == init_ids[None, :, :], axis=-1), axis=0)
            return ws, (
                metrics["eat_gain"][pre_idx],
                s.alive[post_idx].astype(jnp.float32),
                s.energy[post_idx] * s.alive[post_idx],
            )

        _, (food, alive_t, energy_t) = jax.lax.scan(body, ws, None, self.steps)
        return food.sum(axis=0), alive_t.sum(axis=0), energy_t[-1]

    def descriptors_one(self, genome, key, brain_name: str):
        """One solo rollout trace for the behavior archive: slot 0 positions, actions, and plastic delta.

        Returns `(pos_x, pos_y, actions, plast_delta)`: positions include the start position (length
        `steps + 1`), actions are the per-step `last_action` rows (length `steps`), and `plast_delta` is
        the mean absolute synaptic weight change over the life. This runs the same rollout as `_run_one`
        with in-life plasticity on; it only stacks extra traces.
        """
        ws = self.world.initialize(key)
        a = ws.agent_states
        n = a.alive.shape[0]
        alive = jnp.arange(n) == 0
        brain_obj = self.net.brains[brain_name]
        if self._step_fast is not None and bool(self.config.get("NO_BIRTHS", False)):
            k = self.num_alive
            active_genomes = jax.tree.map(lambda x: jnp.broadcast_to(x, (k, *jnp.shape(x))), self._prepare(genome))
            a = a.replace(
                alive=alive,
                energy=jnp.where(alive, self.config["INITIAL_ENERGY"], 0.0),
                genome_params=None,
            )
            ws = ws.replace(agent_states=a, t=jnp.int32(ws.t))
            x0, y0 = ws.agent_states.pos_x[0], ws.agent_states.pos_y[0]

            def body(ws, _):
                ws, _eat = self._step_fast(ws, active_genomes)
                s = ws.agent_states
                return ws, (s.pos_x[0], s.pos_y[0], s.last_action[0])

            ws, (px, py, act) = jax.lax.scan(body, ws, None, self.steps)
        else:
            a = a.replace(
                alive=alive,
                energy=jnp.where(alive, self.config["INITIAL_ENERGY"], 0.0),
                genome_params=jax.tree.map(lambda x: jnp.broadcast_to(x, (n, *jnp.shape(x))), genome),
            )
            ws = ws.replace(agent_states=a, t=jnp.int32(ws.t))
            x0, y0 = ws.agent_states.pos_x[0], ws.agent_states.pos_y[0]

            def body(ws, _):
                ws, _metrics = self.world.step(ws, None)
                s = ws.agent_states
                return ws, (s.pos_x[0], s.pos_y[0], s.last_action[0])

            ws, (px, py, act) = jax.lax.scan(body, ws, None, self.steps)
        final = jax.tree.map(lambda x: x[0], ws.agent_states.hidden_state_params[brain_name])
        plast = _plastic_delta_single(brain_name, brain_obj, genome["params"][brain_name], final)
        return jnp.concatenate([x0[None], px]), jnp.concatenate([y0[None], py]), act, plast

    def descriptors_group(self, group_genomes, key, brain_name: str):
        """One group rollout trace for the behavior archive: per-agent positions, actions, plastic deltas.

        Returns `(pos_x, pos_y, actions, plast_delta)` with shapes `(steps + 1, k)`, `(steps + 1, k)`,
        `(steps, k, 12)`, and `(k,)`. Positions include the start positions. Needs a no-births arena so
        agent slots stay fixed for the whole rollout (every benchmark here sets `NO_BIRTHS`).
        """
        if not bool(self.config.get("NO_BIRTHS", False)):
            raise ValueError("behavior descriptors need a no-births arena (agent slots stay fixed)")
        ws = self.world.initialize(key)
        a = ws.agent_states
        n = a.alive.shape[0]
        k = self.num_alive
        alive = jnp.arange(n) < k
        brain_obj = self.net.brains[brain_name]
        if self._step_fast is not None:
            group = jax.vmap(self._prepare)(group_genomes)
            a = a.replace(
                alive=alive,
                energy=jnp.where(alive, self.config["INITIAL_ENERGY"], 0.0),
                genome_params=None,
            )
            ws = ws.replace(agent_states=a, t=jnp.int32(ws.t))
            x0, y0 = ws.agent_states.pos_x[:k], ws.agent_states.pos_y[:k]

            def body(ws, _):
                ws, _eat = self._step_fast(ws, group)
                s = ws.agent_states
                return ws, (s.pos_x[:k], s.pos_y[:k], s.last_action[:k])

            ws, (px, py, act) = jax.lax.scan(body, ws, None, self.steps)
            genome_for_plast = group
        else:
            idx = jnp.minimum(jnp.arange(n), k - 1)
            gp = jax.tree.map(lambda x: x[idx], group_genomes)
            a = a.replace(
                alive=alive,
                energy=jnp.where(alive, self.config["INITIAL_ENERGY"], 0.0),
                genome_params=gp,
            )
            ws = ws.replace(agent_states=a, t=jnp.int32(ws.t))
            x0, y0 = ws.agent_states.pos_x[:k], ws.agent_states.pos_y[:k]

            def body(ws, _):
                ws, _metrics = self.world.step(ws, None)
                s = ws.agent_states
                return ws, (s.pos_x[:k], s.pos_y[:k], s.last_action[:k])

            ws, (px, py, act) = jax.lax.scan(body, ws, None, self.steps)
            genome_for_plast = group_genomes
        final = jax.tree.map(lambda x: x[:k], ws.agent_states.hidden_state_params[brain_name])
        plast = jax.vmap(lambda g, c: _plastic_delta_single(brain_name, brain_obj, g, c))(
            genome_for_plast["params"][brain_name], final
        )
        return jnp.concatenate([x0[None], px]), jnp.concatenate([y0[None], py]), act, plast

    def run_group(self, groups: list[list[dict]], seeds: list[int], batch: int = 64) -> GroupArenaResult:
        """Runs each group of `num_alive` genomes on every seed; ordered group-major, shape `(G * S, num_alive)`."""
        for grp in groups:
            if len(grp) != self.num_alive:
                raise ValueError(f"each group must have {self.num_alive} genomes, got {len(grp)}")
        stacked = [jax.tree.map(lambda *xs: jnp.stack(xs), *grp) for grp in groups]
        jobs = [(g, s) for g in range(len(stacked)) for s in seeds]
        outs = []
        for start in range(0, len(jobs), batch):
            part = jobs[start : start + batch]
            padded = part + [part[-1]] * (batch - len(part))
            g_batch = jax.tree.map(lambda *xs: jnp.stack(xs), *(stacked[g] for g, _ in padded))
            keys = jnp.stack([jax.random.PRNGKey(SEED_OFFSET + s) for _, s in padded])
            res = jax.device_get(self._run_grp(g_batch, keys))
            outs.append([np.asarray(r)[: len(part)] for r in res])
        cols = [np.concatenate([o[i] for o in outs], axis=0).astype(np.float64) for i in range(3)]
        return GroupArenaResult(*cols)

    def run_two_gen(
        self,
        pairs: list[tuple[dict, dict]],
        seeds: list[int],
        *,
        demo_steps: int = 200,
        learn_steps: int = 400,
        solo_orphan: bool = False,
        batch: int = 64,
    ) -> TwoGenArenaResult:
        """ADR 0005 Step 5 2-generation episode: demonstrator runs `demo_steps`, then naive learner is born fresh.

        Zero Lamarckian weight copying: slot 1's hidden state (`carry`) is freshly initialized at birth via
        `net.initialize_carry`, placed 1 cell from the living demonstrator (or kept dead in phase 1 if
        `solo_orphan=True`, so solo orphan and cross-fostered learners see identical food/polarity states).
        """
        if self.num_alive < 2:
            raise ValueError(f"run_two_gen requires num_alive >= 2, got {self.num_alive}")
        if self._step_fast is None:
            raise ValueError("run_two_gen requires a NO_BIRTHS fast-step food arena")
        cell = float(self.config["CELL_SIZE"])
        world_size = float(self.config["MAP_SIZE"]) * cell
        hsize = int(self.config["HSIZE"])
        init_e = float(self.config["INITIAL_ENERGY"])

        def _one_two_gen(pair_genomes, key):
            pair_genomes = jax.vmap(self._prepare)(pair_genomes)
            k_init, k_born = jax.random.split(key)
            ws = self.world.initialize(k_init)
            a = ws.agent_states
            n = a.alive.shape[0]
            # Phase 1: only slot 0 (demonstrator) lives when not solo_orphan; slot 1 stays unborn (dead).
            alive1 = (jnp.arange(n) == 0) if not solo_orphan else jnp.zeros((n,), dtype=bool)
            a1 = a.replace(alive=alive1, energy=jnp.where(alive1, init_e, 0.0), genome_params=None)
            ws = ws.replace(agent_states=a1, t=jnp.int32(ws.t))

            def step_p1(ws, _):
                ws, _ = self._step_fast(ws, pair_genomes)
                return ws, None

            ws, _ = jax.lax.scan(step_p1, ws, None, demo_steps)

            # Phase 2 birth: spawn slot 1 with brand-new carry (NO weight copying) 1 cell from demonstrator.
            s = ws.agent_states
            fresh_carry = self.net.initialize_carry(k_born, (hsize,))
            hidden2 = jax.tree.map(lambda full, c: full.at[1].set(c), s.hidden_state_params, fresh_carry)
            demo_alive = s.alive[0]
            lx = jnp.where(demo_alive, (s.pos_x[0] + cell) % world_size, s.pos_x[1])
            ly = jnp.where(demo_alive, s.pos_y[0], s.pos_y[1])
            a2 = s.replace(
                alive=s.alive.at[1].set(True),
                energy=s.energy.at[1].set(init_e),
                age=s.age.at[1].set(0.0),
                pos_x=s.pos_x.at[1].set(lx),
                pos_y=s.pos_y.at[1].set(ly),
                hidden_state_params=hidden2,
            )
            ws = ws.replace(agent_states=a2)

            def step_p2(ws, _):
                e_prev = ws.agent_states.energy[1]
                al_prev = ws.agent_states.alive[1]
                ws, eat_k = self._step_fast(ws, pair_genomes)
                st = ws.agent_states
                poison = (al_prev & (eat_k[1] <= 0.0) & ((e_prev - st.energy[1]) > 3.0)).astype(jnp.float32)
                return ws, (
                    eat_k[1],
                    st.alive[1].astype(jnp.float32),
                    eat_k[0],
                    st.alive[0].astype(jnp.float32),
                    poison,
                )

            _, (l_eat, l_al, d_eat, d_al, l_poi) = jax.lax.scan(step_p2, ws, None, learn_steps)
            return l_eat.sum(), l_al.sum(), d_eat.sum(), d_al.sum(), l_eat, l_al, l_poi

        run_fn = jax.jit(jax.vmap(_one_two_gen))
        k = self.num_alive
        stacked = []
        for demo_g, learn_g in pairs:
            grp = [demo_g, learn_g] + [learn_g] * (k - 2)
            stacked.append(jax.tree.map(lambda *xs: jnp.stack(xs), *grp))
        jobs = [(g, s) for g in range(len(stacked)) for s in seeds]
        outs = []
        for start in range(0, len(jobs), batch):
            part = jobs[start : start + batch]
            padded = part + [part[-1]] * (batch - len(part))
            g_batch = jax.tree.map(lambda *xs: jnp.stack(xs), *(stacked[g] for g, _ in padded))
            keys = jnp.stack([jax.random.PRNGKey(SEED_OFFSET + s) for _, s in padded])
            res = jax.device_get(run_fn(g_batch, keys))
            outs.append([np.asarray(r)[: len(part)] for r in res])
        cols = [np.concatenate([o[i] for o in outs], axis=0).astype(np.float64) for i in range(7)]
        return TwoGenArenaResult(*cols)
