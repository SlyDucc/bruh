"""Defines the core arena benchmark registry entries."""

from __future__ import annotations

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
