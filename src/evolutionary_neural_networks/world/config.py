"""Config dicts for JaxLife worlds, built the same way as vendor/jaxlife/src/main.py."""

from __future__ import annotations

# Defaults of the argparse options in vendor/jaxlife/src/main.py.
DEFAULTS = {
    "seed": 42,
    "num_agents": 128,
    "num_bots": 32,
    "cell_size": 8,
    "map_size": 128,
    "terrain_alpha": 0.005,
    "max_terrain_energy": 8,
    "hsize": 64,
    "brain": "lstm_brain",
    "terrain_init": "perlin",
    "eat_rate": 0.2,
    "terrain_mod_cost": 0.001,
    "mut_std": 0.01,
    "max_terrain_move_cost": 4,
    "max_terrain_push_cost": 4,
    "max_terrain_energy_gain": 1,
    "max_terrain_message_cost": 0.25,
    "max_terrain_reproduce_cost": 1,
    "weather_change_speed": 0.001,
    "perlin_res": 4,
    "hit_cost": 0.4,
    "hit_steal_fraction": 0.0,
    "hit_strength": 1.0,
    "max_reproduce_cost": 32.0,
}


def jaxlife_config(**overrides) -> dict:
    """Builds the JaxLife config dict the same way main.py does, from its option names (snake_case)."""
    unknown = set(overrides) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown JaxLife options: {sorted(unknown)}")
    a = {**DEFAULTS, **overrides}
    return {
        "NUM_AGENTS": a["num_agents"],
        "MIN_AGENTS": a["num_agents"] // 4,
        "MAP_SIZE": a["map_size"],
        "AGENT_NUM_VIEW_AGENTS": a["num_agents"] // 8,
        "AGENT_NUM_VIEW_BOTS": 2,
        "CELL_SIZE": a["cell_size"],
        "TERRAIN_VIEW_RANGE": 4,
        "ACTION_REP_SIZE": 11,
        "FLATTEN_GRID_OBS": True,
        "INITIAL_ENERGY": 32.0,
        "LIFE_COST": 0.25,
        "AGE_COST": 256.0,
        "MOVE_COST": 0.5,
        "MOVE_SPEED": 0.5,
        "PUSH_COST": 0.25,
        "PUSH_SPEED": 1.0,
        "EAT_COST": 0.1,
        "AGE_SPEED": 1.0,
        "MESSAGE_COST": 0.0,
        "MAX_REPRODUCE_COST": a["max_reproduce_cost"],
        "REPRODUCE_FACTOR": 2,
        "HIT_STEAL_FRACTION": a["hit_steal_fraction"],
        "HIT_STRENGTH": a["hit_strength"],
        "HIT_COST": a["hit_cost"],
        "HIT_DISTANCE_DECAY": 0.5,
        "MUTATION_STD": a["mut_std"],
        "HSIZE": a["hsize"],
        "ID_SIZE": 8,
        "EAT_RATE": a["eat_rate"],
        "IMG_SIZE_H": 512,
        "IMG_SIZE_W": 512,
        "FPS": 8,
        "AGENT_RADIUS": 4,
        "BOT_RADIUS": 8,
        "ACT_TERRAIN_ENERGY_GAIN": 0.1,
        "ACT_TERRAIN_MOVE_COST": 0.1,
        "ACT_TERRAIN_PUSH_COST": 0.1,
        "ACT_TERRAIN_MESSSAGE_COST": 0.1,  # sic, JaxLife's key
        "ACT_TERRAIN_REPRODUCE_COST": 0.1,
        "MAX_TERRAIN_ENERGY": a["max_terrain_energy"],
        "MAX_TERRAIN_MOVE_COST": a["max_terrain_move_cost"],
        "MAX_TERRAIN_PUSH_COST": a["max_terrain_push_cost"],
        "MAX_TERRAIN_ENERGY_GAIN": a["max_terrain_energy_gain"],
        "MAX_TERRAIN_MESSAGE_COST": a["max_terrain_message_cost"],
        "MAX_TERRAIN_REPRODUCE_COST": a["max_terrain_reproduce_cost"],
        "PERLIN_RES": a["perlin_res"],
        "WEATHER_CHANGE_SPEED": a["weather_change_speed"],
        "TERRAIN_ALPHA": a["terrain_alpha"],
        "TERRAIN_GAIN_SCALING": 1.5,
        "ONLY_RESET_WHEN_NO_AGENTS": True,
        "BRAIN": a["brain"],
        "TERRAIN_INIT": a["terrain_init"],
        "TERRAIN_MOD_COST": a["terrain_mod_cost"],
        "TERRAIN_PERIOD": 182.5,
        "INIT_RNG": a["seed"],
        "NUM_BOTS": a["num_bots"],
        "BOT_NUM_VIEW_AGENTS": 4,
        "BOT_NUM_VIEW_BOTS": 4,
        "BOT_BRAIN": "complex_program_brain",
        "BOT_INITIAL_ENERGY": 64.0,
        "MESSAGE_SIZE": 16,
        "BOT_MEMORY_SIZE": 16,
        "BOT_PROGRAM_SIZE": 16,
        "BOT_STEP_RATIO": 4,
        "IGNORE_AGENT_UPDATE": False,
        # The viewer takes its own snapshots; keeping every world state would only use memory.
        "RETURN_WORLD_STATE": False,
    }


# JaxLife settings that switch off everything except moving, eating, reproducing, and living costs.
# In the food world (MOVE_SPEED 2.0, see FOOD_ONLY_OVERRIDES) crossing one cell costs about 2 energy, so a
# 32-energy food item is worth many cells of travel. These defaults (for a 64 x 64 map) give food on 6% of
# cells at the start and 4 new items per step.
# Food also goes away: each step every cell loses FOOD_DECAY of its food, so food that nobody eats cannot
# collect without limit (at most about FOOD_SPAWN_PER_STEP x FOOD_AMOUNT / FOOD_DECAY on the map, 128,000
# energy for these defaults). Without decay, food collected while the population was small and fed a population
# boom, then a crash, often to extinction (ADR 0003, "Results with the new reproduction rules").
# With decay, 1 or 2 items per step spread the food too thin: agents starved and the population died out again
# and again. With 4 items, 0.1% decay, and REPRODUCTION_DEFAULTS, the population stays at about 30 to 40 of 64
# with no extinctions after the start, so an agent's share of the food still decides whether it breeds
# (2026-12-01 runs, ADR 0003).
FOOD_DEFAULTS = {
    "FOOD_INITIAL_CELLS": 256,  # cells with food at the start
    "FOOD_SPAWN_PER_STEP": 4,  # new food items each step
    "FOOD_AMOUNT": 32.0,  # energy in one food item
    "FOOD_MAX_PER_CELL": 64.0,  # a cell holds at most this much
    "FOOD_DECAY": 0.001,  # share of each cell's food that goes away each step
    # New worlds have moving food patches (configs without these keys, from older snapshots, have none).
    "FOOD_PATCHES": 8,  # 0: food at random cells; K > 0: new food near K patch centers (world/food.py)
    "FOOD_PATCH_RADIUS": 3.0,  # standard deviation of the distance from the center, in cells
    "FOOD_PATCH_MOVE_EVERY": 500.0,  # 0: patches stay; T > 0: each center jumps somewhere new every T steps on average
    "FOOD_PATCH_MIN_DISTANCE": 12.0,  # cells between any two centers, at the start and after each jump
    "WATER_BODIES": 0,  # lakes that agents cannot enter and where no food grows (world/food.py, world/setup.py)
    "WATER_RADIUS": 3.0,  # the mean radius of a lake, in cells
    "START_NEAR_FOOD": 0,  # 0: random start; D > 0: start on an empty land cell within 1..D cells of a food patch
    # Two-cue food vs poison (world/food.py, world/setup.py). Off by default so existing worlds act as before.
    "FOOD_CUES": False,  # True: two item types (+1 and -1 in Hebbian view); one is food, one is poison
    "FOOD_CUE_RANDOM": False,  # True: per-episode random item colours in [-1, -0.25] U [0.25, 1], >= 0.5 apart
    "FOOD_CUE_FLIP_EVERY": 0.0,  # 0: polarity stays for the whole run; T > 0: swaps every T steps
    "FOOD_POISON_RATIO": 1.0,  # energy lost per unit of poison eaten, as a multiple of eat_gain
    # Silent-delay memory cue (world/food.py, world/setup.py; G4 memory-v1). Off by default.
    "MEMORY_CUE": False,  # True: landmark shows MEMORY_CUE_STEPS steps, vanishes, rich patch after MEMORY_DELAY
    "MEMORY_DELAY": 30,  # silent steps between the landmark removal and the target patch (step 40 with the defaults)
    "MEMORY_CUE_STEPS": 10,  # steps 0..9: the landmark patch is visible; at step 10 it is removed completely
    "MEMORY_CUE_AMOUNT": 8.0,  # food energy in each landmark cell (the distractor landmark too, when it has poison)
    "MEMORY_TARGET_AMOUNT": 64.0,  # food energy in each target cell when the rich patch appears
    "MEMORY_DISTRACTOR_POISON": True,  # True (needs FOOD_CUES): opposite landmark is mild poison; False: empty
    # Alternating plenty and famine seasons (world/food.py; G4 cache-v1). Off by default.
    "SEASONS": False,  # True: every other SEASON_LENGTH block is famine (no spawns, SEASON_FAMINE_DECAY terrain decay)
    "SEASON_LENGTH": 100,  # steps in one plenty block and one famine block
    "SEASON_FAMINE_DECAY": 0.05,  # share of terrain food lost per famine step (carried food never decays)
    "FOOD_CONSERVATION_COUNTERS": False,  # True: base bits row 3 holds cumulative spawned and decayed totals
    # Sensorimotor movement-axis flip (world/food.py, world/setup.py). Off by default.
    "MOTOR_FLIP": False,  # True: per-episode random (sx, sy) in {-1, +1}^2 multiplied into movement
    "MOTOR_FLIP_EVERY": 0.0,  # 0: signs stay for the whole run; T > 0: negates both axes every T steps
    # Growing Hebbian network (brains/growing.py, ADR 0003 stages 2-4). Zero cost disables size energy cost.
    "GROW_HIDDEN_MAX": 64,  # fixed max hidden neuron slots for JAX vmap
    "GROW_INIT_CONNS": 8,  # active input->output connections at birth (minimal start, 0 hidden neurons)
    "GROW_COST_SYNAPSE": 0.0,  # energy cost per step per active synapse (0 disables)
    "GROW_COST_NEURON": 0.0,  # energy cost per step per active hidden neuron (0 disables)
    "GROW_COST_HORMONE": 0.0,  # energy cost per step per active hormone weight |w| > 0.05 (0 disables)
    "GROW_MUT_ADD_CONN": 0.25,  # probability per child of adding a random connection
    "GROW_MUT_DEL_CONN": 0.15,  # probability per child of deleting an active connection
    "GROW_MUT_ADD_NEURON": 0.08,  # probability per child of splitting a connection with a new hidden neuron
    "GROW_MUT_DEL_NEURON": 0.04,  # probability per child of deleting an active hidden neuron
    "GROW_HORMONES": 0,  # 0: scalar M(t) only; K > 0: K unlabeled evolved slow hormone channels (ADR 0006)
    "GROW_HORMONES_PHASIC": False,  # True with GROW_HORMONES > 0: expose phasic surprise (release - tonic) receptors
    "GROW_STDP": False,  # True: add evolved local differential Hebbian / STDP term F_i * (post_t - post_{t-1}) * pre_j
    "GROW_LIFETIME_RIGL": True,  # False: no synapse sprouting or pruning during life (about 2x faster arena steps)
    "GROW_SYNAPSE_LEVELS": 0,  # K > 0: weights are whole levels in [-K, K] times a per-neuron unit, changed at random
    "GROW_CANDIDATES": 32,  # list brains with lifetime growth: candidate connections scored at a time
    "GROW_SYNAPSE_SLOTS": 0,  # S > 0 with levels: keep up to S synapses in a list, not the full matrix (faster)
    "GROW_RETINA": False,  # True: 4-weight translation-invariant plastic retinal filter across all grid cells
    "GROW_PREDICTIVE": False,  # True: local predictive coding (P, Q loop alignment, homeostasis; ADR 0004)
    # ADR 0005 step 1: neighbour + message I/O and sensory ranges (all off by default so older runs stay identical).
    "GROW_SOCIAL": False,  # True: wire obs.agents neighbour/message inputs and JaxLife message outputs into growing
    "GROW_IMITATION": False,  # True with GROW_SOCIAL: add observed neighbour actions + evolved imitation term in M(t)
    "GROW_VIEW_AGENTS": 2,  # nearest neighbours read from obs.agents when GROW_SOCIAL is True
    "GROW_MSG_CHANNELS": 2,  # prefix of MESSAGE_SIZE channels read/written when GROW_SOCIAL is True
    "VISION_RANGE": 0,  # 0: full TERRAIN_VIEW_RANGE; R > 0: zero-mask grid outside Chebyshev radius R
    "SCOUT_VISION_RANGE": 0,  # >0: slot 0 uses this wider vision radius while other agents use VISION_RANGE
    "ASYM_CUE_POLARITY": False,  # True with FOOD_CUES: slot 0 senses episode polarity (+1/-1) while peers do not
    "SPAWN_MIN_SEP": 0.0,  # >0: minimum initial distance (cells) of slots 1..N-1 from slot 0
    "SPAWN_MAX_SEP": 0.0,  # >0: maximum initial distance (cells) of slots 1..N-1 from slot 0 (annulus)
    "GROW_CROP_VISION": False,  # True with VISION_RANGE > 0: crop GrowingBrain grid input to (2R+1)^2 active cells
    "HEAR_RANGE": 0.0,  # 0: unlimited JaxLife message range; R > 0: distance-decayed hearing/message cutoff in cells
    "DEATH_PENALTY": 0.0,  # >0: energy lost by every surviving agent per peer death (triggers negative M(t) shock)
    "MAX_ENERGY": 0.0,  # 0: uncapped stomach; >0: cap agent energy (e.g. 104 with REPRODUCE_COST 76 makes birth costly)
    "ALLOW_CARRY": False,  # True: 1 per-agent storage slot (type, amount, cue) with pickup/drop via push logit
    "CARRY_CAPACITY": 32.0,  # maximum food energy held in the storage slot (1 full food item)
    "CARRY_MOVE_COST": 0.1,  # extra movement energy cost per axis while carrying an item
    # ADR 0005 step 3: physical hit-based predators (all off by default when PREDATORS == 0).
    "PREDATORS": 0,  # number of physical predator bots (requires NUM_BOTS == PREDATORS, BOT_STEP_RATIO == 1)
    "PRED_SPEED": 1.4,  # predator movement speed in world units per step (0.7 * MOVE_SPEED)
    "PRED_SIGHT_RANGE": 10.0,  # predator prey-detection radius in cells
    "PRED_ATTACK_RANGE": 1.5,  # predator bite radius in cells
    "PRED_DAMAGE": 5.0,  # prey energy lost per predator bite step
    "PRED_INITIAL_ENERGY": 24.0,  # starting predator health (reduced physically by prey action.hit)
    "PRED_RETREAT_ENERGY": 8.0,  # predator flees away from prey when health drops below this threshold
    "PRED_REGEN": 1.0,  # passive stamina regen per step while active (so 1 prey struggles 1v1, 2+ prey win)
    "PRED_RESPAWN_STEPS": 120,  # steps a killed predator stays off-map before respawning
    "PRED_SPAWN_MIN_DIST": 8.0,  # minimum spawn distance in cells from living prey
    "HIT_AGENTS": True,  # False: a hit never damages an agent (it still damages bots)
    "HIT_MAX": 0.0,  # > 0: caps every brain's hit action at this value (0 = no cap, only hit >= 0 with bots)
    "PRED_BEHAVIOR": "hunt",  # "hunt": stalk and bite; "flee": prey that runs away, no bite; "static": tough food
    "PRED_CARCASS_FOOD": 0.0,  # physical food energy dropped on terrain when a predator dies (0 = off)
}

# A water cell has this terrain move_cost (land has 1), so every brain sees water in the move-cost field of its view.
WATER_MOVE_COST = 2.0


FOOD_ONLY_OVERRIDES = {
    # JaxLife moves 0.5 units per step for MOVE_COST 0.5 per axis: about 8 energy to cross one 8-unit cell, so
    # an agent starting with 32 energy starves before it reaches food 3 cells away. Four times the speed at
    # the same cost per step makes a cell cost about 2 energy, so foraging can pay.
    "MOVE_SPEED": 2.0,
    "NUM_BOTS": 0,
    "AGENT_NUM_VIEW_BOTS": 0,
    "BOT_STEP_RATIO": 0,  # JaxLife's bot update fails with zero bots, so it must not run
    "HIT_STRENGTH": 0.0,
    "HIT_COST": 0.0,
    "PUSH_SPEED": 0.0,
    "PUSH_COST": 0.0,
    "MESSAGE_COST": 0.0,
    "TERRAIN_MOD_COST": 0.0,
    "ACT_TERRAIN_ENERGY_GAIN": 0.0,
    "ACT_TERRAIN_MOVE_COST": 0.0,
    "ACT_TERRAIN_PUSH_COST": 0.0,
    "ACT_TERRAIN_MESSSAGE_COST": 0.0,  # sic, JaxLife's key
    "ACT_TERRAIN_REPRODUCE_COST": 0.0,
    # JaxLife's reproduction cost and threshold scale with the share of filled slots, so with few agents a
    # birth costs the parent less than the child's start energy: reproduction made energy. The food world
    # turns that off and uses REPRODUCTION_DEFAULTS instead (world/setup.py, reproduction_rules).
    "MAX_REPRODUCE_COST": 0.0,
}

# Reproduction in the food world: an agent can have a child only with at least REPRODUCE_THRESHOLD energy,
# and it then pays REPRODUCE_COST. The child starts with INITIAL_ENERGY (32), less than the cost, so every
# birth removes energy from the world; only agents that gather much food can reproduce.
REPRODUCTION_DEFAULTS = {
    "REPRODUCE_THRESHOLD": 96.0,
    "REPRODUCE_COST": 48.0,
    # After an extinction: "evolved" adds children of the longest-lived dead agents, "random" adds new random
    # agents (JaxLife's way, which loses the evolved genomes). Configs without this key (older snapshots) use
    # "random" (world/setup.py).
    "RESEED": "evolved",
    "RESEED_PARENTS": 4,  # with "evolved": the longest-lived dead agents that the refilled agents descend from
}


def food_world_config(food: dict | None = None, **overrides) -> dict:
    """Config for the food-only world: JaxLife defaults, then FOOD_ONLY_OVERRIDES, then the food settings.

    `overrides` are JaxLife option names (as in jaxlife_config); `food` holds FOOD_* keys for RandomFood and
    the keys of REPRODUCTION_DEFAULTS.
    """

    config = jaxlife_config(**{"num_bots": 0, **overrides})
    config.update(FOOD_ONLY_OVERRIDES)
    config.update(FOOD_DEFAULTS)
    config.update(REPRODUCTION_DEFAULTS)
    config.update(food or {})
    return config
