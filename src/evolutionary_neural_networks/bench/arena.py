"""The arena benchmarks (food-v1, patch-v1/v2, water-v1/v2, cue-v1, flip-v1): one agent alone, no births.

Each arena is a JaxLife food world with only the agent under test alive. The agent can move and eat but not
reproduce; nothing new is born. The arena keeps the observation shape of the world the agent evolved in
(same AGENT_NUM_VIEW_AGENTS, bots, and view range), so its genome fits. Food layout, food spawns, and the
start position depend only on the seed, so every brain meets the same conditions on the same seed.

All arenas in a batch run in parallel: vmap over arenas, scan over steps.
"""

from evolutionary_neural_networks.bench.arena_defs import _GROUP_HUNT, _SCARCE_HUNT, BENCHMARK, BENCHMARKS, _on_a_64_map
from evolutionary_neural_networks.bench.arena_defs_extra import (
    ARENA,
    ARENA_ACTIONS,
    REFERENCE_BRAINS,
    SEED_OFFSET,
    SOCIAL_ARENA_ACTIONS,
    STEPS,
    arena_config,
    food_spawned,
)
from evolutionary_neural_networks.bench.arena_eval import Arena, ArenaResult, GroupArenaResult, TwoGenArenaResult

__all__ = [
    "ARENA",
    "ARENA_ACTIONS",
    "BENCHMARK",
    "BENCHMARKS",
    "REFERENCE_BRAINS",
    "SEED_OFFSET",
    "SOCIAL_ARENA_ACTIONS",
    "STEPS",
    "Arena",
    "ArenaResult",
    "GroupArenaResult",
    "TwoGenArenaResult",
    "_GROUP_HUNT",
    "_SCARCE_HUNT",
    "_on_a_64_map",
    "arena_config",
    "food_spawned",
]
