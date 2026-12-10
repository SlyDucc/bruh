"""G1 oracle-vs-mute gate: does privileged information or messaging pay in an arena?

Usage:
    PYTHONPATH=src python experiments/oracle_gate.py --bench recruit-v1 --seeds 32
    PYTHONPATH=src python experiments/oracle_gate.py --bench taste-v1 --seed-list 0,1 --steps 60

`--seeds N` is a count (seeds 0..N-1), as in `experiments/hunt_reference.py`; `--seed-list` takes an
explicit range ("0..31"), comma list, or single seed.

Arms (same seeds for every arm):
- `oracle-god`: every agent runs the `oracle` reference policy with the fact from step 0 (patch position
  for `recruit-v1`, cue polarity for `taste-v1`, nearest prey for `nut-*`/`hunt-*`). This is an upper
  bound: the fact is stronger than any message could be (ADR 0010 defines the oracle as what a perfect
  message would give), so it is printed for reference and never gates the verdict.
- `oracle-causal`: the same facts, unlocked only when a living agent could have learned them, and only
  for receivers inside `HEAR_RANGE` of such an agent (mail 078): polarity after a living agent's first
  bite (food or poison), patch position after a living agent sees the patch in its own vision (recomputed
  each step, so it resets when the patch jumps), the prey fact only for bots a living agent sees in its own
  vision (mail 085; the god arm keeps every live bot), and causal == god for memory/cache.
- `forager-mute`: reactive `ForagerBrain` agents with `MUTE_MESSAGES` on (received messages read 0, shapes unchanged).
- `forager-reactive`: reactive `ForagerBrain` agents with messages on (the baseline).

For `nut-*`/`hunt-*` benches the arms are instead: coordinated (oracle-informed hunter group), uncoordinated
(`forager` group, which never hunts, as in `experiments/hunt_reference.py`), and solo (1 `hunter` agent).
The script prints food and kills per arm. Communication arenas pass at oracle-causal >= 1.5x mute; solo
cognitive arenas at >= 1.8x reactive; nut/hunt pass when solo kills == 0 and the causal coordinated arm
gets kills while uncoordinated gets none (or at most 2/3 of them). Small seed counts print the same lines;
nothing here is a pass claim about the full 32-seed gate.

Each arm builds its jitted `lax.scan` episode once and reuses it for every seed (the seed key is the
argument; mail 085): the privileged facts are computed from the world state inside the traced step, written
to the policy object for that step, and cleared after it (mail 075). The other arms use the same slow
stepping in a jitted scan, so food and kills stay comparable. `--oracle-delay D`
holds even the god fact back for the first D steps.
"""

from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from evolutionary_neural_networks.bench.arena import BENCHMARKS, SEED_OFFSET, STEPS, Arena  # noqa: E402
from evolutionary_neural_networks.world.config import food_world_config  # noqa: E402
from evolutionary_neural_networks.world.food import RandomFood  # noqa: E402


def parse_seeds(text: str) -> list[int]:
    """Parses "0..31" (inclusive range), "0,2,5", or a single seed (the --seed-list form)."""
    text = text.strip()
    if ".." in text:
        lo, hi = text.split("..", 1)
        return list(range(int(lo), int(hi) + 1))
    return [int(part) for part in text.split(",") if part.strip()]


def patch_seen_mask(pos_x, pos_y, alive, centres_cells, config: dict):
    """Living agents that see some patch centre inside their own vision (Chebyshev cells).

    Slot 0 uses `SCOUT_VISION_RANGE` when set; everyone else uses `VISION_RANGE`, or the full terrain
    view when `VISION_RANGE` is 0. `centres_cells` is (K, 2) in (x, y) cells. This is the recruit-v1
    causal unlock (mail 078); recomputed per step, so a patch jump re-locks it until seen again.
    """
    cell = float(config["CELL_SIZE"])
    size = int(config["MAP_SIZE"])
    half = 0.5 * size
    gx = (jnp.floor(jnp.asarray(pos_x, jnp.float32) / cell).astype(jnp.int32)) % size
    gy = (jnp.floor(jnp.asarray(pos_y, jnp.float32) / cell).astype(jnp.int32)) % size
    base = int(config.get("VISION_RANGE", 0)) or int(config["TERRAIN_VIEW_RANGE"])
    scout = int(config.get("SCOUT_VISION_RANGE", 0))
    vis = jnp.where(jnp.arange(gx.shape[0]) == 0, scout if scout > 0 else base, base)
    centres = jnp.asarray(centres_cells, jnp.int32)
    dx = (centres[None, :, 0] - gx[:, None] + half) % size - half
    dy = (centres[None, :, 1] - gy[:, None] + half) % size - half
    seen = jnp.any((jnp.abs(dx) <= vis[:, None]) & (jnp.abs(dy) <= vis[:, None]), axis=1)
    return jnp.asarray(alive, bool) & seen


def bot_seen_by_agent(pos_x, pos_y, alive, bot_pos_x, bot_pos_y, config: dict):
    """Living agents that see each bot inside their own vision (Chebyshev cells), shape (N, B).

    Mirrors `patch_seen_mask` (the mail 085 hunt unlock): slot 0 uses `SCOUT_VISION_RANGE` when set, everyone
    else `VISION_RANGE`, or the full terrain view when `VISION_RANGE` is 0. Bot positions are world pixels
    and are floored to cells. Delivery to a receiver still goes through `HEAR_RANGE` in
    `OracleBrain._near_knower`, exactly as for patches.
    """
    cell = float(config["CELL_SIZE"])
    size = int(config["MAP_SIZE"])
    half = 0.5 * size
    gx = (jnp.floor(jnp.asarray(pos_x, jnp.float32) / cell).astype(jnp.int32)) % size
    gy = (jnp.floor(jnp.asarray(pos_y, jnp.float32) / cell).astype(jnp.int32)) % size
    bx = (jnp.floor(jnp.asarray(bot_pos_x, jnp.float32) / cell).astype(jnp.int32)) % size
    by = (jnp.floor(jnp.asarray(bot_pos_y, jnp.float32) / cell).astype(jnp.int32)) % size
    base = int(config.get("VISION_RANGE", 0)) or int(config["TERRAIN_VIEW_RANGE"])
    scout = int(config.get("SCOUT_VISION_RANGE", 0))
    vis = jnp.where(jnp.arange(gx.shape[0]) == 0, scout if scout > 0 else base, base)
    dx = (bx[None, :] - gx[:, None] + half) % size - half
    dy = (by[None, :] - gy[:, None] + half) % size - half
    seen = (jnp.abs(dx) <= vis[:, None]) & (jnp.abs(dy) <= vis[:, None])
    return jnp.asarray(alive, bool)[:, None] & seen


def _bot_fact_mask(ws, causal: bool, config: dict):
    """Which bots the oracle may know: god = every live bot; causal = live and seen in a living vision."""
    bots = ws.bot_states
    live = jnp.asarray(bots.energy) > 1e-3
    if not causal:
        return live
    a = ws.agent_states
    seen = bot_seen_by_agent(a.pos_x, a.pos_y, a.alive, bots.pos_x, bots.pos_y, config)
    return live & jnp.any(seen, axis=0)


def _knower_mask(arena: Arena, ws, causal: bool, bitten):
    """Which living agents could have taught the privileged fact at this state (mail 078 unlock rules)."""
    config = arena.config
    alive = jnp.asarray(ws.agent_states.alive, bool)
    if not causal:
        return alive
    if config.get("FOOD_CUES"):
        mask = alive & jnp.asarray(bitten, bool)
        unlocked = True
    elif int(config.get("FOOD_PATCHES", 0)) > 0:
        centres = RandomFood(config).centers(ws.base_terrain)
        mask = patch_seen_mask(ws.agent_states.pos_x, ws.agent_states.pos_y, alive, centres, config)
        unlocked = True
    else:
        mask = alive
        unlocked = False
    if int(config.get("PREDATORS", 0)) > 0:
        # Hunt/nut (mail 085): agents who see a live bot in their own vision also teach the prey fact. With
        # no cue/patch unlock they are the only knowers; otherwise they join the knowers above (the brain
        # shares one knower mask across facts, and `_bot_fact_mask` gates each bot itself).
        bots = ws.bot_states
        seen = bot_seen_by_agent(ws.agent_states.pos_x, ws.agent_states.pos_y, alive, bots.pos_x, bots.pos_y, config)
        live = (jnp.asarray(bots.energy) > 1e-3)[None, :]
        bot_knower = alive & jnp.any(seen & live, axis=1)
        mask = (mask | bot_knower) if unlocked else bot_knower
    return mask


def _bite_mask(ws_start, ws_end, config: dict):
    cell = float(config["CELL_SIZE"])
    size = int(config["MAP_SIZE"])
    a0 = ws_start.agent_states
    gx = (jnp.floor(a0.pos_x / cell).astype(jnp.int32)) % size
    gy = (jnp.floor(a0.pos_y / cell).astype(jnp.int32)) % size
    held_item = (ws_start.terrain.energy_amt[gx, gy] > 0.5) | (ws_start.terrain.energy_gain[gx, gy] >= 0.25)
    ate = jnp.asarray(ws_end.agent_states.last_action)[:, 3] > 0.5  # Action.to_repr index 3 is eat
    return jnp.asarray(a0.alive, bool) & ate & held_item


def _episode_init(arena: Arena, brain_name: str, key):
    """Initial arena world state for a traced episode (alive slots 0..k-1, cloned genomes, int32 t)."""
    world = arena.world
    template = arena.template(jax.random.PRNGKey(0))
    genome = arena.genome(brain_name, template)
    k = arena.num_alive
    ws = world.initialize(key)
    a = ws.agent_states
    n = a.alive.shape[0]
    alive = jnp.arange(n) < k
    idx = jnp.minimum(jnp.arange(n), k - 1)
    gp = jax.tree.map(lambda x: x[idx], jax.tree.map(lambda x: jnp.broadcast_to(x, (k, *jnp.shape(x))), genome))
    a = a.replace(alive=alive, energy=jnp.where(alive, config_energy(arena), 0.0), genome_params=gp)
    ws = ws.replace(agent_states=a, t=jnp.asarray(ws.t, jnp.int32))
    return ws, k, n


def _make_oracle_jit(arena: Arena, brain_name: str, *, causal: bool, oracle_delay: int):
    """Builds the jitted oracle episode once for an arm/config; the seed key is its only argument (mail 085).

    Rebuilding `jax.jit(episode)` per seed recompiled the whole scan (~40 s a seed). Reusing one jitted
    function across seeds keeps per-seed trajectories identical: the key is passed in, never captured.
    """
    config = arena.config
    world = arena.world
    brain = world.agent.network.brains.get("oracle")
    has_patches = int(config.get("FOOD_PATCHES", 0)) > 0
    has_cues = bool(config.get("FOOD_CUES"))
    has_bots = int(config.get("PREDATORS", 0)) > 0
    cell = float(config["CELL_SIZE"])
    food_map = RandomFood(config) if has_patches else None

    def episode(key):
        ws, k, n = _episode_init(arena, brain_name, key)
        bitten0 = jnp.zeros((n,), bool)

        def body(carry, _):
            ws, bitten, t = carry
            a = ws.agent_states
            pos = jnp.stack([a.pos_x, a.pos_y], axis=-1)
            if has_patches:
                centres = food_map.centers(ws.base_terrain)
                brain.privileged_patch = (centres.astype(jnp.float32) + 0.5) * cell
            if has_cues:
                brain.privileged_polarity = ws.base_terrain.bits[2, 0]
            if has_bots:
                bots = ws.bot_states
                brain.privileged_bot = jnp.stack([bots.pos_x, bots.pos_y], axis=-1)
                brain.privileged_bot_mask = _bot_fact_mask(ws, causal, config)
            brain.privileged_knowers = pos
            brain.privileged_knower_mask = _knower_mask(arena, ws, causal, bitten) & (t >= oracle_delay)
            ws2, metrics = world.step(ws, None)
            brain.clear_privileged()
            bitten2 = bitten | _bite_mask(ws, ws2, config)
            food = jnp.asarray(metrics["eat_gain"])[:k].sum()
            kills = jnp.asarray(metrics["pred_kills"]).sum() if "pred_kills" in metrics else jnp.zeros((), jnp.float32)
            return (ws2, bitten2, t + 1), (food, kills)

        _, (foods, kills) = jax.lax.scan(body, (ws, bitten0, jnp.int32(0)), None, arena.steps)
        return foods.sum(), kills.sum()

    return jax.jit(episode), brain


def _make_plain_jit(arena: Arena, brain_name: str):
    """Builds the jitted non-oracle episode once: a `lax.scan` over `world.step` (mail 085).

    The old per-seed Python loop launched one jitted step per step (400 launches a seed); the scan keeps
    the same step, keys, and per-step food/kills, with only the summation moved inside JAX.
    """
    world = arena.world

    def episode(key):
        ws, k, _n = _episode_init(arena, brain_name, key)

        def body(ws, _):
            ws2, metrics = world.step(ws, None)
            food = jnp.asarray(metrics["eat_gain"])[:k].sum()
            kills = jnp.asarray(metrics["pred_kills"]).sum() if "pred_kills" in metrics else jnp.zeros((), jnp.float32)
            return ws2, (food, kills)

        _, (foods, kills) = jax.lax.scan(body, ws, None, arena.steps)
        return foods.sum(), kills.sum()

    return jax.jit(episode)


def _run_oracle_episode(arena: Arena, brain_name: str, seed: int, *, causal: bool, oracle_delay: int):
    """One oracle seed through a freshly built jit (kept for callers that run a single seed)."""
    episode, brain = _make_oracle_jit(arena, brain_name, causal=causal, oracle_delay=oracle_delay)
    try:
        return tuple(float(x) for x in episode(jax.random.PRNGKey(SEED_OFFSET + seed)))
    finally:
        if brain is not None:
            brain.clear_privileged()


def run_arm(
    arena: Arena,
    brain: str,
    seeds: list[int],
    *,
    oracle: bool = False,
    causal: bool = False,
    oracle_delay: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Runs one arm (a clone group of `brain`). Returns (food, kills) per seed.

    The episode jit is built once per arm/config and reused for every seed (mail 085): the seed key is
    passed as the argument, so each seed keeps the exact key (and trajectory) the per-seed jits produced.
    """
    food_total = np.zeros(len(seeds))
    kills_total = np.zeros(len(seeds))
    if oracle:
        episode, oracle_brain = _make_oracle_jit(arena, brain, causal=causal, oracle_delay=oracle_delay)
        try:
            for si, seed in enumerate(seeds):
                food_total[si], kills_total[si] = tuple(
                    float(x) for x in episode(jax.random.PRNGKey(SEED_OFFSET + seed))
                )
        finally:
            if oracle_brain is not None:
                oracle_brain.clear_privileged()
        return food_total, kills_total
    episode = _make_plain_jit(arena, brain)
    for si, seed in enumerate(seeds):
        food_total[si], kills_total[si] = tuple(float(x) for x in episode(jax.random.PRNGKey(SEED_OFFSET + seed)))
    return food_total, kills_total


def config_energy(arena: Arena):
    return jnp.asarray(float(arena.config["INITIAL_ENERGY"]), jnp.float32)


def ratio(num: float, den: float) -> float:
    return float("inf") if den == 0.0 and num > 0.0 else (num / den if den != 0.0 else float("nan"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", default="recruit-v1", help="any BENCHMARKS key (nut-v1/hunt-v1 included)")
    parser.add_argument(
        "--seeds", type=int, default=32, help="seed count N meaning seeds 0..N-1 (as in hunt_reference.py)"
    )
    parser.add_argument("--seed-list", default=None, help='explicit seeds: "0..31", a comma list, or one seed')
    parser.add_argument("--steps", type=int, default=STEPS, help="arena steps per episode (full gate: 400)")
    parser.add_argument("--oracle-delay", type=int, default=0, help="steps to hold back even the god fact (default 0)")
    args = parser.parse_args()
    if args.bench not in BENCHMARKS:
        raise SystemExit(f"unknown bench {args.bench!r}; known: {sorted(BENCHMARKS)}")
    seeds = parse_seeds(args.seed_list) if args.seed_list is not None else list(range(args.seeds))
    base = args.bench.removesuffix("-ctrl").removesuffix("-pair")
    is_hunt = base.startswith(("nut-", "hunt-"))
    source = food_world_config()
    types = ("oracle", "hunter", "forager", "cache")

    def make_arena(cfg, num_alive=None):
        return Arena(cfg, types, steps=args.steps, benchmark=args.bench, num_alive=num_alive)

    t0 = time.time()
    arms: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if is_hunt:
        coord = make_arena(source)
        arms["coordinated-oracle-god"] = run_arm(coord, "oracle", seeds, oracle=True, oracle_delay=args.oracle_delay)
        arms["coordinated-oracle-causal"] = run_arm(
            coord, "oracle", seeds, oracle=True, causal=True, oracle_delay=args.oracle_delay
        )
        arms["uncoordinated-forager"] = run_arm(coord, "forager", seeds)
        solo = make_arena(source, num_alive=1)
        arms["solo-hunter"] = run_arm(solo, "hunter", seeds)
    else:
        arena = make_arena(source)
        reactive_brain = "forager"
        oracle_brain = "oracle"
        if base == "cache-v1":  # G4 lands cache-v1 later; the scripted cache policy is its oracle side
            oracle_brain, reactive_brain = "cache", "forager"
        if oracle_brain == "oracle":
            arms["forager-oracle-god"] = run_arm(arena, "oracle", seeds, oracle=True, oracle_delay=args.oracle_delay)
            arms["forager-oracle-causal"] = run_arm(
                arena, "oracle", seeds, oracle=True, causal=True, oracle_delay=args.oracle_delay
            )
        else:  # cache: causal == god, computed once
            cache_run = run_arm(arena, "cache", seeds)
            arms["cache-oracle-god"] = cache_run
            arms["cache-oracle-causal"] = cache_run
        mute_cfg = {**source, "MUTE_MESSAGES": True}
        arms["forager-mute"] = run_arm(make_arena(mute_cfg), reactive_brain, seeds)
        arms["forager-reactive"] = run_arm(arena, reactive_brain, seeds)

    print(f"bench={args.bench} seeds={seeds} steps={args.steps} oracle_delay={args.oracle_delay}")
    for name, (food, kills) in arms.items():
        print(
            f"{name}: mean_food={food.mean():.1f} total_food={food.sum():.1f} "
            f"mean_kills={kills.mean():.3f} total_kills={kills.sum():.0f} (n={len(seeds)})"
        )
    if is_hunt:
        god_k = float(arms["coordinated-oracle-god"][1].sum())
        causal_k = float(arms["coordinated-oracle-causal"][1].sum())
        uncoord_k = float(arms["uncoordinated-forager"][1].sum())
        solo_k = float(arms["solo-hunter"][1].sum())
        god_f = float(arms["coordinated-oracle-god"][0].sum())
        causal_f = float(arms["coordinated-oracle-causal"][0].sum())
        uncoord_f = float(arms["uncoordinated-forager"][0].sum())
        print(
            f"ratios: kills causal/uncoord={ratio(causal_k, uncoord_k):.2f} god/uncoord={ratio(god_k, uncoord_k):.2f}"
        )
        print(
            f"ratios: food causal/uncoord={ratio(causal_f, uncoord_f):.2f} god/uncoord={ratio(god_f, uncoord_f):.2f} "
            f"solo_kills={solo_k:.0f}"
        )
        passed = solo_k == 0.0 and causal_k > 0.0 and (uncoord_k == 0.0 or causal_k >= 1.5 * uncoord_k)
        print(f"verdict: {'PASS' if passed else 'FAIL'} (solo kills == 0 and causal kills >= 1.5x uncoordinated kills)")
    else:
        god_f = (
            float(arms["forager-oracle-god"][0].sum())
            if "forager-oracle-god" in arms
            else float(arms["cache-oracle-god"][0].sum())
        )
        causal_f = (
            float(arms["forager-oracle-causal"][0].sum())
            if "forager-oracle-causal" in arms
            else float(arms["cache-oracle-causal"][0].sum())
        )
        mute_f = float(arms["forager-mute"][0].sum())
        reactive_f = float(arms["forager-reactive"][0].sum())
        cognitive = base.startswith(("memory-", "cache-"))
        threshold, den_name, den = (1.8, "reactive", reactive_f) if cognitive else (1.5, "mute", mute_f)
        r = ratio(causal_f, den)
        print(
            f"ratios: causal/mute={ratio(causal_f, mute_f):.2f} causal/reactive={ratio(causal_f, reactive_f):.2f} "
            f"god/mute={ratio(god_f, mute_f):.2f} god/reactive={ratio(god_f, reactive_f):.2f}"
        )
        print(f"verdict: {'PASS' if r >= threshold else 'FAIL'} (oracle-causal >= {threshold}x {den_name}, food total)")
    print(f"elapsed={time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
