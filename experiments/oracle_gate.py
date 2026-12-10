"""G1 oracle-vs-mute gate: does privileged information or messaging pay in an arena?

Usage:
    PYTHONPATH=src python experiments/oracle_gate.py --bench recruit-v1 --seeds 0..31
    PYTHONPATH=src python experiments/oracle_gate.py --bench taste-v1 --seeds 0,1 --steps 60

Arms (same seeds for every arm):
- `forager-oracle`: every agent runs the `oracle` reference policy, informed before each step about the
  patch position (`recruit-v1`), the episode cue polarity (`taste-v1`), or the nearest prey (`nut-*`/`hunt-*`)
  from the world state. The facts live only on the policy object; they never enter an observation.
- `forager-mute`: reactive `ForagerBrain` agents with `MUTE_MESSAGES` on (received messages read 0, shapes unchanged).
- `forager-reactive`: reactive `ForagerBrain` agents with messages on (the baseline).

For `nut-*`/`hunt-*` benches the arms are instead: coordinated (oracle-informed group), uncoordinated
(`hunter` group, messages on), and solo (1 `hunter` agent). The script prints food and kills per arm and the
goal ratios (communication arenas pass at oracle >= 1.5x mute; solo cognitive arenas at >= 1.8x reactive;
nut/hunt pass when solo kills == 0 and coordinated kills >= 1.5x uncoordinated). Small seed counts print the
same lines; nothing here is a pass claim about the full 32-seed gate.

The oracle arm steps the slow world eagerly so the caller can refresh the policy's privileged facts from the
world state each step. The other arms use the same slow stepping, jitted, so food and kills stay comparable.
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
    """Parses "0..31" (inclusive range), "0,2,5", or a single seed."""
    text = text.strip()
    if ".." in text:
        lo, hi = text.split("..", 1)
        return list(range(int(lo), int(hi) + 1))
    return [int(part) for part in text.split(",") if part.strip()]


def _privileged(arena: Arena, ws) -> dict:
    """The oracle facts readable from a world state: nearest patch centre, cue polarity, nearest live bot."""
    config = arena.config
    cell = float(config["CELL_SIZE"])
    facts: dict = {}
    if int(config.get("FOOD_PATCHES", 0)) > 0:
        centres = np.asarray(RandomFood(config).centers(ws.base_terrain), dtype=float)  # (K, 2) cells (x, y)
        size = float(config["MAP_SIZE"]) * cell
        half = 0.5 * size
        px = float(np.asarray(ws.agent_states.pos_x)[0])
        py = float(np.asarray(ws.agent_states.pos_y)[0])
        pts = (centres + 0.5) * cell
        dx = (pts[:, 0] - px + half) % size - half
        dy = (pts[:, 1] - py + half) % size - half
        best = int(np.argmin(dx * dx + dy * dy))
        facts["patch"] = np.array([pts[best, 0], pts[best, 1]], dtype=np.float32)
    if config.get("FOOD_CUES"):
        pol = float(np.asarray(ws.base_terrain.bits)[2, 0])
        if pol != 0.0:
            facts["polarity"] = float(pol)
    if int(config.get("PREDATORS", 0)) > 0:
        bots = ws.bot_states
        energy = np.asarray(bots.energy)
        live = np.flatnonzero(energy > 1e-3)
        if live.size:
            bx = np.asarray(bots.pos_x)
            by = np.asarray(bots.pos_y)
            size = float(config["MAP_SIZE"]) * cell
            half = 0.5 * size
            px = float(np.asarray(ws.agent_states.pos_x)[0])
            py = float(np.asarray(ws.agent_states.pos_y)[0])
            dx = (bx[live] - px + half) % size - half
            dy = (by[live] - py + half) % size - half
            best = live[int(np.argmin(dx * dx + dy * dy))]
            facts["bot"] = np.array([bx[best], by[best]], dtype=np.float32)
    # memory-v1 (G4, not on main yet): no sector is readable from the state layout on main, so the generic
    # target stays unset and the oracle degrades to a plain forager there until G4 defines where it lives.
    return facts


def run_arm(arena: Arena, brain: str, seeds: list[int], *, oracle: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Runs one arm (a clone group of `brain`) eagerly on the slow path. Returns (food, kills) per seed."""
    template = arena.template(jax.random.PRNGKey(0))
    genome = arena.genome(brain, template)
    world = arena.world
    step_jit = None if oracle else jax.jit(world.step)
    oracle_brain = world.agent.network.brains.get("oracle") if oracle else None
    food_total = np.zeros(len(seeds))
    kills_total = np.zeros(len(seeds))
    for si, seed in enumerate(seeds):
        ws = world.initialize(jax.random.PRNGKey(SEED_OFFSET + seed))
        a = ws.agent_states
        n = a.alive.shape[0]
        k = arena.num_alive
        alive = np.arange(n) < k
        idx = np.minimum(np.arange(n), k - 1)
        gp = jax.tree.map(
            lambda x, idx=idx: x[idx],
            jax.tree.map(lambda x, k=k: jnp.broadcast_to(x, (k, *jnp.shape(x))), genome),
        )
        a = a.replace(
            alive=jnp.asarray(alive),
            energy=jnp.where(jnp.asarray(alive), config_energy(arena), 0.0),
            genome_params=gp,
        )
        ws = ws.replace(agent_states=a, t=jnp.asarray(ws.t, jnp.int32))
        food = kills = 0.0
        for _ in range(arena.steps):
            if oracle_brain is not None:
                facts = _privileged(arena, ws)
                oracle_brain.privileged_patch = facts.get("patch")
                oracle_brain.privileged_polarity = facts.get("polarity")
                oracle_brain.privileged_bot = facts.get("bot")
            if oracle:
                ws, metrics = world.step(ws, None)
            else:
                ws, metrics = step_jit(ws, None)
            food += float(np.asarray(metrics["eat_gain"])[:k].sum())
            if "pred_kills" in metrics:
                kills += float(np.asarray(metrics["pred_kills"]).sum())
        food_total[si], kills_total[si] = food, kills
    return food_total, kills_total


def config_energy(arena: Arena):
    return jnp.asarray(float(arena.config["INITIAL_ENERGY"]), jnp.float32)


def ratio(num: float, den: float) -> float:
    return float("inf") if den == 0.0 and num > 0.0 else (num / den if den != 0.0 else float("nan"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", default="recruit-v1", help="any BENCHMARKS key (nut-v1/hunt-v1 included)")
    parser.add_argument("--seeds", default="0..31", help='seed range "0..31", a comma list, or one seed')
    parser.add_argument("--steps", type=int, default=STEPS, help="arena steps per episode (full gate: 400)")
    args = parser.parse_args()
    if args.bench not in BENCHMARKS:
        raise SystemExit(f"unknown bench {args.bench!r}; known: {sorted(BENCHMARKS)}")
    seeds = parse_seeds(args.seeds)
    base = args.bench.removesuffix("-ctrl").removesuffix("-pair")
    is_hunt = base.startswith(("nut-", "hunt-"))
    source = food_world_config()
    types = ("oracle", "hunter", "forager", "cache")

    def make_arena(cfg, num_alive=None):
        arena = Arena(cfg, types, steps=args.steps, benchmark=args.bench, num_alive=num_alive)
        return arena

    t0 = time.time()
    arms: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if is_hunt:
        coord = make_arena(source)
        arms["coordinated-oracle"] = run_arm(coord, "oracle", seeds, oracle=True)
        arms["uncoordinated-hunter"] = run_arm(coord, "hunter", seeds)
        solo = make_arena(source, num_alive=1)
        arms["solo-hunter"] = run_arm(solo, "hunter", seeds)
    else:
        arena = make_arena(source)
        reactive_brain = "forager"
        oracle_brain = "oracle"
        if base == "cache-v1":  # G4 lands cache-v1 later; the scripted cache policy is its oracle side
            oracle_brain, reactive_brain = "cache", "forager"
        arms["forager-oracle"] = run_arm(arena, oracle_brain, seeds, oracle=(oracle_brain == "oracle"))
        mute_cfg = {**source, "MUTE_MESSAGES": True}
        arms["forager-mute"] = run_arm(make_arena(mute_cfg), reactive_brain, seeds)
        arms["forager-reactive"] = run_arm(arena, reactive_brain, seeds)

    print(f"bench={args.bench} seeds={seeds} steps={args.steps}")
    for name, (food, kills) in arms.items():
        print(
            f"{name}: mean_food={food.mean():.1f} total_food={food.sum():.1f} "
            f"mean_kills={kills.mean():.3f} total_kills={kills.sum():.0f} (n={len(seeds)})"
        )
    if is_hunt:
        coord_k = float(arms["coordinated-oracle"][1].sum())
        uncoord_k = float(arms["uncoordinated-hunter"][1].sum())
        solo_k = float(arms["solo-hunter"][1].sum())
        coord_f = float(arms["coordinated-oracle"][0].sum())
        uncoord_f = float(arms["uncoordinated-hunter"][0].sum())
        print(
            f"ratios: kills coordinated/uncoordinated={ratio(coord_k, uncoord_k):.2f} "
            f"food coordinated/uncoordinated={ratio(coord_f, uncoord_f):.2f} solo_kills={solo_k:.0f}"
        )
        passed = solo_k == 0.0 and coord_k > 0.0 and (uncoord_k == 0.0 or coord_k >= 1.5 * uncoord_k)
        print(f"verdict: {'PASS' if passed else 'FAIL'} (solo kills == 0 and coordinated >= 1.5x uncoordinated kills)")
    else:
        oracle_f = float(arms["forager-oracle"][0].sum())
        mute_f = float(arms["forager-mute"][0].sum())
        reactive_f = float(arms["forager-reactive"][0].sum())
        cognitive = base.startswith(("memory-", "cache-"))
        threshold, den_name, den = (1.8, "reactive", reactive_f) if cognitive else (1.5, "mute", mute_f)
        r = ratio(oracle_f, den)
        print(f"ratios: oracle/mute={ratio(oracle_f, mute_f):.2f} oracle/reactive={ratio(oracle_f, reactive_f):.2f}")
        print(f"verdict: {'PASS' if r >= threshold else 'FAIL'} (oracle >= {threshold}x {den_name}, food total)")
    print(f"elapsed={time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
