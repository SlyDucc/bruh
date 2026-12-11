"""Diagnose why Stage 4 evolution never places bricks (brief 186, Step 1).

Prints interact-output wiring for the Stage 3 and Stage 4 genomes, per-life
action/inventory link counts on the 8 held-out seeds (placing on and off) for
both best genomes plus mutated and fresh populations, and DamBuilder garden
wetness before any wall fix. Run with `PYTHONPATH=src python
experiments/diagnose_stage4.py`. One GPU job at a time.
"""

from __future__ import annotations

import argparse
import pathlib
import time

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import BrainObs, matter_brain_config
from evolutionary_neural_networks.es.search import mutator
from evolutionary_neural_networks.matter.actions import _aim_dir
from evolutionary_neural_networks.matter.bodies import BodyConfig
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.matter.scripted import DamBuilder
from evolutionary_neural_networks.matter.senses import sense_all
from evolutionary_neural_networks.matter.world import WorldConfig, init_world, run_steps, step_world
from evolutionary_neural_networks.scenarios.building import build_building_cells
from evolutionary_neural_networks.scenarios.genome_io import load_genome, tile_genome
from evolutionary_neural_networks.scenarios.stage_common import init_population_from_genome, random_population

ROOT = pathlib.Path(__file__).resolve().parents[1]
CATALOG_DIR = ROOT / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
GRID = Config(16, 10, 16)
EVAL_BASE = 40_000
INTERACTS = ("none", "eat", "pick_up", "place", "dig", "push")
COUNTERS = (
    "pick_up_attempts pick_up_successes brick_pickups inv_nonempty_steps max_inv_count "
    "place_attempts_with_inv place_attempts_empty_inv place_successes place_refused_nonempty "
    "place_in_breach dig_attempts eat_attempts food"
).split()


def _wiring(genome: dict, h_max: int):
    """Return (output, active inputs, w0 L2 norm, node mask) for interact rows."""
    conn = np.asarray(genome["conn_mask"], dtype=np.float64)
    w0 = np.asarray(genome["w0"], dtype=np.float64)
    node = np.asarray(genome["node_mask"], dtype=np.float64)
    idx = [h_max + 7 + j for j in range(6)]
    return [
        (n, int((conn[i] != 0).sum()), float(np.linalg.norm(w0[i])), float(node[i]))
        for n, i in zip(INTERACTS, idx, strict=True)
    ]


def _cfg(allow_place: bool) -> WorldConfig:
    body = BodyConfig(inventory_size=4, allow_place=allow_place)
    return WorldConfig(grid=GRID, body=body, max_agents=1, physics_ticks=4)


def _make_diag(chem, brain, cfg, steps: int, brick_id: int):
    """Return a jitted per-world rollout counting action/inventory links."""

    def one_world(state, genomes, breach_mask):
        def scan_body(carry, offset):
            cur, counts, max_inv = carry
            spatial, scalar, aim = sense_all(cur.cells, cur.bodies, chem, cfg.body)
            obs = BrainObs(
                spatial=spatial,
                scalar=scalar,
                aim_features=aim,
                reward_delta=cur.last_reward_delta,
                born=jnp.zeros((1,), jnp.bool_),
            )
            raw, _c = jax.vmap(brain.apply)(genomes, cur.brain_carry, obs)
            logits = raw.logits[0]
            alive = cur.bodies.alive[0]
            choice = jnp.argmax(logits[7:13])
            turn = jnp.where(logits[0] > 0.33, 1, jnp.where(logits[0] < -0.33, -1, 0)).astype(jnp.int32)
            ax, ay, az = _aim_dir(logits, (cur.bodies.facing[0] + turn) % 4)
            next_state, metrics = step_world(cur, genomes, chem, brain, cfg, rate_tick=offset * cfg.physics_ticks)
            pos = next_state.bodies.pos[0]
            tx, ty, tz = pos[0] + ax, pos[1] + ay, pos[2] + az
            shape = cur.cells.material.shape
            inside = (tx >= 0) & (tx < shape[0]) & (ty >= 0) & (ty < shape[1]) & (tz >= 0) & (tz < shape[2])
            cx, cy, cz = jnp.clip(tx, 0, shape[0] - 1), jnp.clip(ty, 0, shape[1] - 1), jnp.clip(tz, 0, shape[2] - 1)
            tmat = cur.cells.material[cx, cy, cz]
            inv_pre = cur.bodies.inv_has[0].sum().astype(jnp.int32)
            inv_post = next_state.bodies.inv_has[0].sum().astype(jnp.int32)
            picked = alive & (inv_post > inv_pre)
            placed_ok = alive & (choice == 3) & (inv_post < inv_pre)
            in_breach = inside & (ty == 3) & breach_mask[cx, cz]
            flags = jnp.stack(
                [
                    alive & (choice == 2),
                    picked,
                    picked & (tmat == brick_id),
                    inv_pre > 0,
                    jnp.zeros((), jnp.bool_),
                    alive & (choice == 3) & (inv_pre > 0),
                    alive & (choice == 3) & (inv_pre == 0),
                    placed_ok,
                    alive & (choice == 3) & (inv_pre > 0) & ~chem.empty[tmat],
                    placed_ok & in_breach,
                    alive & (choice == 4),
                    alive & (choice == 1),
                ]
            )
            adds = jnp.concatenate([flags.astype(jnp.float32), metrics["food_eaten"][0][None]])
            return (next_state, counts + adds, jnp.maximum(max_inv, inv_post)), None

        init = (state, jnp.zeros((13,), jnp.float32), jnp.zeros((), jnp.int32))
        (_f, counts, max_inv), _ = jax.lax.scan(scan_body, init, jnp.arange(steps, dtype=jnp.int32), unroll=1)
        return counts, max_inv

    @jax.jit
    def run(states, genomes, breach_masks):
        return jax.vmap(one_world, in_axes=(0, 0, 0))(states, genomes, breach_masks)

    return run


def main(argv: list[str] | None = None) -> int:
    """Run the Step 1 diagnostic probe and print the tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--pop", type=int, default=64)
    parser.add_argument("--extra-genome", type=pathlib.Path, default=None)
    parser.add_argument("--breach-width", type=int, choices=(1, 2), default=2)
    parser.add_argument("--bricks", type=int, default=4)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    chem = compile_catalog(CATALOG_DIR)
    brick_id, water_id = chem.names.index("brick"), chem.names.index("water")
    genome3, loaded_cfg, _m = load_genome(ROOT / "experiments/results/stage3-run1/best_genome.npz")
    genome4, _c4, _m4 = load_genome(ROOT / "experiments/results/stage4-run1/best_genome.npz")
    extra_label, extra_genome = None, None
    if args.extra_genome is not None:
        extra_genome, _ce, _me = load_genome(args.extra_genome)
        extra_label = args.extra_genome.parent.name
    brain_cfg = {**matter_brain_config(), **(loaded_cfg or {})}
    brain = GrowingBrain(brain_cfg)
    h_max = int(brain_cfg["GROW_HIDDEN_MAX"])
    print("== Wiring rows h_max+7..h_max+12: output conns w0norm node ==")
    wiring_genomes = [("stage3", genome3), ("stage4", genome4)]
    if extra_genome is not None:
        wiring_genomes.append((extra_label, extra_genome))
    for label, genome in wiring_genomes:
        for name, conns, norm, node in _wiring(genome, h_max):
            print(f"{label} {name} conns={conns} w0norm={norm:.3f} node={node:.0f}")
    built = [
        build_building_cells(
            GRID, chem, seed=EVAL_BASE + i, side=i % 4, breach_width=args.breach_width, n_bricks=args.bricks
        )
        for i in range(8)
    ]
    cells_list = [c for c, _s, _mm in built]
    spawns = np.concatenate([s for _c, s, _mm in built], axis=0)
    breach8 = jnp.stack([jnp.asarray(m2["breach_mask"]) for _c, _s, m2 in built])
    garden8 = [np.asarray(m2["garden_soil_mask"]) for _c, _s, m2 in built]

    def init_states(cfg, agent, worlds: int, key_base: int):
        states = [
            init_world(
                cfg,
                chem,
                agent,
                jax.random.PRNGKey(key_base + i),
                spawn_pos=spawns[i % 8 : i % 8 + 1],
                cells=cells_list[i % 8],
            )
            for i in range(worlds)
        ]
        return jax.tree.map(lambda *xs: jnp.stack(xs), *states)

    def grouped1(single):
        return jax.tree.map(lambda x: x.reshape((8, 1) + x.shape[1:]), tile_genome(single, 8))

    pop_mut = init_population_from_genome(
        genome3, args.pop, jax.random.PRNGKey(12_345), mutator("growing", brain_cfg), 0.05
    )
    pops = {
        "stage3_best": grouped1(genome3),
        "stage4_best": grouped1(genome4),
        "mut64_stage3": jax.tree.map(lambda x: x.reshape((args.pop, 1) + x.shape[1:]), pop_mut),
        "fresh64": jax.tree.map(
            lambda x: x.reshape((args.pop, 1) + x.shape[1:]), random_population(brain, args.pop, 999)
        ),
    }
    if extra_genome is not None:
        pops[extra_label] = grouped1(extra_genome)
    print("== Link counts: pop allow " + " ".join(COUNTERS) + " max_inv ==")
    for allow in (True, False):
        cfg = _cfg(allow)
        diag = _make_diag(chem, brain, cfg, args.steps, brick_id)
        for label, genomes in pops.items():
            worlds = int(jax.tree.leaves(genomes)[0].shape[0])
            masks = breach8 if worlds == 8 else jnp.stack([breach8[i % 8] for i in range(worlds)])
            counts, max_inv = diag(init_states(cfg, brain, worlds, 6000), genomes, masks)
            jax.block_until_ready(counts)
            means = np.asarray(counts, dtype=np.float64).mean(axis=0)
            vals = " ".join(f"{n}={v:.1f}" for n, v in zip(COUNTERS, means, strict=True))
            print(f"{label} place={allow} {vals} max_inv={float(np.asarray(max_inv, dtype=np.float64).mean()):.1f}")
    print("== DamBuilder wetness: final wet garden cells at y=3 ==")
    for allow in (True, False):
        cfg = _cfg(allow)
        agent = DamBuilder()
        genomes = jax.tree.map(lambda x: jnp.broadcast_to(x, (8, 1) + x.shape), agent.default_params())

        @jax.jit
        def run_dam(world_states, g=genomes, c=cfg, a=agent):
            return jax.vmap(lambda s, gg: run_steps(s, gg, chem, a, c, args.steps, rate_start_tick=0))(world_states, g)

        finals, metrics = run_dam(init_states(cfg, agent, 8, 7000))
        jax.block_until_ready(finals.cells.material)
        mats = np.asarray(finals.cells.material)
        wet = [int(((mats[i][:, 3, :] == water_id) & garden8[i]).sum()) for i in range(8)]
        food = float(np.asarray(metrics["food_eaten"], dtype=np.float64).sum(axis=1).mean())
        print(f"dambuilder place={allow} food={food:.1f} wet_mean={np.mean(wet):.1f} wet={wet}")
    print(f"elapsed_s={time.perf_counter() - started:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
