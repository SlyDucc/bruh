#!/usr/bin/env python3
"""Re-evaluate committed stage best genomes under the audit-fix code (mail 223 slice 6).

Loads each stage's committed best_genome.npz and re-runs that stage's own
held-out evaluation (same evaluator classes, seed bases, eval keys, and step
counts as the stage scripts) on the current code. Reports plastic vs the new
learning_off knockout side by side with the numbers committed in each
stage's summary.json. No evolution runs; original summaries are read only.

Usage:
  timeout 600 PYTHONPATH=src .venv/bin/python experiments/audit_fix_reval.py
  ... --out experiments/results/audit-fix-reval.json
  ... --smoke   (CPU sanity: 1 seed, few steps, tiny grids where safe)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import time

import jax

from evolutionary_neural_networks.brains.growing import GrowingBrain, learning_off
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.matter.world import WorldConfig
from evolutionary_neural_networks.scenarios.genome_io import load_genome

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "experiments" / "results"


def _load_stage_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _brain_for(genome_path: pathlib.Path):
    genome, loaded_cfg, _meta = load_genome(genome_path)
    brain_cfg = {**matter_brain_config(), **(loaded_cfg or {})}
    return GrowingBrain(brain_cfg), genome


def _old_summary(result_dir: str) -> dict:
    return json.loads((RESULTS / result_dir / "summary.json").read_text())


def reval_stage1(smoke: bool) -> dict:
    """Stage 1 (and limited-vision rerun): mean food over held-out seeds."""
    s1 = _load_stage_module("enn_reval_stage1", "matter_evolve_stage1.py")
    chem = compile_catalog(s1.CATALOG_DIR)
    out = {}
    for label, result_dir in (("stage1-run1", "stage1-run1"), ("stage1-limited-vision", "stage1-limited-vision")):
        old = _old_summary(result_dir)
        genome_path = RESULTS / result_dir / "best_genome.npz"
        brain, genome = _brain_for(genome_path)
        agents = int(old.get("agents_per_world", 8))
        steps = 5 if smoke else int(old.get("steps", 400))
        grid = [16, 10, 16] if smoke else [32, 16, 32]
        world_cfg = WorldConfig(grid=Config(*grid), max_agents=agents, physics_ticks=4)
        evaluator = s1._Evaluator(chem, world_cfg, steps)
        n_seeds = 1 if smoke else 4
        eval_keys = list(jax.random.split(jax.random.PRNGKey(999_983), n_seeds))
        eval_pairs = list(zip([s1.EVAL_SEED_BASE + i for i in range(n_seeds)], eval_keys, strict=True))
        plastic_g = s1._single_grouped(genome, agents, 1)
        ko_g = s1._single_grouped(learning_off(genome), agents, 1)
        plastic, knockout = evaluator.episode_pair_mean(brain, plastic_g, ko_g, eval_pairs)
        out[label] = {
            "genome": str(genome_path.relative_to(ROOT)),
            "old_plastic_food": old.get("eval_food_plastic"),
            "old_knockout_food": old.get("eval_food_knockout"),
            "new_plastic_food": plastic,
            "new_knockout_food": knockout,
            "new_plastic_beats_knockout": bool(plastic > knockout),
            "seeds": n_seeds,
            "steps": steps,
        }
    return out


def reval_stage2(smoke: bool) -> dict:
    """Stage 2: pre/post-shift food; the pass bar uses post-shift means."""
    s2 = _load_stage_module("enn_reval_stage2", "matter_evolve_stage2.py")
    chem = compile_catalog(s2.CATALOG_DIR)
    chem_a, chem_b = s2.stage2_chems(chem)
    old = _old_summary("stage2-run1")
    genome_path = RESULTS / "stage2-run1" / "best_genome.npz"
    brain, genome = _brain_for(genome_path)
    agents = int(old.get("agents_per_world", 4))
    steps = 5 if smoke else int(old.get("steps", 400))
    grid = [16, 10, 16] if smoke else [20, 10, 20]
    world_cfg = WorldConfig(grid=Config(*grid), max_agents=agents, physics_ticks=4)
    evaluator = s2._Evaluator(chem_a, chem_b, world_cfg, steps)
    n_seeds = 1 if smoke else 8
    eval_keys = list(jax.random.split(jax.random.PRNGKey(999_983), n_seeds))
    schedules = []
    for i in range(n_seeds):
        seed = s2.EVAL_SEED_BASE + i
        polarity, shift = s2.draw_shift_schedule(seed, steps, polarity=i % 2)
        schedules.append((seed, eval_keys[i], polarity, shift))
    worlds = s2._worlds_genomes(genome, n_seeds, agents)
    ko_worlds = s2._worlds_genomes(learning_off(genome), n_seeds, agents)
    (pre, post, _a), (ko_pre, ko_post, _b) = evaluator.episode_worlds_pair(brain, worlds, ko_worlds, schedules)
    return {
        "stage2-run1": {
            "genome": str(genome_path.relative_to(ROOT)),
            "old_plastic_post": old.get("final_eval_post_plastic"),
            "old_knockout_post": old.get("final_eval_post_knockout"),
            "new_plastic_post": post,
            "new_knockout_post": ko_post,
            "new_plastic_pre": pre,
            "new_knockout_pre": ko_pre,
            "new_plastic_beats_knockout": bool(post > ko_post),
            "seeds": n_seeds,
            "steps": steps,
        }
    }


def reval_stage3(smoke: bool) -> dict:
    """Stage 3: food and verified-chain fraction on held-out seeds."""
    s3 = _load_stage_module("enn_reval_stage3", "matter_evolve_stage3.py")
    chem = compile_catalog(s3.CATALOG_DIR)
    old = _old_summary("stage3-run1")
    genome_path = RESULTS / "stage3-run1" / "best_genome.npz"
    brain, genome = _brain_for(genome_path)
    agents = int(old.get("agents_per_world", 1))
    steps = 5 if smoke else int(old.get("steps", 500))
    grid = [16, 10, 16]
    world_cfg = WorldConfig(grid=Config(*grid), max_agents=agents, physics_ticks=4)
    evaluator = s3._Evaluator(chem, world_cfg, steps)
    n_seeds = 1 if smoke else 8
    eval_keys = list(jax.random.split(jax.random.PRNGKey(999_983), n_seeds))
    schedules = [(s3.EVAL_SEED_BASE + i, i % 4, eval_keys[i]) for i in range(n_seeds)]

    def worlds_of(g):
        tiled = s3.tile_genome(g, n_seeds * agents)
        return jax.tree.map(lambda x: x.reshape((n_seeds, agents) + x.shape[1:]), tiled)

    ev, ko = evaluator.episode_worlds_pair(brain, worlds_of(genome), worlds_of(learning_off(genome)), schedules)
    return {
        "stage3-run1": {
            "genome": str(genome_path.relative_to(ROOT)),
            "old_plastic_food": old.get("final_eval_food_plastic"),
            "old_knockout_food": old.get("final_eval_food_knockout"),
            "old_chain_frac": old.get("final_eval_chain_frac"),
            "new_plastic_food": float(ev["food"]),
            "new_knockout_food": float(ko["food"]),
            "new_plastic_chain_frac": float(ev["chain_verified"]),
            "new_knockout_chain_frac": float(ko["chain_verified"]),
            "new_plastic_beats_knockout": bool(float(ev["food"]) > float(ko["food"])),
            "seeds": n_seeds,
            "steps": steps,
        }
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=pathlib.Path, default=RESULTS / "audit-fix-reval.json")
    parser.add_argument("--smoke", action="store_true", help="tiny CPU sanity run")
    parser.add_argument("--only", default="", help="comma list: stage1,stage2,stage3")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    report: dict = {"smoke": args.smoke, "stages": {}}
    only = {s.strip() for s in args.only.split(",") if s.strip()}
    if not only or "stage1" in only:
        report["stages"].update(reval_stage1(args.smoke))
    if not only or "stage2" in only:
        report["stages"].update(reval_stage2(args.smoke))
    if not only or "stage3" in only:
        report["stages"].update(reval_stage3(args.smoke))
    report["elapsed_s"] = round(time.perf_counter() - started, 1)
    report["lost_plastic_gt_knockout"] = [
        name for name, row in report["stages"].items() if not row["new_plastic_beats_knockout"]
    ]
    text = json.dumps(report, indent=2)
    print(text)
    if not args.smoke:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
