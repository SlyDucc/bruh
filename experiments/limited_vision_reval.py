"""Zero-shot re-evaluation of Stage 1-3 genomes under limited vision (brief 194).

Loads each stage script's evaluator and held-out schedule construction,
then evaluates the saved best genome (plastic and `learning_off`
knockout) plus scripted/random baselines on the original held-out
seeds. A drop versus the ADR 0013 held-out numbers is expected under
limited vision and is not a stop condition (mail 196 amendment 2).

Run with `PYTHONPATH=src python experiments/limited_vision_reval.py`.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import time

import jax
import jax.numpy as jnp

from evolutionary_neural_networks.brains.genome_io import load_genome, tile_genome
from evolutionary_neural_networks.brains.growing import GrowingBrain, learning_off
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import compile_catalog
from evolutionary_neural_networks.matter.scripted import ChainAgent, ReactiveForager, WaitNearWater
from evolutionary_neural_networks.matter.world import WorldConfig
from evolutionary_neural_networks.scenarios.stage_common import single_grouped
from evolutionary_neural_networks.scenarios.tasks.scripted_tasks import batched_params

ROOT = pathlib.Path(__file__).resolve().parents[1]
CATALOG_DIR = ROOT / "src" / "evolutionary_neural_networks" / "matter" / "catalog"


def _load_stage(number: int):
    """Import one stage evolve script as a module without running its main."""
    path = ROOT / "experiments" / f"matter_evolve_stage{number}.py"
    spec = importlib.util.spec_from_file_location(f"stage{number}_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _brain(genome_path):
    """Load a genome and build its brain with the merged brain config."""
    genome, loaded_cfg, _meta = load_genome(genome_path)
    brain_cfg = {**matter_brain_config(), **(loaded_cfg or {})}
    return genome, GrowingBrain(brain_cfg)


def _old_plastic(stage: str) -> float:
    """Return the ADR-held-out plastic food recorded in the run summary."""
    summary = json.loads((ROOT / "experiments/results" / stage / "summary.json").read_text())
    for key in ("final_eval_food_plastic", "best_eval_food_plastic", "eval_food_plastic", "final_eval_post_plastic"):
        if key in summary:
            return float(summary[key])
    return float("nan")


def _stage1(chem) -> dict:
    mod = _load_stage(1)
    genome, brain = _brain(ROOT / "experiments/results/stage1-run1/best_genome.npz")
    cfg = WorldConfig(grid=Config(32, 16, 32), max_agents=8, physics_ticks=4)
    evaluator = mod._Evaluator(chem, cfg, 400)
    keys = list(jax.random.split(jax.random.PRNGKey(999_983), 4))
    pairs = list(zip([10_000 + i for i in range(4)], keys, strict=True))
    plastic = mod._eval_mean_food(evaluator, brain, single_grouped(genome, 8, 8), pairs)
    knockout = mod._eval_mean_food(evaluator, brain, single_grouped(learning_off(genome), 8, 8), pairs)
    random_brain, _name, _reactive = mod._baseline_brains()
    random_food = mod._eval_mean_food(evaluator, random_brain, jnp.zeros((1, 8), jnp.float32), pairs)
    return {"old_plastic": _old_plastic("stage1-run1"), "plastic": plastic, "knockout": knockout, "random": random_food}


def _stage2(chem) -> dict:
    from evolutionary_neural_networks.matter.scripted import AdaptiveForager, FixedForager, RandomAgent
    from evolutionary_neural_networks.scenarios.tasks.stage2 import draw_shift_schedule, stage2_chems

    mod = _load_stage(2)
    chem_a, chem_b = stage2_chems(chem)
    genome, brain = _brain(ROOT / "experiments/results/stage2-run1/best_genome.npz")
    cfg = WorldConfig(grid=Config(20, 10, 20), max_agents=4, physics_ticks=4)
    evaluator = mod._Evaluator(chem_a, chem_b, cfg, 400)
    keys = list(jax.random.split(jax.random.PRNGKey(999_983), 8))
    schedules = []
    for i in range(8):
        polarity, shift = draw_shift_schedule(20_000 + i, 400, polarity=i % 2)
        schedules.append((20_000 + i, keys[i], polarity, shift))
    worlds = mod._worlds_genomes(genome, 8, 4)
    _pre, plastic_post, _a = evaluator.episode_worlds(brain, worlds, schedules)
    ko_worlds = mod._worlds_genomes(learning_off(genome), 8, 4)
    _pre, knockout_post, _b = evaluator.episode_worlds(brain, ko_worlds, schedules)
    result = {"old_plastic": _old_plastic("stage2-run1"), "plastic_post": plastic_post, "knockout_post": knockout_post}
    _rp, random_post, _ra = evaluator.episode_worlds(RandomAgent(), jnp.zeros((8, 4), jnp.float32), schedules)
    result["random_post"] = random_post
    for name, agent in (("fixed", FixedForager()), ("adaptive", AdaptiveForager())):
        params = batched_params(agent.default_params(), 4)
        genomes = jax.tree.map(lambda x: jnp.broadcast_to(x, (8,) + x.shape), params)
        _p, post, _a2 = evaluator.episode_worlds(agent, genomes, schedules)
        result[f"{name}_post"] = post
    return result


def _stage3(chem) -> dict:
    from evolutionary_neural_networks.matter.scripted import RandomAgent

    mod = _load_stage(3)
    genome, brain = _brain(ROOT / "experiments/results/stage3-run1/best_genome.npz")
    cfg = WorldConfig(grid=Config(16, 10, 16), max_agents=1, physics_ticks=4)
    evaluator = mod._Evaluator(chem, cfg, 500)
    keys = list(jax.random.split(jax.random.PRNGKey(999_983), 8))
    schedules = [(40_000 + i, i % 4, keys[i]) for i in range(8)]

    def worlds_of(single):
        tiled = tile_genome(single, 8)
        return jax.tree.map(lambda x: x.reshape((8, 1) + x.shape[1:]), tiled)

    ev = evaluator.episode_worlds(brain, worlds_of(genome), schedules)
    ko = evaluator.episode_worlds(brain, worlds_of(learning_off(genome)), schedules)
    result = {
        "old_plastic": _old_plastic("stage3-run1"),
        "plastic": ev["food"],
        "plastic_chain": ev["chain_verified"],
        "knockout": ko["food"],
    }
    baselines = (
        ("random", RandomAgent(), None),
        ("reactive", ReactiveForager(), ReactiveForager().default_params()),
        ("wait", WaitNearWater(), WaitNearWater().default_params()),
        ("chain", ChainAgent(), ChainAgent().default_params()),
    )
    for name, agent, params in baselines:
        if params is None:
            genomes = jnp.zeros((8, 1), jnp.float32)
        else:
            batched = batched_params(params, 1)
            genomes = jax.tree.map(lambda x: jnp.broadcast_to(x, (8, 1) + x.shape[1:]), batched)
        out = evaluator.episode_worlds(agent, genomes, schedules)
        result[name] = out["food"]
        if name == "chain":
            result["chain_chain"] = out["chain_verified"]
    return result


def main() -> int:
    """Evaluate Stage 1-3 saved genomes zero-shot under limited vision."""
    started = time.perf_counter()
    chem = compile_catalog(CATALOG_DIR)
    for label, fn in (("stage1", _stage1), ("stage2", _stage2), ("stage3", _stage3)):
        result = fn(chem)
        pretty = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in result.items()}
        print(f"{label}: {pretty}", flush=True)
    print(f"elapsed_s={time.perf_counter() - started:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
