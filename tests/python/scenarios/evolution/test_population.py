"""Check that a generation boundary preserves every genome and the next selection step."""

import json
import time
from argparse import Namespace
from dataclasses import asdict, replace

import jax
import numpy as np
import pytest

from evolutionary_neural_networks.brains.genome_io import load_archive, load_genome, save_genome
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.scenarios.evolution.population import stage_start
from evolutionary_neural_networks.scenarios.runner.result_writer import FileResultWriter
from evolutionary_neural_networks.scenarios.runner.stage_runner import (
    CheckpointOutcome,
    RunOptions,
    run_stage_loop,
    stage_context,
)


def _run(path, args):
    initial, config = stage_start(args, matter_brain_config())
    ctx = stage_context(args, GrowingBrain(config), config, initial)
    writer = FileResultWriter(Namespace(**asdict(args), out_dir=path, no_write=False))
    scores = np.array([0.0, 0.2, 0.6, 1.0], dtype=np.float32)
    run_stage_loop(
        args=args,
        brain_cfg=config,
        genomes=ctx.genomes,
        writer=writer,
        started=time.perf_counter(),
        train_step=lambda gen, _: (scores[[0, 3, 1, 2]] if gen == 1 else np.roll(scores, gen), {}),
        mutate_fn=lambda key, g, std: {**g, "retain": g["retain"] + std * jax.random.normal(key, g["retain"].shape)},
        evaluate_best=lambda gen, *_: CheckpointOutcome({}, (-gen,), None, {"gen": gen}),
        format_row=str,
        h_max=config.hidden_max,
    )
    return load_archive(path / "population.npz")


def _equal(a, b):
    assert jax.tree.structure(a) == jax.tree.structure(b)
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        np.testing.assert_array_equal(x, y, strict=True)


@pytest.mark.parametrize("selection", ["generation", "memory"])
def test_split_run_preserves_evolution(tmp_path, selection):
    args = RunOptions(pop=4, seed=7, gens=5, elites=2, mut_std=0.1, eval_every=2, selection=selection)
    whole, _, state = _run(tmp_path / "whole", args)
    first = tmp_path / "first"
    pop, config, meta = _run(first, replace(args, gens=2))
    best, _, best_meta = load_genome(first / "best_genome.npz")
    last, _, last_meta = load_genome(first / "last_genome.npz")
    assert best_meta["gen"] == 0 and last_meta["gen"] == meta["gen"] == 1
    _equal(last, jax.tree.map(lambda x: x[meta["champion_index"]], pop))
    assert any(np.any(x != y) for x, y in zip(jax.tree.leaves(best), jax.tree.leaves(last), strict=True))
    path = first / "population.npz"
    continued = tmp_path / "continued"
    actual, _, saved = _run(continued, replace(args, resume_population=path))
    _equal(whole, actual)
    assert saved["memory"] == state["memory"] and saved["fitness"] == state["fitness"]
    assert [json.loads(line)["gen"] for line in (continued / "history.jsonl").read_text().splitlines()] == [2, 3, 4]
    warm, loaded, _ = _run(tmp_path / "warm", replace(args, init_population=path, gens=1, seed=13))
    assert config == loaded
    _equal(pop, warm)
    with pytest.raises(ValueError, match="--pop"):
        _run(tmp_path / "wrong", replace(args, init_population=path, pop=8))
    with pytest.raises(ValueError, match="--init-population"):
        _run(tmp_path / "wrong", replace(args, resume_population=path, food_metric="food_energy_gain"))
    with pytest.raises(ValueError, match="seed"):
        _run(tmp_path / "wrong", replace(args, resume_population=path, seed=8))
    with pytest.raises(ValueError, match="--gens"):
        _run(tmp_path / "wrong", replace(args, resume_population=path, gens=2))
    with pytest.raises(ValueError, match="--init-population"):
        load_genome(path)
    with pytest.raises(ValueError, match="population.npz"):
        _run(tmp_path / "wrong", replace(args, init_population=first / "last_genome.npz"))
    assert not (tmp_path / "wrong").exists()


def test_input_rules_extend_older_starts_but_not_a_resume(tmp_path):
    """Archives from before the option carry no offsets and no `input_rules` argument."""
    args = RunOptions(pop=4, seed=7, gens=1, elites=2, mut_std=0.1, eval_every=2)
    old, config, state = _run(tmp_path / "old", args)
    assert "rule_offset" not in old and not config.input_rules
    del state["arguments"]["input_rules"]
    path = save_genome(tmp_path / "older.npz", old, config, state)
    _run(tmp_path / "same", replace(args, gens=2, resume_population=path))
    with pytest.raises(ValueError, match="input_rules"):
        _run(tmp_path / "wrong", replace(args, gens=2, resume_population=path, input_rules=True))
    batch, saved, _ = _run(tmp_path / "batch", replace(args, init_population=path, input_rules=True))
    assert saved.input_rules and not np.any(batch["rule_offset"])
    _equal(old, {k: v for k, v in batch.items() if k != "rule_offset"})
    single = replace(args, init_genome=tmp_path / "old" / "best_genome.npz", input_rules=True)
    genomes, saved, _ = _run(tmp_path / "single", single)
    assert saved.input_rules and genomes["rule_offset"].shape == (4, 5, 5, saved.hidden_max + saved.n_outputs)
    assert not np.any(genomes["rule_offset"][0]) and np.any(genomes["rule_offset"][1:])


def test_resume_keeps_the_mutation_effect_limit(tmp_path):
    """Archives from before the option do not list it, and they ran without a limit."""
    args = RunOptions(pop=4, seed=7, gens=1, elites=2, mut_std=0.1, eval_every=1)
    genomes, config, state = _run(tmp_path / "old", args)
    del state["arguments"]["mutation_effect"]
    resume = replace(args, gens=2, resume_population=save_genome(tmp_path / "older.npz", genomes, config, state))
    _run(tmp_path / "same", resume)
    with pytest.raises(ValueError, match="mutation_effect"):
        _run(tmp_path / "wrong", replace(resume, mutation_effect=0.5))
