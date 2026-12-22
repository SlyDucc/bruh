"""Check that a generation boundary preserves every genome and the next selection step."""

import json
import time
from argparse import Namespace
from dataclasses import asdict, replace

import jax
import numpy as np
import pytest

from evolutionary_neural_networks.brains.genome_io import load_archive, load_genome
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


def test_inherit_decay_follows_the_population(tmp_path):
    args = RunOptions(pop=4, seed=7, gens=1, elites=2, mut_std=0.1, eval_every=1)
    off, plain, _ = _run(tmp_path / "off", args)
    assert not plain.inherit_decay
    # A population saved with the option off can turn it on in a new run, and its genomes stay the same.
    start = replace(args, init_population=tmp_path / "off" / "population.npz", inherit_decay=True)
    on, config, _ = _run(tmp_path / "on", start)
    assert config == replace(plain, inherit_decay=True)
    _equal(off, on)
    resume = replace(args, gens=2, resume_population=tmp_path / "on" / "population.npz")
    with pytest.raises(ValueError, match="inherit_decay"):
        _run(tmp_path / "wrong", resume)
    assert _run(tmp_path / "resumed", replace(resume, inherit_decay=True))[1].inherit_decay
    older = replace(args, gens=2, resume_population=tmp_path / "off" / "population.npz", inherit_decay=True)
    with pytest.raises(ValueError, match="inherit_decay"):
        _run(tmp_path / "wrong", older)


def test_inherit_decay_turns_on_for_a_saved_genome(tmp_path):
    args = RunOptions(pop=4, seed=7, gens=1, elites=2, mut_std=0.1, eval_every=1)
    _run(tmp_path, args)
    warm = replace(args, init_genome=tmp_path / "best_genome.npz")
    assert not stage_start(warm, matter_brain_config())[1].inherit_decay
    assert stage_start(replace(warm, inherit_decay=True), matter_brain_config())[1].inherit_decay
