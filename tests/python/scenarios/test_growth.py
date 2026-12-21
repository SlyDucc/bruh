"""Exercise growth at a population restart and verify that saved layouts match each genome."""

import json
import time
from argparse import Namespace
from dataclasses import asdict, replace

import numpy as np

from evolutionary_neural_networks.brains.genome_io import load_archive, load_genome
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.scenarios.capacity import Capacity
from evolutionary_neural_networks.scenarios.population import stage_start
from evolutionary_neural_networks.scenarios.result_writer import FileResultWriter
from evolutionary_neural_networks.scenarios.stage_runner import (
    CheckpointOutcome,
    RunOptions,
    run_stage_loop,
    stage_context,
)


def _run(path, args):
    initial, config = stage_start(args, matter_brain_config(hidden_max=4))
    ctx = stage_context(args, GrowingBrain(config), config, initial)
    if args.resume_population is None:
        ctx.genomes["node_mask"] = ctx.genomes["node_mask"].at[:, :4].set(1)
    writer = FileResultWriter(Namespace(**asdict(args), out_dir=path, no_write=False))
    changes = []
    capacity = Capacity(args, config, changes.append)
    run_stage_loop(
        args=args,
        brain_cfg=config,
        genomes=ctx.genomes,
        writer=writer,
        started=time.perf_counter(),
        train_step=lambda gen, g: (np.arange(args.pop), {}),
        mutate_fn=ctx.mutate,
        evaluate_best=lambda gen, *_: CheckpointOutcome({}, (gen,), None, {"gen": gen}),
        format_row=str,
        h_max=config.hidden_max,
        capacity=capacity,
    )
    return load_archive(path / "population.npz"), changes


def test_growth_resume_and_checkpoint_layout(tmp_path):
    args = RunOptions(
        pop=4,
        seed=9,
        gens=3,
        elites=4,
        mut_std=0.05,
        eval_every=1,
        auto_grow=True,
        growth_patience=2,
        sparse_synapses=True,
        scale_connections=True,
    )
    (whole, cfg, _), brains = _run(tmp_path / "whole", args)
    assert [b.h_max for b in brains] == [4, 6]
    (old, old_cfg, meta), _ = _run(tmp_path / "first", replace(args, gens=2))
    assert old_cfg.hidden_max == 4 and meta["capacity_streak"] == 2
    resume = replace(args, resume_population=tmp_path / "first" / "population.npz")
    (continued, new_cfg, state), _ = _run(tmp_path / "continued", resume)
    assert cfg == new_cfg and cfg.hidden_max == 6 and state["capacity_streak"] == 0
    assert load_genome(tmp_path / "whole" / "best_genome.npz")[1] == cfg
    assert load_genome(tmp_path / "continued" / "last_genome.npz")[1] == cfg
    for k in whole:
        np.testing.assert_array_equal(whole[k], continued[k])
    assert not np.any(whole["node_mask"][:, 4:6])
    np.testing.assert_array_equal(old["w0"][::-1, 4:, : brains[0].n_in], whole["w0"][:, 6:, : brains[0].n_in])
    row = json.loads((tmp_path / "continued" / "history.jsonl").read_text())
    assert row["expanded_from"] == 4 and row["hidden_capacity"] == 6
    assert row["sparse_slots"] >= row["synapses_max"]


def test_dip_resets_streak_and_sparse_slots_grow():
    args = RunOptions(pop=2, seed=1, gens=3, elites=1, mut_std=0.05, eval_every=1, auto_grow=True, sparse_synapses=True)
    config = matter_brain_config()
    g = stage_context(args, GrowingBrain(config), config, None).genomes
    changes = []
    cap = Capacity(args, config, changes.append)
    for fraction in [0.8, 0.75, 1.0]:
        cap.prepare(g)
        cap.observe(dict(hidden_near_cap_frac=fraction, synapses_mean=16))
    assert cap.streak == 1
    g["conn_mask"] = g["conn_mask"].at[1, -1, :32].set(1.0)
    cap.prepare(g)
    assert changes[-1].slots > changes[0].slots
    assert changes[-1].slots >= int(g["conn_mask"].sum(axis=(1, 2)).max())
