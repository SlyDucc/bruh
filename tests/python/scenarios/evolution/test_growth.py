"""Exercise growth at a population restart and verify that saved layouts match each genome."""

import json
import time
from argparse import Namespace
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.genome_io import load_archive, load_genome, save_genome
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.growing.config import config_for_genome
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.brains.mutate.structure import add_connection
from evolutionary_neural_networks.scenarios.evolution.capacity import Capacity, checked_list_metrics
from evolutionary_neural_networks.scenarios.evolution.population import stage_start
from evolutionary_neural_networks.scenarios.runner.result_writer import FileResultWriter
from evolutionary_neural_networks.scenarios.runner.stage_runner import (
    CheckpointOutcome,
    RunOptions,
    run_stage_loop,
    stage_context,
)
from evolutionary_neural_networks.scenarios.stage_common import build_batched_states, capacity_metrics, single_grouped
from evolutionary_neural_networks.scenarios.tasks.lifetime import make_rollout, schedule
from evolutionary_neural_networks.scenarios.tasks.stage2 import build_stage2_cells
from evolutionary_neural_networks.scenarios.world import WorldConfig
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.tensors import as_numpy, tree_map, updated


def _run(path, args):
    initial, config = stage_start(args, matter_brain_config(hidden_max=4))
    ctx = stage_context(args, GrowingBrain(config), config, initial)
    if args.resume_population is None:
        ctx.genomes["node_mask"] = updated(ctx.genomes["node_mask"], (slice(None), slice(4)), 1)
    writer = FileResultWriter(Namespace(**asdict(args), out_dir=path, no_write=False), "stage1")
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


def test_growth_resume_and_checkpoint_layout_from_a_zero_layer_genome(tmp_path):
    config = matter_brain_config(hidden_max=4, residual_layers=0, projection_width=0)
    genome = GrowingBrain(config).init(rng.key(0), None, None)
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
        init_genome=save_genome(tmp_path / "initial.npz", genome, config),
    )
    (whole, cfg, _), brains = _run(tmp_path / "whole", args)
    assert [(b.h_max, b.config.residual_layers) for b in brains] == [(4, 0), (6, 0)]
    (old, old_cfg, meta), _ = _run(tmp_path / "first", replace(args, gens=2))
    assert old_cfg.hidden_max == 4 and meta["capacity_streak"] == 2
    resume = replace(args, init_genome=None, resume_population=tmp_path / "first" / "population.npz")
    (continued, new_cfg, state), _ = _run(tmp_path / "continued", resume)
    assert cfg == new_cfg and cfg.hidden_max == 6 and state["capacity_streak"] == 0
    assert config_for_genome(cfg, old) == old_cfg
    assert config_for_genome(old_cfg, continued) == cfg
    assert load_genome(tmp_path / "whole" / "best_genome.npz")[1] == cfg
    assert load_genome(tmp_path / "continued" / "last_genome.npz")[1] == cfg
    for k in whole:
        assert torch.equal(whole[k], continued[k])
    assert not whole["node_mask"][:, 4:6].any()
    assert torch.equal(old["w0"].flip(0)[:, 4:, : brains[0].n_in], whole["w0"][:, 6:, : brains[0].n_in])
    row = json.loads((tmp_path / "continued" / "history.jsonl").read_text())
    assert row["expanded_from"] == 4 and row["hidden_capacity"] == 6
    assert row["residual_layers"] == 0
    assert row["sparse_slots"] >= row["synapses_max"]


@pytest.mark.parametrize("asked", [None, 2])
def test_restart_after_growth_reproduces_inherited_and_mutated_layers(tmp_path, asked):
    args = RunOptions(pop=4, seed=9, gens=4, elites=1, mut_std=0.05, eval_every=1, growth_patience=1)
    args = replace(args, residual_layers=asked, mut_add_layers=0, mut_del_layers=0)
    (whole, cfg, _), _ = _run(tmp_path / "whole", args)
    (saved, before, _), _ = _run(tmp_path / "first", replace(args, gens=3))
    resume = replace(args, resume_population=tmp_path / "first" / "population.npz")
    (continued, after, _), _ = _run(tmp_path / "continued", resume)
    assert cfg == before == after and cfg.residual_layers == (asked or 1)
    assert saved["layer_gate"][-1].count_nonzero() == cfg.residual_layers
    for name in ("input_w", "layer_gate", "layer_w"):
        assert torch.equal(continued[name][0], saved[name][-1])
        if saved[name].numel():
            assert all(not torch.equal(child, saved[name][-1]) for child in continued[name][1:])
        assert torch.equal(continued[name], whole[name])


@pytest.mark.parametrize("projection_width", [0, 128])
def test_saturated_memory_widens_without_changing_mixed_depths(projection_width):
    args = RunOptions(pop=2, seed=9, gens=3, elites=1, mut_std=0.05, eval_every=1, growth_patience=1)
    config = matter_brain_config(hidden_max=3, residual_layers=3, projection_width=projection_width)
    genomes = stage_context(args, GrowingBrain(config), config, None).genomes
    genomes["layer_count"] = torch.tensor([1, 2])
    genomes["layer_gate"] = updated(genomes["layer_gate"], (1, 0), 0.5)
    genomes["layer_w"] = updated(genomes["layer_w"], (1, 0, 0, -1), 0.25)
    gates = genomes["layer_gate"].clone()
    changes = []
    capacity = Capacity(args, config, changes.append)
    for width in (3, 5, 8):
        genomes = capacity.prepare(genomes)
        assert not capacity.will_widen
        genomes["node_mask"] = torch.ones_like(genomes["node_mask"])
        row = capacity_metrics(genomes, width, config.n_outputs)
        capacity.observe(row)
        assert capacity.will_widen
        assert (row["hidden_capacity"], row["residual_layers"]) == (width, 3)
        assert genomes["layer_count"].tolist() == [1, 2]
        assert torch.equal(genomes["layer_gate"], gates)
        side = projection_width or width + config.n_outputs
        assert genomes["layer_w"].shape == (*gates.shape, side, side)
        assert genomes["layer_w"][1, 0, 0, -1] == 0.25
    assert [brain.config for brain in changes] == [replace(config, hidden_max=width) for width in (5, 8)]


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
    g["conn_mask"][1, -1, :32] = 1.0
    cap.prepare(g)
    assert all(brain.config.residual_layers == 1 for brain in changes)
    assert changes[-1].slots > changes[0].slots
    assert changes[-1].slots >= int(g["conn_mask"].sum(axis=(1, 2)).max())


def test_fixed_list_rejects_an_overfull_child_before_scoring(tmp_path):
    args = RunOptions(pop=2, seed=9, gens=2, elites=1, mut_std=0.05, eval_every=1)
    config = matter_brain_config(hidden_max=4, init_conns=16, synapse_slots=16, synapse_levels=7)
    brain = GrowingBrain(config)
    ctx = stage_context(args, brain, config, None)
    writer = FileResultWriter(Namespace(**asdict(args), out_dir=tmp_path, no_write=False), "stage1")
    pack = torch.vmap(brain.prepare)
    scored = []

    def score(gen, genomes):
        scored.append(gen)
        return as_numpy(pack(genomes)["syn"]["on"].sum(axis=1)), {}

    with pytest.raises(ValueError, match=r"active synapses \(17\) exceed GROW_SYNAPSE_SLOTS \(16\)"):
        run_stage_loop(
            args=args,
            brain_cfg=config,
            genomes=ctx.genomes,
            writer=writer,
            started=time.perf_counter(),
            train_step=score,
            mutate_fn=lambda key, genome, std: add_connection(key, genome, 1.0),
            evaluate_best=lambda gen, *_: CheckpointOutcome({}, (gen,), None, {"gen": gen}),
            format_row=str,
            h_max=config.hidden_max,
        )
    assert scored == [0]
    assert json.loads((tmp_path / "history.jsonl").read_text())["synapses_max"] == 16
    assert load_genome(tmp_path / "best_genome.npz")[1] == config
    assert not (tmp_path / "population.npz").exists()


def _masked_output_genome(brain):
    genome = brain.init(rng.key(0), None, None)
    genome["node_mask"][-1] = 0
    genome["conn_mask"].zero_()
    genome["conn_mask"][-2, :16] = 1
    genome["conn_mask"][-1, 0] = 1
    return genome


def test_sparse_list_grows_to_fit_a_masked_output():
    config = matter_brain_config(hidden_max=4)
    genome = _masked_output_genome(GrowingBrain(config))
    genomes = tree_map(lambda x: x[None], genome)
    args = RunOptions(pop=1, seed=9, gens=1, elites=1, mut_std=0.05, eval_every=1, sparse_synapses=True)
    changes = []
    Capacity(args, config, changes.append).prepare(genomes)
    brain = changes[0]
    assert brain.slots == 32
    assert int(brain.prepare(genome)["syn"]["on"].sum()) == 17
    assert int(torch.vmap(brain.prepare)(genomes)["syn"]["on"].sum()) == 17


def test_fixed_list_counts_links_to_a_masked_output_in_a_warm_start(tmp_path):
    config = matter_brain_config(hidden_max=4, synapse_slots=16, synapse_levels=7)
    brain = GrowingBrain(config)
    genome = _masked_output_genome(brain)
    path = save_genome(tmp_path / "initial.npz", genome, config)
    args = RunOptions(pop=1, seed=9, gens=1, elites=1, mut_std=0.05, eval_every=1, init_genome=path)
    error = r"active synapses \(17\) exceed GROW_SYNAPSE_SLOTS \(16\)"
    with pytest.raises(ValueError, match=error):
        brain.prepare(genome)
    with pytest.raises(ValueError, match=error):
        _run(tmp_path / "warm", args)


def test_fixed_list_counts_one_connection_beyond_float32_precision():
    slots = 2**24
    config = matter_brain_config(hidden_max=4096, synapse_slots=slots, synapse_levels=7, projection_width=0)
    brain = GrowingBrain(config)
    links = torch.zeros((1, brain.m, brain.n_nodes), dtype=torch.bool)
    links.flatten()[: slots + 1] = True
    genomes = {"node_mask": torch.ones((1, brain.m), dtype=torch.bool), "conn_mask": links}
    with pytest.raises(ValueError, match=r"active synapses \(16777217\) exceed GROW_SYNAPSE_SLOTS \(16777216\)"):
        checked_list_metrics(genomes, brain.h_max, brain.n_out, slots)
    metrics = checked_list_metrics(genomes, brain.h_max, brain.n_out, slots + 1)
    assert metrics["synapses_max"] == slots + 1


def test_rollout_runs_after_sparse_slots_grow_at_the_same_width():
    chem = compile_catalog()
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=1, physics_ticks=1)
    config = matter_brain_config(hidden_max=4)
    cells, spawn = build_stage2_cells(cfg.grid, chem, 3, 1)
    batch = tree_map(lambda x: x[None], cells)
    key = rng.key(0)
    genome = GrowingBrain(config).init(key, None, None)
    plan = [torch.as_tensor(x)[None] for x in schedule(3, 2, 4)]
    for slots in (16, 32):
        brain = GrowingBrain(config, float_slots=slots)
        states = build_batched_states(cfg, chem, brain, batch, torch.as_tensor(spawn)[None], key[None], 1)
        assert states.brain_carry["w"].shape[-1] == slots
        packed = single_grouped(brain.prepare(genome), 1, 1)
        choices, alive = make_rollout(chem, brain, cfg, 4)(states, packed, *plan)
        assert choices.shape == (1, 4, 1) and alive.all()
