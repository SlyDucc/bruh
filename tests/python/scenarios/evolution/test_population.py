"""Check that a generation boundary preserves every genome and the next selection step."""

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
from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.scenarios.evolution.population import stage_start
from evolutionary_neural_networks.scenarios.runner.result_writer import FileResultWriter
from evolutionary_neural_networks.scenarios.runner.stage_runner import (
    CheckpointOutcome,
    RunOptions,
    run_stage_loop,
    stage_context,
)
from evolutionary_neural_networks.tensors import tree_map


def _run(path, args):
    initial, config = stage_start(args, matter_brain_config())
    ctx = stage_context(args, GrowingBrain(config), config, initial)
    writer = FileResultWriter(Namespace(**asdict(args), out_dir=path, no_write=False), "stage1")
    scores = np.array([0.0, 0.2, 0.6, 1.0], dtype=np.float32)
    run_stage_loop(
        args=args,
        brain_cfg=config,
        genomes=ctx.genomes,
        writer=writer,
        started=time.perf_counter(),
        train_step=lambda gen, _: (scores[[0, 3, 1, 2]] if gen == 1 else np.roll(scores, gen), {}),
        mutate_fn=lambda key, g, std: {**g, "retain": g["retain"] + std * rng.normal(key, g["retain"].shape)},
        evaluate_best=lambda gen, *_: CheckpointOutcome({}, (-gen,), None, {"gen": gen}),
        format_row=str,
        h_max=config.hidden_max,
    )
    return load_archive(path / "population.npz")


def _equal(a, b):
    torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("selection", ["generation", "memory"])
def test_split_run_preserves_evolution(tmp_path, selection):
    args = RunOptions(pop=4, seed=7, gens=5, elites=2, mut_std=0.1, eval_every=2, selection=selection)
    whole, _, state = _run(tmp_path / "whole", args)
    first = tmp_path / "first"
    pop, config, meta = _run(first, replace(args, gens=2))
    best, _, best_meta = load_genome(first / "best_genome.npz")
    last, _, last_meta = load_genome(first / "last_genome.npz")
    assert best_meta["gen"] == 0 and last_meta["gen"] == meta["gen"] == 1
    _equal(last, tree_map(lambda x: x[meta["champion_index"]], pop))
    assert any(not torch.equal(best[name], last[name]) for name in best)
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
    """Older archives carry no offsets and no `input_rules` setting. A new run can add and remove the offsets."""
    args = RunOptions(pop=4, seed=7, gens=1, elites=2, mut_std=0.1, eval_every=1)
    old, config, state = _run(tmp_path / "old", args)
    assert "rule_offset" not in old and not config.input_rules
    del state["arguments"]["input_rules"]
    path = save_genome(tmp_path / "older.npz", old, config, state)
    _run(tmp_path / "same", replace(args, gens=2, resume_population=path))
    with pytest.raises(ValueError, match="input_rules"):
        _run(tmp_path / "wrong", replace(args, gens=2, resume_population=path, input_rules=True))
    batch, saved, _ = _run(tmp_path / "batch", replace(args, init_population=path, input_rules=True))
    assert saved.input_rules and not batch["rule_offset"].any()
    _equal(old, {k: v for k, v in batch.items() if k != "rule_offset"})
    on = replace(args, init_population=tmp_path / "batch" / "population.npz")
    assert _run(tmp_path / "kept", on)[1].input_rules
    _run(tmp_path / "resumed", replace(args, gens=2, resume_population=on.init_population))
    with pytest.raises(ValueError, match="input_rules"):
        _run(tmp_path / "wrong", replace(args, gens=2, resume_population=on.init_population, input_rules=False))
    removed, plain, _ = _run(tmp_path / "removed", replace(on, input_rules=False))
    assert plain == config
    _equal(old, removed)
    single = replace(args, init_genome=tmp_path / "old" / "best_genome.npz", input_rules=True)
    genomes, saved, _ = _run(tmp_path / "single", single)
    assert saved.input_rules and genomes["rule_offset"].shape == (4, 5, 5, saved.hidden_max + saved.n_outputs)
    assert not genomes["rule_offset"][0].any() and genomes["rule_offset"][1:].any()


def test_an_older_archive_does_not_resume_with_finalists(tmp_path):
    args = RunOptions(pop=4, seed=7, gens=1, elites=2, mut_std=0.1, eval_every=1)
    old, config, state = _run(tmp_path / "old", args)
    for name in ("finalists", "finalist_seeds"):
        del state["arguments"][name]
    path = save_genome(tmp_path / "older.npz", old, config, state)
    _run(tmp_path / "same", replace(args, gens=2, resume_population=path))
    with pytest.raises(ValueError, match="finalists"):
        _run(tmp_path / "wrong", replace(args, gens=2, resume_population=path, finalists=2, finalist_seeds=8))


def test_an_older_archive_keeps_the_values_of_newer_options(tmp_path):
    args = RunOptions(pop=4, seed=7, gens=1, elites=2, mut_std=0.1, eval_every=1)
    old, config, state = _run(tmp_path / "old", args)
    changed = {
        "initial_energy": 50.0,
        "extra_food_density": 0.03,
        "plant_energy": -1.0,
        "food_weight": 2.0,
        "neuron_cost": 1.0,
        "mut_add_conn": 0.9,
        "mut_del_conn": 0.9,
        "mut_add_neuron": 0.9,
        "mut_del_neuron": 0.9,
        "paired_gate": True,
        "champ_se_gate": 1.0,
        "min_swap_worlds": 8,
        "checkpoint_metric": "alive",
        "eval_groups": 1,
        "skip_baselines": True,
    }
    for name in changed:
        del state["arguments"][name]
    path = save_genome(tmp_path / "older.npz", old, config, state)
    resumed = replace(args, gens=2, resume_population=path)
    _run(tmp_path / "same", resumed)
    for name, value in changed.items():
        with pytest.raises(ValueError, match=f"Changed {name} on resume"):
            _run(tmp_path / "wrong", replace(resumed, **{name: value}))


def test_resume_projection_only_population_with_an_explicit_old_count(tmp_path):
    args = RunOptions(pop=4, seed=7, gens=1, elites=2, mut_std=0.1, eval_every=1, residual_layers=0, camera=False)
    _run(tmp_path / "start", args)
    original = tmp_path / "start" / "population.npz"
    with np.load(original, allow_pickle=False) as data:
        arrays = dict(data)
    meta = json.loads(str(arrays["meta_json"]))
    layout = meta["brain_config"]
    layout["GROW_RESIDUAL_LAYERS"] = layout.pop("GROW_HIDDEN_LAYERS") + 1
    layout.pop("GROW_CAMERA")
    old = meta["metadata"]["arguments"]
    old.pop("camera")
    old.pop("direct_readout")
    old["residual_layers"] = 1
    arrays["meta_json"] = json.dumps(meta)
    arrays["leaf__layer_count"] += 1
    legacy = tmp_path / "legacy.npz"
    np.savez(legacy, **arrays)

    expected, config, _ = _run(tmp_path / "current", replace(args, gens=2, resume_population=original))
    actual, restored, _ = _run(tmp_path / "continued", replace(args, gens=2, resume_population=legacy))
    assert restored == config and restored.residual_layers == 0
    _equal(actual, expected)


@pytest.mark.parametrize("depth", [0, 1, 5])
def test_residual_layers_set_the_starting_depth_and_only_grow(tmp_path, depth):
    args = RunOptions(pop=4, seed=7, gens=1, elites=2, mut_std=0.1, eval_every=1, residual_layers=depth)
    batch, config, _ = _run(tmp_path / "fresh", args)
    assert config.residual_layers == depth
    assert batch["layer_gate"].shape == (4, depth)
    assert batch["layer_w"].shape == (4, depth, 256, 256)
    path = tmp_path / "fresh" / "population.npz"
    deeper, config, _ = _run(tmp_path / "deeper", replace(args, init_population=path, residual_layers=depth + 1))
    assert config.residual_layers == depth + 1
    assert torch.equal(deeper["layer_w"][:, -1], torch.eye(deeper["layer_w"].shape[-1]).repeat(4, 1, 1))
    assert not deeper["layer_gate"][:, -1].any()
    _equal({k: v for k, v in deeper.items() if "layer" not in k}, {k: v for k, v in batch.items() if "layer" not in k})
    if depth:
        _equal(deeper["layer_w"][:, :-1], batch["layer_w"])
        _equal(deeper["layer_gate"][:, :-1], batch["layer_gate"])
    single = replace(args, init_genome=tmp_path / "deeper" / "best_genome.npz", residual_layers=depth + 2)
    genome, config = stage_start(single, matter_brain_config())
    assert config.residual_layers == genome["layer_gate"].shape[0] == depth + 2
    with pytest.raises(ValueError, match="cannot remove"):
        stage_start(replace(single, residual_layers=depth), matter_brain_config())
    with pytest.raises(ValueError, match="residual_layers"):
        _run(tmp_path / "wrong", replace(args, gens=2, resume_population=path, residual_layers=depth + 1))


def test_transfer_can_add_value_weights_but_resume_preserves_learning_settings_and_wiring(tmp_path):
    base = RunOptions(pop=4, seed=7, gens=1, elites=2, mut_std=0.1, eval_every=1)
    original, cfg, _ = _run(tmp_path / "before", base)
    path = tmp_path / "before" / "population.npz"
    args = replace(base, init_population=path, td_value=True, plastic_layers=True)
    transferred, after, _ = _run(tmp_path / "after", args)
    assert after == replace(cfg, td_value=True, plastic_layers=True)
    assert not transferred["td_w0"].any() and transferred["td_log_eta"].shape == (4,)
    _equal(transferred["conn_mask"], original["conn_mask"])
    saved = tmp_path / "after" / "population.npz"
    resume = replace(base, resume_population=saved, gens=2)
    assert _run(tmp_path / "again", resume)[1] == after
    for field in ("td_value", "plastic_layers"):
        with pytest.raises(ValueError, match=f"Changed {field}"):
            stage_start(replace(resume, **{field: False}), matter_brain_config())


def test_new_dense_population_can_resume_without_repeating_the_initial_connection_count(tmp_path):
    args = RunOptions(pop=4, seed=7, gens=1, elites=2, mut_std=0.1, eval_every=1, plastic_layers=True, init_conns=3328)
    genes, config, _ = _run(tmp_path / "start", args)
    assert genes["conn_mask"][:, -13:].all()
    path = tmp_path / "start" / "population.npz"
    resume = replace(args, gens=2, resume_population=path, plastic_layers=None, init_conns=None)
    assert _run(tmp_path / "resume", resume)[1] == config


def test_camera_transfer_starts_with_neutral_weights_and_resume_keeps_the_layout(tmp_path):
    args = RunOptions(pop=4, seed=7, gens=1, elites=2, mut_std=0.1, eval_every=1, camera=False)
    local, cfg, _ = _run(tmp_path / "start", args)
    start = tmp_path / "start" / "population.npz"
    camera = replace(args, camera=True, init_population=start)
    expanded, new, _ = _run(tmp_path / "expanded", camera)
    assert new == replace(cfg, camera=True)
    assert expanded["camera_filters"].shape == (4, 8, 5)
    assert not torch.equal(expanded["camera_filters"][0], expanded["camera_filters"][1])
    assert torch.equal(expanded["input_w"][:, :, :201], local["input_w"])
    assert not expanded["input_w"][:, :, 201:].any()
    with pytest.raises(ValueError, match="Changed camera"):
        _run(tmp_path / "resume", replace(args, camera=True, gens=2, resume_population=start))
    with pytest.raises(ValueError, match="cannot remove"):
        _run(tmp_path / "shrink", replace(args, init_population=tmp_path / "expanded" / "population.npz"))


def test_inherit_decay_follows_the_population(tmp_path):
    args = RunOptions(pop=4, seed=7, gens=1, elites=2, mut_std=0.1, eval_every=1)
    off, plain, _ = _run(tmp_path / "off", args)
    assert not plain.inherit_decay
    # A new run can change the setting of a saved population, and its genomes stay the same.
    start = replace(args, init_population=tmp_path / "off" / "population.npz", inherit_decay=True)
    on, config, _ = _run(tmp_path / "on", start)
    assert config == replace(plain, inherit_decay=True)
    _equal(off, on)
    control = replace(args, init_population=tmp_path / "on" / "population.npz")
    assert _run(tmp_path / "same", control)[1] == config
    assert _run(tmp_path / "control", replace(control, inherit_decay=False))[1] == plain


@pytest.mark.parametrize("saved", [False, True])
def test_resume_keeps_the_saved_inherit_decay(tmp_path, saved):
    args = RunOptions(pop=4, seed=7, gens=1, elites=2, mut_std=0.1, eval_every=1, inherit_decay=saved)
    _run(tmp_path / "first", args)
    resume = replace(args, gens=2, resume_population=tmp_path / "first" / "population.npz")
    with pytest.raises(ValueError, match="inherit_decay"):
        _run(tmp_path / "wrong", replace(resume, inherit_decay=not saved))
    for name, asked in {"unset": None, "same": saved}.items():
        assert _run(tmp_path / name, replace(resume, inherit_decay=asked))[1].inherit_decay is saved


def test_resume_accepts_an_archive_from_before_inherit_decay(tmp_path):
    args = RunOptions(pop=4, seed=7, gens=1, elites=2, mut_std=0.1, eval_every=1)
    _run(tmp_path / "new", args)
    with np.load(tmp_path / "new" / "population.npz") as data:
        arrays = dict(data)
    meta = json.loads(str(arrays["meta_json"]))
    del meta["brain_config"]["GROW_INHERIT_DECAY"], meta["metadata"]["arguments"]["inherit_decay"]
    old = tmp_path / "old.npz"
    np.savez(old, **{**arrays, "meta_json": np.asarray(json.dumps(meta))})
    resume = replace(args, gens=2, resume_population=old)
    assert not _run(tmp_path / "resumed", resume)[1].inherit_decay
    with pytest.raises(ValueError, match="inherit_decay"):
        _run(tmp_path / "wrong", replace(resume, inherit_decay=True))


def test_inherit_decay_of_a_saved_genome(tmp_path):
    args = RunOptions(pop=4, seed=7, gens=1, elites=2, mut_std=0.1, eval_every=1, inherit_decay=True)
    _run(tmp_path, args)
    warm = replace(args, init_genome=tmp_path / "best_genome.npz")
    for asked, used in ((None, True), (True, True), (False, False)):
        assert stage_start(replace(warm, inherit_decay=asked), matter_brain_config())[1].inherit_decay is used


def test_resume_keeps_the_mutation_effect_limit(tmp_path):
    """Archives from before the option do not list it, and they ran without a limit."""
    args = RunOptions(pop=4, seed=7, gens=1, elites=2, mut_std=0.1, eval_every=1)
    genomes, config, state = _run(tmp_path / "old", args)
    del state["arguments"]["mutation_effect"]
    resume = replace(args, gens=2, resume_population=save_genome(tmp_path / "older.npz", genomes, config, state))
    _run(tmp_path / "same", resume)
    with pytest.raises(ValueError, match="mutation_effect"):
        _run(tmp_path / "wrong", replace(resume, mutation_effect=0.5))
