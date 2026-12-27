"""Check what the stage loop hands to the evaluator, the writer, and the summary."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.runner import stage_runner
from evolutionary_neural_networks.scenarios.runner.stage_runner import (
    CheckpointOutcome,
    RunOptions,
    StageSpec,
    run_stage,
    run_stage_loop,
)

STEADY = [0.9, 0.1, 0.8, 0.2]  # Genome 0 leads each generation, so the memory mode reuses its evaluation.


class _Writer:
    """Keep what the loop writes."""

    def __init__(self):
        self.rows, self.final, self.summary = [], None, None
        self.append_row = self.rows.append
        self.announce = self.reserve = lambda: None
        self.save_checkpoint = lambda *args: None

    def save_final(self, champion, genomes, config, metadata, state):
        self.final = (champion, metadata, state)

    def write_summary(self, summary, config):
        self.summary = summary


def _genomes(outputs=1):
    neurons = 2 + outputs
    return {
        "tag": torch.arange(4.0),
        "node_mask": torch.ones((4, neurons)),
        "conn_mask": torch.ones((4, neurons, neurons + 1)),
    }


def _loop(evaluated, scores=STEADY, genomes=None, capacity=None, n_out=1, **options):
    writer = _Writer()
    args = RunOptions(**{"seed": 0, "gens": 3, "eval_every": 1, "elites": 2, "mut_std": 0.0, "pop": 4, **options})
    result = run_stage_loop(
        args=args,
        brain_cfg=SimpleNamespace(hidden_max=2),
        mutate_fn=lambda key, genome, std: {**genome, "tag": genome["tag"] + 100},
        genomes=genomes or _genomes(n_out),
        writer=writer,
        started=0.0,
        train_step=lambda gen, genomes: (np.array(scores), {}),
        evaluate_best=lambda gen, best, genomes: (
            evaluated.append(gen),
            CheckpointOutcome({}, (float(gen == 1),), None, {"gen": gen}),
        )[1],
        format_row=str,
        h_max=2,
        n_out=n_out,
        capacity=capacity,
    )
    return result, writer


def test_a_reused_evaluation_keeps_the_final_generation_in_the_last_checkpoint():
    evaluated = []
    _result, writer = _loop(evaluated, selection="memory")
    assert evaluated == [0]
    assert writer.final[1]["gen"] == writer.final[2]["gen"] == 2


def test_the_result_names_the_best_genome_in_its_population():
    result, _writer = _loop([], scores=[0.1, 0.2, 0.9, 0.3])
    assert (result.best_gen, result.best_idx) == (1, 2)
    assert result.best_genomes["tag"][2] == result.best_single["tag"]


def test_growth_evaluates_an_unchanged_candidate_again():
    """A wider brain changes the rollout, so the score of the old layout no longer counts as measured."""

    class Capacity:
        config, streak, slots = SimpleNamespace(hidden_max=2), 1, 48

        def prepare(self, genomes):
            self.config = SimpleNamespace(hidden_max=self.config.hidden_max + (len(evaluated) == 1))
            return genomes

        def observe(self, row):
            pass

    evaluated = []
    _result, writer = _loop(evaluated, selection="memory", capacity=Capacity())
    assert evaluated == [0, 1]
    assert (writer.final[2]["capacity_streak"], writer.final[2]["sparse_slots"]) == (1, 48)


def test_the_loop_draws_new_mutations_each_generation(monkeypatch):
    seen = []
    advance = stage_runner.Evolution.advance
    monkeypatch.setattr(
        stage_runner.Evolution, "advance", lambda self, gen, *args: seen.append(gen) or advance(self, gen, *args)
    )
    _loop([])
    assert seen == [0, 1]


def test_the_uncertainty_penalty_reaches_the_selection(monkeypatch):
    seen = []
    make = stage_runner.make_selection
    monkeypatch.setattr(stage_runner, "make_selection", lambda *args, **kw: seen.append(kw) or make(*args, **kw))
    _loop([], selection="memory", lcb_weight=0.4)
    assert seen == [{"lcb_weight": 0.4}]


def test_capacity_rows_use_the_output_count_of_the_stage():
    _result, writer = _loop([], n_out=3)
    assert writer.rows[0]["hidden_max"] == 2


def test_a_final_champion_with_a_dead_output_is_not_saved():
    """The final champion can score below the best checkpoint, so the check at each new best does not see it."""
    genomes = _genomes()
    genomes["node_mask"][0, -1] = 0
    writer = _Writer()
    scores = iter(([0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]))
    with pytest.raises(RuntimeError, match="masked output"):
        run_stage_loop(
            args=RunOptions(seed=0, gens=2, eval_every=1, elites=4, mut_std=0.0, pop=4),
            brain_cfg=None,
            mutate_fn=lambda key, genome, std: genome,
            genomes=genomes,
            writer=writer,
            started=0.0,
            train_step=lambda gen, genomes: (np.array(next(scores)), {}),
            evaluate_best=lambda gen, *_: CheckpointOutcome({}, (-gen,), None, {}),
            format_row=str,
            h_max=2,
            n_out=1,
        )
    assert writer.final is None


def test_the_summary_reads_the_finalized_result():
    context = SimpleNamespace(genomes=_genomes(), mutate=lambda key, genome, std: genome, brain_cfg=None, h_max=2)
    spec = StageSpec(
        name="stage1",
        setup=lambda args: context,
        train_step=lambda ctx, gen, genomes: (np.array(STEADY), {}),
        evaluate_best=lambda ctx, gen, *_: CheckpointOutcome({}, (gen,), None, {}),
        format_row=str,
        finalize=lambda ctx, result, writer: "finalized",
        build_summary=lambda ctx, result, started: ({"result": result}, "done"),
        n_out=1,
    )
    writer = _Writer()
    run_stage(spec, RunOptions(seed=0, gens=1, eval_every=1, elites=2, mut_std=0.0, pop=4), writer)
    assert writer.summary == {"result": "finalized"}


def test_mutation_options_reach_the_mutator(monkeypatch):
    seen = {}
    monkeypatch.setattr(stage_runner, "make_mutator", lambda config, **options: seen.update(options))
    monkeypatch.setattr(stage_runner, "initial_population", lambda *args: None)
    args = SimpleNamespace(pop=4, seed=0, mut_std=0.1, scale_connections=True, mutation_effect=0.5)
    stage_runner.stage_context(args, None, SimpleNamespace(hidden_max=2), None, probe="probe")
    assert seen == {"scale_connections": True, "effect": 0.5, "probe": "probe"}
