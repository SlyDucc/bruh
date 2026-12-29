"""Stage runs keep history, checkpoints, and summaries in separate directories."""

import time
from argparse import Namespace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.scenarios.runner import result_writer, run_record
from evolutionary_neural_networks.scenarios.runner.result_writer import FileResultWriter
from evolutionary_neural_networks.scenarios.runner.stage_runner import (
    CheckpointOutcome,
    RunOptions,
    run_stage_loop,
)


def _run(path, seed, no_write=False):
    args = Namespace(out_dir=path, no_write=no_write, seed=seed, gens=1, eval_every=1, elites=1, mut_std=0)
    writer = FileResultWriter(args, "stage1")
    _loop(writer, seed)
    writer.write_summary({"seed": seed}, matter_brain_config(residual_layers=0, projection_width=0))


def _loop(writer, seed):
    run_stage_loop(
        args=RunOptions(seed=seed, gens=1, eval_every=1, elites=1, mut_std=0),
        brain_cfg=matter_brain_config(residual_layers=0, projection_width=0),
        mutate_fn=None,
        genomes={"node_mask": torch.ones((1, 2)), "conn_mask": torch.ones((1, 2, 3))},
        writer=writer,
        started=time.perf_counter(),
        train_step=lambda *_: (np.array([1]), {"seed": seed}),
        evaluate_best=lambda *_: CheckpointOutcome({}, (1,), {}, {"seed": seed}),
        format_row=str,
        h_max=1,
        n_out=1,
    )


def test_second_run_preserves_all_results(tmp_path):
    _run(tmp_path, 1)
    original = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert original.keys() == {"history.jsonl", "best_genome.npz", "last_genome.npz", "population.npz", "summary.json"}
    with pytest.raises(FileExistsError, match="--out-dir"):
        _run(tmp_path, 2)
    _run(tmp_path, 3, no_write=True)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == original


@pytest.mark.parametrize(
    "name", ["history.jsonl", "best_genome.npz", "last_genome.npz", "population.npz", "summary.json"]
)
def test_partial_run_also_blocks_writes(tmp_path, name):
    (tmp_path / name).write_bytes(b"original")
    with pytest.raises(FileExistsError, match=name):
        _run(tmp_path, 2)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {name: b"original"}


def test_no_write_skips_directory_creation(tmp_path):
    _run(tmp_path / "unused", 1, no_write=True)
    assert not (tmp_path / "unused").exists()


def test_interruption_preserves_improvement(tmp_path):
    from evolutionary_neural_networks.brains.genome_io import load_genome

    class Interrupted(FileResultWriter):
        def append_row(self, row):
            raise InterruptedError

    writer = Interrupted(Namespace(out_dir=tmp_path, no_write=False), "stage1")
    with pytest.raises(InterruptedError):
        _loop(writer, 7)
    genome, config, metadata = load_genome(tmp_path / "best_genome.npz")
    assert metadata == {"seed": 7}
    assert config == matter_brain_config(residual_layers=0, projection_width=0)
    np.testing.assert_array_equal(genome["node_mask"], torch.ones(2))
    assert not (tmp_path / "summary.json").exists()


def test_in_memory_writer_observes_improvement_before_history():
    events = []

    class MemoryWriter:
        def reserve(self):
            events.append("reserve")

        def save_checkpoint(self, genome, config, metadata):
            events.append(metadata)

        def save_final(self, *args):
            events.append("final")

        def append_row(self, row):
            events.append(row["gen"])

        def write_summary(self, summary, config):
            events.append(summary)

    _loop(MemoryWriter(), 8)
    assert events == ["reserve", {"seed": 8}, 0, "final"]


def test_only_one_of_two_runs_claims_the_history(tmp_path, monkeypatch):
    """Two runs that start together can both find an empty folder."""
    monkeypatch.setattr(result_writer, "_refuse_used", lambda out_dir: None)
    _loop(FileResultWriter(Namespace(out_dir=tmp_path, no_write=False), "stage1"), 1)
    original = (tmp_path / "history.jsonl").read_bytes()
    with pytest.raises(FileExistsError):
        _loop(FileResultWriter(Namespace(out_dir=tmp_path, no_write=False), "stage1"), 2)
    assert (tmp_path / "history.jsonl").read_bytes() == original


def test_a_new_run_replaces_the_record_of_a_run_that_stopped_in_setup(tmp_path):
    for seed in (1, 2):
        run_record.announce(tmp_path, {"seed": seed}).close()
        assert run_record.read(tmp_path)["seed"] == seed
