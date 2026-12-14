"""Stage runs keep history, checkpoints, and summaries in separate directories."""

import time
from argparse import Namespace

import numpy as np
import pytest

from evolutionary_neural_networks.brains.io import matter_brain_config
from evolutionary_neural_networks.scenarios.stage_runner import (
    CheckpointOutcome,
    resolve_out_dir,
    run_stage_loop,
    write_summary,
)


def _run(path, seed, no_write=False):
    args = Namespace(out_dir=path, no_write=no_write, seed=seed, gens=1, eval_every=1, elites=1, mut_std=0)
    directory = resolve_out_dir(args)
    run_stage_loop(
        args=args,
        brain_cfg=matter_brain_config(),
        mutate_fn=None,
        genomes={"node_mask": np.ones((1, 2)), "conn_mask": np.ones((1, 2, 3))},
        out_dir=directory,
        started=time.perf_counter(),
        train_step=lambda *_: (np.array([1]), {"seed": seed}),
        evaluate_best=lambda *_: CheckpointOutcome({}, (1,), {}, {"seed": seed}),
        format_row=str,
        h_max=1,
        n_out=1,
    )
    write_summary(directory, {"seed": seed})


def test_second_run_preserves_all_results(tmp_path):
    _run(tmp_path, 1)
    original = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert original.keys() == {"history.jsonl", "best_genome.npz", "summary.json"}
    with pytest.raises(FileExistsError, match="--out-dir"):
        _run(tmp_path, 2)
    _run(tmp_path, 3, no_write=True)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == original


@pytest.mark.parametrize("name", ["history.jsonl", "best_genome.npz", "summary.json"])
def test_partial_run_also_blocks_writes(tmp_path, name):
    (tmp_path / name).write_bytes(b"original")
    with pytest.raises(FileExistsError, match=name):
        _run(tmp_path, 2)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {name: b"original"}


def test_no_write_skips_directory_creation(tmp_path):
    _run(tmp_path / "unused", 1, no_write=True)
    assert not (tmp_path / "unused").exists()
