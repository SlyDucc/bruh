"""Shared search builder for the evolution-search test modules."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import pytest  # noqa: E402

pytest.importorskip("world.world", reason="JaxLife is not importable; run scripts/link_jaxlife.sh")

import json  # noqa: E402

from evolutionary_neural_networks import snapshot  # noqa: E402
from evolutionary_neural_networks.bench.arena import SEED_OFFSET  # noqa: E402
from evolutionary_neural_networks.es import __main__ as es_main  # noqa: E402
from evolutionary_neural_networks.es import runner as es_runner  # noqa: E402
from evolutionary_neural_networks.es.search import (  # noqa: E402
    VAL_SEED_START,
    ArenaSearch,
    rows,
    train_seed_start,
)
from evolutionary_neural_networks.world.config import food_world_config  # noqa: E402


def _make_search():
    return ArenaSearch(food_world_config(num_agents=16, map_size=16), "hebbian", steps=8, batch=4)


def _cli_log_and_genome_setup(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(es_runner, "source_config", lambda args: food_world_config(num_agents=16, map_size=16))
    out = tmp_path / "es"
    argv = ["--population", "4", "--elites", "2", "--seeds", "2", "--generations", "2", "--steps", "8"]
    argv += ["--batch", "4", "--bench-every", "1", "--bench-seeds", "2", "--bench-top", "2", "--out", str(out)]
    assert es_main.main(argv) == 0
    rows_log = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    assert len(rows_log) == 2
    assert "skill_rank0" in rows_log[0] and "bench_skill_top" not in rows_log[0]
    assert "food_rank0" in rows_log[0] and "share_top" in rows_log[0] and "val_forager" in rows_log[0]
    assert "skill_best" in rows_log[-1] and "skill_top_learning_off" in rows_log[-1]
    assert "food_top_learning_off" in rows_log[-1] and "share_top_learning_off" in rows_log[-1]
    assert "bench_food_rank0" in rows_log[-1] and "bench_share_top" in rows_log[-1] and "bench_forager" in rows_log[-1]
    assert "bench_skill_rank0" in rows_log[-1] and "bench_skill_top" in rows_log[-1]
    assert "bench_skill_top_learning_off" in rows_log[-1]
    data = snapshot.load_genomes(out / "genomes.npz")
    assert data["brain_types"] == ["hebbian"] and len(data["agents"]) == 2
    assert data["meta"]["generation"] == 1 and data["config"]["NUM_AGENTS"] == data["config"]["MAP_SIZE"] == 16
    assert data["meta"]["next_train_seed"] == train_seed_start(0) + 4
    assert data["meta"]["seeds"] == [SEED_OFFSET, SEED_OFFSET + 1]
    assert data["meta"]["val_seeds"] == [SEED_OFFSET + VAL_SEED_START, SEED_OFFSET + VAL_SEED_START + 1]
    assert rows(data["genome_params"]["params"]["hebbian"]) == 2
    assert (out / "genomes-best.npz").exists()
