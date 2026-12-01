"""The headless trainer on CPU with a tiny food world. Needs JaxLife."""

import json
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import pytest  # noqa: E402

pytest.importorskip("world.world", reason="JaxLife is not importable; run scripts/link_jaxlife.sh")

from evolutionary_neural_networks import snapshot  # noqa: E402
from evolutionary_neural_networks.train.__main__ import parse_args  # noqa: E402
from evolutionary_neural_networks.train.loop import TrainOptions, train  # noqa: E402
from evolutionary_neural_networks.world.cli import world_from_args  # noqa: E402

TINY = ["--num-agents", "16", "--map-size", "16", "--brains", "mlp=0.5,greedy=0.5", "--seed", "3"]


def _rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_train_logs_snapshots_and_scores(tmp_path) -> None:
    setup = world_from_args(parse_args(TINY))
    opts = TrainOptions(steps=20, chunk=8, snapshot_every=12, bench_seeds=2, bench_agents=2, bench_steps=20)
    lines = []
    res = train(setup, tmp_path, opts, out=lines.append)

    assert (res["start"], res["end"], res["interrupted"]) == (0, 20, False)
    assert [p.rsplit("/", 1)[1] for p in res["snapshots"]] == ["step00000012.pkl", "step00000020.pkl"]
    rows = _rows(tmp_path / "metrics.jsonl")
    assert [r["step"] for r in rows if "event" not in r] == [8, 12, 20]  # chunks stop at the snapshot step
    assert "count_mlp" in rows[1] and rows[-1]["event"] == "stop"
    curve = _rows(tmp_path / "bench.jsonl")
    assert [r["step"] for r in curve] == [12, 20]
    assert curve[0]["skill_greedy"] is not None and curve[0]["skill_random"] == 0.0

    # Continue from the last snapshot: the step count carries on and the log is appended.
    args = parse_args(TINY + ["--load", res["snapshots"][-1]])
    more = train(world_from_args(args), tmp_path, TrainOptions(steps=4, chunk=8, bench_seeds=0), out=lines.append)
    assert (more["start"], more["end"]) == (20, 24)
    data = snapshot.load(more["snapshots"][-1])
    assert data["meta"] == {"step": 24, "seed": 3} and data["brain_types"] == ["mlp", "greedy"]


def test_food_decay_option() -> None:
    from evolutionary_neural_networks.bench.arena import arena_config

    setup = world_from_args(parse_args(TINY + ["--food-decay", "0.02"]))
    assert setup.config["FOOD_DECAY"] == 0.02
    assert arena_config(setup.config)["FOOD_DECAY"] == 0.0  # food-v1 stays without decay
    with pytest.raises(ValueError, match="food-decay"):
        world_from_args(parse_args(TINY + ["--food-decay", "1.5"]))


def test_mutation_size_option() -> None:
    assert world_from_args(parse_args(TINY)).config["MUTATION_STD"] == 0.01
    assert world_from_args(parse_args(TINY + ["--mut-std", "0.03"])).config["MUTATION_STD"] == 0.03
