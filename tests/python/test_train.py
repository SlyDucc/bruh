"""The headless trainer on CPU with a tiny food world. Needs JaxLife."""

import json
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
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


def test_train_stop_row_reports_current_step_after_crash(tmp_path, monkeypatch) -> None:
    """A crash mid-run still writes the stop row with the last completed step, not the start step."""
    from evolutionary_neural_networks.world import stepper

    real_make_chunk = stepper.make_chunk
    calls = {"n": 0}

    def flaky_make_chunk(world, brain_types):
        run_chunk = real_make_chunk(world, brain_types)

        def crashing_chunk(state, n):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("boom")
            return run_chunk(state, n)

        return crashing_chunk

    monkeypatch.setattr(stepper, "make_chunk", flaky_make_chunk)
    setup = world_from_args(parse_args(TINY))
    opts = TrainOptions(steps=20, chunk=8, snapshot_every=100, bench_seeds=0)
    with pytest.raises(RuntimeError, match="boom"):
        train(setup, tmp_path, opts, out=lambda _line: None)
    rows = _rows(tmp_path / "metrics.jsonl")
    assert rows[-1]["event"] == "stop" and rows[-1]["step"] == 8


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


def test_load_applies_given_food_options(tmp_path) -> None:
    """--load keeps the snapshot's config, except the food and reproduction options on the command line."""
    setup = world_from_args(parse_args(TINY + ["--food-decay", "0.002"]))
    path = snapshot.save(
        tmp_path / "s.pkl",
        setup.config,
        setup.brain_types,
        setup.world.initialize(jax.random.PRNGKey(0)),
        {"step": 0},
        setup.shares,
    )
    kept = world_from_args(parse_args(["--load", str(path), "--seed", "9"]))
    assert (
        kept.config["FOOD_DECAY"] == 0.002 and kept.config["FOOD_SPAWN_PER_STEP"] == setup.config["FOOD_SPAWN_PER_STEP"]
    )
    changed = world_from_args(
        parse_args(["--load", str(path), "--food-decay", "0.01", "--food-spawn", "2", "--reproduce-cost", "50"])
    )
    c = changed.config
    assert (c["FOOD_DECAY"], c["FOOD_SPAWN_PER_STEP"], c["REPRODUCE_COST"]) == (0.01, 2, 50.0)
    assert c["NUM_AGENTS"] == setup.config["NUM_AGENTS"] and changed.initial_state is not None
