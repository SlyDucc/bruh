"""Check per-step action changes, retention across generations and online scoring on fresh maps."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import (
    checkpoint,
    climate,
    continual,
    credit,
    diversity,
    fit,
    lineage,
    memory,
    online,
    policy,
    rollout,
    seasonal,
    steering,
)
from evolutionary_neural_networks.scenarios.foraging.actions import AIMS, KINDS, MOVES, SIGNALS
from evolutionary_neural_networks.scenarios.foraging.policy import LOCAL, Layout
from evolutionary_neural_networks.scenarios.foraging.voice import WIDTH, Voice


def _agent():
    agent = checkpoint.initialize(131)
    return replace(
        agent,
        lifetime_rate=0.6,
        voice=Voice(torch.zeros(WIDTH)),
        credit_rule=credit.initial(agent.weights, "energy"),
        steering=torch.zeros(steering.WIDTH),
    )


def test_eligibility_learns_the_chosen_action_even_before_death_and_stops_afterwards():
    layout = Layout(8, continual.COMMON.shared + 3)
    delta = torch.zeros((2, continual.COMMON.size))
    prior = continual.History(delta, torch.zeros_like(delta), torch.zeros(2, dtype=torch.int32))
    inputs = torch.zeros((1, 2, layout.projected + layout.shared + LOCAL + 3))
    inputs[..., layout.projected] = 1
    inputs[..., -3:] = torch.tensor([2, 3, 0])
    inputs[..., layout.projected + continual.SENSES] = 123
    rule = torch.zeros(2, credit.ENERGY_WIDTH)
    rewards = torch.tensor([[75.0, -75.0]])
    first = continual._learn(prior, inputs, layout, rule, rewards, torch.tensor([[True, True]]), 150)
    assert first.count.tolist() == [1, 1]
    left, right = continual.expand(first.delta, layout)
    torch.testing.assert_close(left, -right)
    value, motor, tool = layout.split(left)
    assert not value.any() and motor[2, 0] > 0 and tool[0, 0] > 0
    assert not motor[:, continual.SENSES : continual.SENSES + 3].any()
    assert not tool[:, continual.SENSES : continual.SENSES + 3].any()
    second = continual._learn(first, inputs, layout, rule, rewards, torch.tensor([[False, True]]), 150)
    assert second.count.tolist() == [1, 2]
    assert torch.equal(second.delta[0], first.delta[0])
    assert not torch.equal(second.delta[1], first.delta[1])


def test_repeated_costs_and_gains():
    # Opposite energy changes on identical features should cancel, regardless of the private forecast.
    agent = _agent()
    layout = agent.policy.layout
    before = SimpleNamespace(bodies=SimpleNamespace(alive=torch.tensor([[True, True]])))
    delta = torch.zeros((2, continual.COMMON.size))
    history = continual.History(delta, torch.zeros_like(delta), torch.zeros(2, dtype=torch.int32))
    inputs = torch.zeros((1, 2, layout.projected + layout.shared + LOCAL + 3))
    inputs[..., layout.projected] = 1
    inputs[..., -3:] = torch.tensor([6, 1, 0])
    for values in ((-8, -8), (8, -8)):
        before.brain_carry = {"continual": history}
        after = SimpleNamespace(
            last_reward_delta=torch.tensor([values], dtype=torch.float32),
            brain_carry={"action_credit": SimpleNamespace(modulation=torch.ones(2))},
            replace=lambda **kwargs: SimpleNamespace(**kwargs),
        )
        result = continual.learn(before, after, inputs, agent, 150)
        history = result.brain_carry["continual"]
    assert history.count.tolist() == [2, 2]
    assert not history.delta[0].any()
    _, motor, tool = continual.COMMON.split(history.delta[1])
    expected = (-16.0 / 150) * agent.credit_rule[0].sigmoid() / 3
    torch.testing.assert_close(motor[6, 0], expected)
    torch.testing.assert_close(tool[0, 0], expected)


def test_chosen_action_score_follows_signed_energy_even_after_an_unrelated_trace():
    choices = torch.cartesian_prod(
        torch.arange(2 * len(MOVES)), torch.arange(1 + (KINDS - 1) * len(AIMS)), torch.arange(len(SIGNALS))
    )
    rng = torch.Generator().manual_seed(1237)
    layout = Layout(256, continual.COMMON.shared + 27)
    for commands in choices.split(64):
        commands = commands.repeat_interleave(3, dim=0)
        n = len(commands)
        inputs = torch.randn(n, layout.projected + layout.shared + LOCAL + 3, generator=rng)
        inputs[:, ::7] = 0
        inputs[:, layout.projected + layout.shared - 1] = 1
        inputs[:, -3:] = commands
        rate = torch.randn(n, credit.ENERGY_WIDTH, generator=rng)
        trace = torch.randn(n, continual.COMMON.size, generator=rng)
        before = continual.History(torch.zeros_like(trace), trace, torch.ones(n, dtype=torch.int32))
        change = torch.tensor([-55.0, 0.0, 72.0]).repeat(n // 3)
        after = continual._learn(before, inputs, layout, rate, change, torch.ones(n, dtype=torch.bool), 150)
        effective = continual.expand(after.delta, layout)
        score = (fit.design(inputs, layout) * effective).sum(-1)
        target = rate[:, 0].sigmoid() * (change / 150)
        torch.testing.assert_close(score, target, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(score.sign(), change.sign(), atol=0, rtol=0)


def test_unselected_lives_change_incumbent_and_archive_without_copying_their_inherited_weights(tmp_path):
    agent = _agent()
    archive = diversity.Archive({(0,): diversity.Elite(agent, 1, 1, 20.0)})
    batch = continual.Batch()
    for n, changed in [(2, False), (6, True)]:
        # Only the last body in the losing population has nonzero private learning.
        delta = torch.zeros(n, continual.COMMON.size)
        motor = steering.start(torch.zeros(n // 2, 2))
        if changed:
            delta[-1, 0] = 4
            motor.weights[-1, 1, 0, 0] = -0.5
        history = continual.History(delta, torch.zeros_like(delta), torch.arange(1, n + 1))
        batch.add(SimpleNamespace(brain_carry={"continual": history, "motor": motor}))
    row = {}
    args = seasonal.parse_args(["--start", "s", "--out", str(tmp_path), "--continual"])
    stream = online.Stream(args)
    stream.scores.record(1, "training", [11, 12, 13, 14], [10, 15, 30, 20])
    updated = stream.retain(agent, archive, batch, row, 24)
    assert row["learning"]["bodies"] == 8 and row["learning"]["steps"] == 24
    assert updated.policy.layout.split(updated.weights).motor[0, 0] == 0.5
    assert updated.steering[0] == -0.5 / 8
    assert torch.equal(updated.weights, archive.entries[(0,)].agent.weights)
    assert torch.equal(updated.steering, archive.entries[(0,)].agent.steering)
    assert not agent.weights.any() and not agent.steering.any()
    with pytest.raises(ValueError, match="fresh maps"):
        stream.retain(agent, archive, batch, row, 24)
    with pytest.raises(ValueError, match="No lives"):
        batch.finish()


def test_inherited_fraction_keeps_all_transition_counts_and_leaves_the_private_change_intact():
    action = torch.tensor([-3.0, 4.0])
    motor = torch.tensor([1.0, -0.5])
    update = continual.Change(action, motor, 61, 8)
    shared = update.scaled(0.5)
    assert torch.equal(shared.action, torch.tensor([-1.5, 2.0]))
    assert torch.equal(shared.steering, torch.tensor([0.5, -0.25]))
    assert (shared.steps, shared.bodies) == (61, 8)
    assert update.scaled(1.0) is update
    assert torch.equal(update.action, torch.tensor([-3.0, 4.0]))
    assert torch.equal(update.steering, torch.tensor([1.0, -0.5]))
    assert replace(update, steering=None).scaled(0.25).steering is None
    for fraction in (0, -1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="positive fraction"):
            update.scaled(fraction)


def test_next_decision_uses_the_last_live_update_even_while_recording(monkeypatch):
    agent = _agent()
    reads, changes = [], []
    choose, learn = type(agent.policy).choose, continual.learn

    def observe(policy, obs, old, updated, memory, weights, *args, **kwargs):
        reads.append(weights.clone())
        return choose(policy, obs, old, updated, memory, weights, *args, **kwargs)

    def record(before, after, inputs, current, capacity):
        state = learn(before, after, inputs, current, capacity)
        changes.append(state.brain_carry["continual"].delta.clone())
        return state

    monkeypatch.setattr(type(agent.policy), "choose", observe)
    monkeypatch.setattr(continual, "learn", record)
    batch = continual.Batch()
    trial = climate.Trial(climate.Climate(8), years=1)
    data = climate.collect(agent, trial, 118, 1, record=True, detail=False, learning=batch)
    assert len(reads) == len(changes) == 8
    assert not reads[0].any() and changes[0].abs().max() > 0
    for row, change in zip(reads[1:], changes[:-1], strict=True):
        torch.testing.assert_close(row, continual.expand(change, agent.policy.layout))
    update = batch.finish()
    assert update.steps == data["track"][..., 5].sum()
    torch.testing.assert_close(update.action, changes[-1].mean(0))


@pytest.mark.slow
def test_cuda_decisions_preserve_the_command_and_learning_inputs(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    compile_kernel = policy.cuda_kernel
    compared = []

    def checked(function, **options):
        fused = compile_kernel(function, **options)

        def compare(*args):
            result = fused(*args)
            torch.testing.assert_close(result, function(*args), rtol=0, atol=0)
            compared.append(result[0].shape[:-1])
            return result

        return compare

    monkeypatch.setattr(policy, "cuda_kernel", checked)
    with torch.no_grad(), torch.device("cuda"):
        family = lineage.Family.sample(_agent(), 35, 3)
        batch = continual.Batch()
        trial = climate.Trial(climate.Climate(8), years=1, explore=0.3)
        data = lineage.simulate(family, trial, 73, 2, record=True, learning=batch)
        change = batch.finish()
        assert change.steps == data["track"][..., 5].sum()
        assert compared == [(6, 2)] * 8

        monkeypatch.setattr(policy, "cuda_kernel", compile_kernel)
        monkeypatch.setattr(lineage, "can_share_projection", lambda *_: False)
        monkeypatch.setattr(rollout, "kernel_for", lambda _, fn: fn)
        monkeypatch.setattr(memory, "kernel_for", lambda _, fn: fn)
        monkeypatch.setattr(continual, "apply", lambda w, d, layout: w + continual.expand(d, layout))
        reference = lineage.simulate(family, trial, 73, 2, record=True, learning=batch)
        expected = batch.finish()
        for key in data:
            np.testing.assert_array_equal(data[key], reference[key])
        torch.testing.assert_close(change.action, expected.action, rtol=0, atol=0)
        torch.testing.assert_close(change.steering, expected.steering, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("rows", [216, 864])
def test_cuda_updates_preserve_every_column_in_full_and_partial_batches(rows):
    layout = Layout(256, continual.COMMON.shared + 77)
    rng = torch.Generator(device="cuda").manual_seed(29)
    weights = torch.randn(rows, layout.size, device="cuda", generator=rng)
    delta = torch.randn(rows, continual.COMMON.size, device="cuda", generator=rng)
    assert torch.equal(continual.apply(weights, delta, layout), weights + continual.expand(delta, layout))


def test_parallel_lives_match_individual_updates_including_both_agents():
    agent = _agent()
    trial = climate.Trial(climate.Climate(8), years=1, explore=1.0)
    family = lineage.Family.sample(agent, 35, 3)
    batch = continual.Batch()
    outcomes = lineage.simulate(family, trial, 73, 2, record=True, learning=batch)
    change = batch.finish()
    each = []
    for slot in range(3):
        data = climate.collect(family.member(slot), trial, 73, 2, record=True, detail=False, learning=batch)
        np.testing.assert_array_equal(data["track"], outcomes["track"][:, slot])
        each.append(batch.finish())
    assert change.steps == sum(c.steps for c in each)
    assert change.bodies == sum(c.bodies for c in each) == 12
    assert change.steering is not None and change.steering.abs().max() > 0
    torch.testing.assert_close(change.action, torch.stack([c.action for c in each]).mean(0))
    torch.testing.assert_close(change.steering, torch.stack([c.steering for c in each]).mean(0))
    changed = change.family(family)
    for i in range(3):
        updated = change.agent(family.member(i))
        torch.testing.assert_close(changed.member(i).weights, updated.weights)
        torch.testing.assert_close(changed.member(i).steering, updated.steering)


def test_online_evaluation_carries_weights_forward_and_never_rewinds(tmp_path, monkeypatch):
    source, out = tmp_path / "source", tmp_path / "out"
    checkpoint.save(source, _agent(), 0)
    argv = [
        "--start",
        str(source),
        "--out",
        str(out),
        "--continual",
        "--generations",
        "2",
        "--every",
        "1",
        "--period",
        "8",
        "--years",
        "1",
        "--worlds",
        "2",
        "--validation",
        "2",
        "--holdout",
        "2",
        "--children",
        "1",
    ]
    args = seasonal.parse_args(argv)
    assert args.fresh_archive and args.archive_worlds == 0
    parents = []
    original = seasonal._generation

    def train(parent, *args, **kwargs):
        parents.append(parent)
        return original(parent, *args, **kwargs)

    monkeypatch.setattr(seasonal, "_generation", train)
    info = seasonal.fit(args, argv)
    assert "best" not in info and info["checkpoint"] == "final/after"
    for i, parent in enumerate(parents):
        path = out / f"g{i:04d}"
        starting = checkpoint.initialize(0, path)
        ending = checkpoint.initialize(0, path / "after")
        assert not torch.equal(starting.weights, ending.weights)
        assert torch.equal(parent.weights, ending.weights)
        assert torch.equal(parent.steering, ending.steering)
    expected = checkpoint.initialize(0, out / "g0002/after")
    last = checkpoint.initialize(0, out / "final")
    assert torch.equal(expected.weights, last.weights)
    assert not torch.equal(last.weights, checkpoint.initialize(0, out / info["checkpoint"]).weights)
    for i in range(3):
        path = out / f"g{i:04d}/seasonal"
        metadata = json.loads((path / "manifest.json").read_text())
        assert metadata["online"] and metadata["seed"] == args.validation_start + 2 * i
    rows = [json.loads(line) for line in (out / "history.jsonl").read_text().splitlines()]
    assert all(row["learning"]["steps"] == 64 for row in rows)
    capacity = rows[-1]["capacity"]
    assert capacity["hidden_selected"] == int(last.genome["node_mask"][: last.brain.h_max].sum())
    assert capacity["synapses_selected"] == int(last.genome["conn_mask"].sum())
    assert info["online_final"]["learning"]["steps"] == 32
    _check_map_scores(out, args, rows, info["online_final"])
    with pytest.raises(SystemExit):
        seasonal.parse_args([*argv, "--holdout-start", str(args.validation_start + 5)])


def _check_map_scores(out, args, history, final):
    log = [json.loads(line) for line in (out / "online.jsonl").read_text().splitlines()]
    assert len({event["seed"] for event in log}) == len(log) == 12
    assert [r["phase"] for r in log[::2]] == ["validation", "training"] * 2 + ["validation", "final"]
    for i, row in enumerate(history):
        events = log[4 * i + 2 : 4 * i + 4]
        assert [r["seed"] for r in events] == [args.train_start + 2 * i, args.train_start + 2 * i + 1]
        assert np.mean([r["reserve"] for r in events]) == row["mean"][0] == row["incoming_reserve"]
        assert row["online_maps"] == 4 * (i + 1)
        assert row["online_reserve"] == pytest.approx(np.mean([r["reserve"] for r in log[: row["online_maps"]]]))
    for event in log:
        if event["phase"] == "training":
            continue
        label = "final" if event["phase"] == "final" else f"g{event['generation']:04d}"
        with np.load(out / label / "seasonal/live.npz") as data:
            track = data["track"][data["seeds"] == event["seed"]]
        assert len(track) == 1
        energy = track[..., 9] * track[..., 11]
        assert event["reserve"] == pytest.approx(energy.mean(dtype=np.float64) * 100 / 150)
    assert final["online_maps"] == 12
    assert final["online_reserve"] == pytest.approx(np.mean([r["reserve"] for r in log]))


def test_continuing_from_post_evaluation_weights_uses_new_maps_in_all_phases(tmp_path):
    start = tmp_path / "first"
    checkpoint.save(start, _agent(), 0)
    earlier = set()
    for index in range(2):
        out = tmp_path / f"run-{index}"
        args = seasonal.parse_args(
            [
                "--start",
                str(start),
                "--out",
                str(out),
                "--continual",
                "--period",
                "8",
                "--years",
                "1",
                "--worlds",
                "2",
                "--children",
                "1",
                "--generations",
                "1",
                "--validation",
                "2",
                "--holdout",
                "2",
            ]
        )
        info = seasonal.fit(args, [])
        start = out / info["checkpoint"]
        events = [json.loads(line) for line in (out / "online.jsonl").read_text().splitlines()]
        seeds = {event["seed"] for event in events}
        assert len(seeds) == len(events) == 8
        assert seeds.isdisjoint(earlier)
        cursor = json.loads((start / "stream.json").read_text())
        assert cursor == {"next_seed": max(seeds) + 1, "maps": len(earlier) + 8}
        validation = json.loads((out / "validation.json").read_text())
        first = validation[0]["learning"]
        assert first["total_maps"] == len(earlier) + 2
        assert first["fraction"] == pytest.approx((2 / (len(earlier) + 2)) ** 0.5)
        assert info["online_final"]["learning"]["fraction"] == pytest.approx((2 / (len(earlier) + 8)) ** 0.5)
        earlier.update(seeds)
