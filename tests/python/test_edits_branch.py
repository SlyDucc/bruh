"""Branch recording tests for replay identity, message ablations, rank, and cursor control."""

import json
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("world.world", reason="JaxLife is not importable; run scripts/link_jaxlife.sh")

from edits_helpers import _config, _hash, _make_greedy_replay

from evolutionary_neural_networks.bench.arena import SEED_OFFSET, Arena  # noqa: E402
from evolutionary_neural_networks.bench.replay import ArenaReplay, record_replay, run_branch  # noqa: E402


@pytest.fixture(scope="module")
def greedy_replay():
    return _make_greedy_replay()


def test_recording_matches_the_benchmark_score(greedy_replay) -> None:
    arena, replay = greedy_replay
    rec = record_replay(replay, seed=3)
    k = arena.num_alive
    expected = np.asarray(arena._run_group(replay.group_of(3), jax.random.PRNGKey(SEED_OFFSET + 3))[0])
    np.testing.assert_allclose(rec["arrays"]["eat_gain"].sum(axis=0)[:k], expected, rtol=1e-5, atol=1e-4)
    assert rec["meta"]["seed"] == 3 and rec["arrays"]["food"].shape[0] == replay.steps + 1


def test_branch_with_food_everywhere_eats_more(greedy_replay) -> None:
    _, replay = greedy_replay
    size = replay.config["MAP_SIZE"]
    cells = [[x, y] for x in range(size) for y in range(size)]
    parent = record_replay(replay, seed=3)
    branch = run_branch(replay, 2, 7, [{"kind": "food", "step": 2, "cells": cells, "amount": 64.0}], parent_seed=3)
    assert float(branch["arrays"]["eat_gain"].sum()) > float(parent["arrays"]["eat_gain"].sum())
    np.testing.assert_array_equal(branch["arrays"]["food"][:2], parent["arrays"]["food"][:2])  # prefix is the parent
    assert branch["meta"]["parent_seed"] == 3 and branch["meta"]["start_step"] == 2 and branch["meta"]["seed"] == 7


def test_same_seed_and_edits_give_identical_arrays(greedy_replay) -> None:
    _, replay = greedy_replay
    edits = [
        {"kind": "food", "step": 1, "cells": [[0, 0], [1, 1]], "amount": 10.0},
        {"kind": "agent_energy", "step": 3, "agent": 0, "energy": 5.0},
    ]
    a = run_branch(replay, 1, 11, edits, parent_seed=3)
    b = run_branch(replay, 1, 11, list(reversed(edits)), parent_seed=3)  # the runner sorts edits by step
    assert _hash(a) == _hash(b)


def test_branch_rejects_edits_before_the_start(greedy_replay) -> None:
    _, replay = greedy_replay
    with pytest.raises(ValueError, match="before the branch start"):
        run_branch(replay, 5, 7, [{"kind": "food", "step": 1, "cells": [[0, 0]], "amount": 1.0}], parent_seed=3)
    with pytest.raises(ValueError, match="parent_seed"):
        run_branch(replay, 0, 7, [])
    with pytest.raises(ValueError, match="cannot rebuild"):
        run_branch(record_replay(replay, 3), 0, 7, [])


def test_branch_agent_add_and_ablation_zero_messages(greedy_replay) -> None:
    _, replay = greedy_replay
    added = run_branch(replay, 0, 7, [{"kind": "agent_add", "step": 0, "rank": 0, "cell": [1, 1]}], parent_seed=3)
    assert float(added["arrays"]["alive"][0].sum()) == replay.config["ARENA_NUM_ALIVE"] + 1
    with pytest.raises(ValueError, match="not in the parent group"):
        run_branch(replay, 0, 7, [{"kind": "agent_add", "step": 0, "rank": 9, "cell": [1, 1]}], parent_seed=3)

    zero = run_branch(replay, 0, 7, [{"kind": "ablation", "step": 0, "messages": "zero"}], parent_seed=3)
    assert float(np.abs(zero["arrays"]["other_message"]).max()) == 0.0
    assert zero["meta"]["branch_config"]["messages"] == "zero"


def test_msg_zero_wrap_zeroes_received_observations(greedy_replay) -> None:
    """The causal half of the ablation: collect_obs under the wrap reports no received messages."""
    from evolutionary_neural_networks.bench.replay import _wrap_messages

    _, replay = greedy_replay
    ws = replay.make_state(3)
    a = ws.agent_states
    ws = ws.replace(agent_states=a.replace(other_message=jnp.full_like(a.other_message, 3.0)))
    own = jax.tree.map(lambda x: x[0], ws.agent_states)
    restore = _wrap_messages(replay.world, replay.config, replay.brain_types, "zero")
    try:
        obs, _ = replay.world.agent.collect_obs(own, 0, ws)
    finally:
        restore()
    cfg = replay.config
    self_off = 4 + int(cfg["ACTION_REP_SIZE"]) + int(cfg["ID_SIZE"])
    other_off = self_off + int(cfg["MESSAGE_SIZE"])
    assert float(np.abs(np.asarray(obs.agents[:, self_off:other_off])).max()) == 0.0


@pytest.fixture(scope="module")
def mlp_replay():
    """A clonal MLP coop ArenaReplay (4 alive, social actions) with a preset nonzero other_message.

    The MLP brain flattens the whole observation, so the received-message segment of obs.self and the
    neighbours' sent-message segment of obs.agents both reach it; the preset (as in the zero-wrap test
    above) makes the prefix leak observable in positions. The state also carries nonzero self_messages
    after the first step, which the zero wrap also zeroes in obs.agents.
    """
    steps = 16
    arena = Arena(_config(), ("mlp",), steps=steps, benchmark="coop-v1")
    template = arena.template(jax.random.PRNGKey(0))
    genome = arena.genome("mlp", template)
    k = arena.num_alive
    group = jax.tree.map(lambda x: jnp.stack([x] * k), genome)
    config, world = arena.config, arena.world

    @jax.jit
    def init(key, grp):
        ws = world.initialize(key)
        a = ws.agent_states
        n = a.alive.shape[0]
        alive = jnp.arange(n) < k
        idx = jnp.minimum(jnp.arange(n), k - 1)
        a = a.replace(
            alive=alive,
            energy=jnp.where(alive, config["INITIAL_ENERGY"], 0.0),
            genome_params=jax.tree.map(lambda x: x[idx], grp),
        )
        return ws.replace(agent_states=a, t=jnp.int32(ws.t))

    def make_state(seed):
        ws = init(jax.random.PRNGKey(SEED_OFFSET + int(seed)), group)
        a = ws.agent_states
        return ws.replace(agent_states=a.replace(other_message=jnp.full_like(a.other_message, 3.0)))

    replay = ArenaReplay(
        config=config,
        world=world,
        brain_types=arena.names,
        benchmark="coop-v1",
        steps=steps,
        group_mode="clonal",
        ranks_of=lambda seed: [0] * k,
        make_state=make_state,
        group_of=lambda seed: group,
        arena=arena,
        brain="mlp",
    )
    return arena, replay


def test_branch_messages_zero_prefix_matches_parent_mlp(mlp_replay) -> None:
    """Regression: the messages ablation must not leak into the branch prefix before start_step."""
    _, replay = mlp_replay
    parent = record_replay(replay, seed=3)
    assert float(np.abs(parent["arrays"]["other_message"]).max()) > 0.0  # the nonzero fixture
    branch = run_branch(replay, 5, 7, [], parent_seed=3, branch_config={"messages": "zero"})
    for key in ("pos_x", "pos_y", "energy"):
        np.testing.assert_array_equal(branch["arrays"][key][:5], parent["arrays"][key][:5])
    assert float(np.abs(branch["arrays"]["other_message"][5:]).max()) == 0.0  # the ablation did apply after


def test_msg_shuffle_wrap_permutes_received_messages(greedy_replay) -> None:
    """Shuffle permutes the received segment in obs.self across agents; zero and off-mode are unchanged."""
    from evolutionary_neural_networks.bench.replay import _wrap_messages

    _, replay = greedy_replay
    cfg = replay.config
    ws = replay.make_state(3)
    a = ws.agent_states
    n, ch = a.other_message.shape
    distinct = (np.arange(n * ch).reshape(n, ch) % 97 + 1).astype(np.float32) + np.arange(n)[:, None] * 1000.0
    ws = ws.replace(agent_states=a.replace(other_message=jnp.asarray(distinct)))
    self_off = 4 + int(cfg["ACTION_REP_SIZE"]) + int(cfg["ID_SIZE"])
    other_off = self_off + int(cfg["MESSAGE_SIZE"])

    def segment(idx, ws_):
        own = jax.tree.map(lambda x: x[idx], ws_.agent_states)
        obs, _ = replay.world.agent.collect_obs(own, idx, ws_)
        return np.asarray(obs.self[other_off : other_off + ch])

    plain = segment(0, ws)
    restore = _wrap_messages(replay.world, cfg, replay.brain_types, "shuffle")
    try:
        shuffled_rows = np.stack([segment(i, ws) for i in range(n)])
    finally:
        restore()
    assert not np.array_equal(shuffled_rows[0], plain)  # the received segment actually changes
    np.testing.assert_array_equal(np.sort(shuffled_rows, axis=0), np.sort(distinct, axis=0))  # a permutation

    ws_zero = ws.replace(
        agent_states=ws.agent_states.replace(other_message=jnp.zeros_like(ws.agent_states.other_message))
    )
    restore = _wrap_messages(replay.world, cfg, replay.brain_types, "shuffle")
    try:
        assert float(np.abs(segment(0, ws_zero)).max()) == 0.0  # zero messages stay zero
    finally:
        restore()
    orig = replay.world.agent.collect_obs
    restore = _wrap_messages(replay.world, cfg, replay.brain_types, "off")
    assert replay.world.agent.collect_obs is orig  # off installs nothing
    restore()
    restore = _wrap_messages(replay.world, cfg, replay.brain_types, None)
    assert replay.world.agent.collect_obs is orig  # None is off
    restore()


def test_record_replay_meta_carries_rank(greedy_replay) -> None:
    import dataclasses

    _, replay = greedy_replay
    rec = record_replay(dataclasses.replace(replay, rank=1), seed=3, steps=3)
    assert rec["meta"]["rank"] == 1


def test_resolve_rank_fallback_order() -> None:
    from evolutionary_neural_networks.dashboard.replays import _resolve_rank

    assert _resolve_rank({"rank": 1}, {"rank": 2}, "x-r9-s3.npz") == 1
    assert _resolve_rank({}, {"rank": 2}, "x-r9-s3.npz") == 2
    assert _resolve_rank({}, {}, "x-r9-s3.npz") == 9
    assert _resolve_rank(None, None, "plain.npz") == 0


def test_child_main_resolves_rank_from_parent_meta(tmp_path, monkeypatch) -> None:
    """The branch child must build the parent arena at the parent_meta rank, not the npz/filename rank."""
    import evolutionary_neural_networks.bench.replay as bench_replay
    import evolutionary_neural_networks.dashboard.replays as dash_replays

    record = tmp_path / "genomes-r9-s3.npz"
    meta = {"benchmark": "food-v1", "steps": 4, "seed": 3, "group_mode": "clonal"}
    with open(record, "wb") as f:
        np.savez(f, meta=np.array(json.dumps(meta)), food=np.zeros((5, 2), np.float32))
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"edits": [], "branch_config": {}, "parent_meta": {**meta, "rank": 1}}))
    captured = {}

    def fake_arena_replay(genome, rank=0, **kwargs):
        captured["rank"] = rank
        return object()

    def fake_run_branch(replay, start, seed, edits, parent_seed=None, branch_config=None):
        captured["parent_seed"] = parent_seed
        return {"meta": {"edits": [], "branch_config": {}}, "arrays": {"food": np.zeros((5, 2), np.float32)}}

    monkeypatch.setattr(bench_replay, "arena_replay", fake_arena_replay)
    monkeypatch.setattr(bench_replay, "run_branch", fake_run_branch)
    monkeypatch.setattr(bench_replay, "save_replay", lambda path, recording: path)
    rc = dash_replays._child_main(
        [
            "run-branch",
            "--genome",
            "g.npz",
            "--record",
            str(record),
            "--out",
            str(tmp_path / "b1-s7-x"),
            "--start-step",
            "1",
            "--seed",
            "7",
            "--edits",
            str(spec),
        ]
    )
    assert rc == 0 and captured["rank"] == 1 and captured["parent_seed"] == 3
    stored = json.loads((tmp_path / "b1-s7-x.json").read_text())
    assert stored["cursor"] == 1


def test_branch_cursor_control_and_apply_edits(tmp_path) -> None:
    """Direct Replays control: step advances the cursor, pause keeps it, apply_edits recomputes and keeps it."""
    from evolutionary_neural_networks.dashboard.replays import Replays

    run_dir = tmp_path / "runs" / "r1" / "replays"
    run_dir.mkdir(parents=True)
    meta = {"benchmark": "food-v1", "steps": 4, "seed": 3, "group_mode": "clonal", "brain_types": ["mlp"]}
    with open(run_dir / "parent-r1-s3.npz", "wb") as f:
        np.savez(f, meta=np.array(json.dumps(meta)), food=np.zeros((5, 32, 32), np.float32))
    captured = []

    def fake(meta_, edits, start, seed, config):
        captured.append(dict(meta_))
        total = float(sum(e.get("amount", 0.0) for e in edits))
        arrays = {"food": np.full((5, 32, 32), total, np.float32), "alive": np.ones((5, 2), np.float32)}
        return {
            "meta": {**meta_, "parent_seed": meta_["seed"], "start_step": start, "seed": seed, "edits": edits},
            "arrays": arrays,
        }

    rp = Replays(tmp_path / "runs", tmp_path, run_branch_fn=fake)
    bid = rp.create_branch(
        "r1", "parent-r1-s3.npz", 1, 7, [{"kind": "food", "step": 1, "cells": [[0, 0]], "amount": 5.0}]
    )
    assert captured[-1]["rank"] == 1  # resolved from the -r1- file name into the child spec meta
    branches = run_dir / "branches"
    assert float(np.load(branches / f"{bid}.npz")["food"][0, 0, 0]) == 5.0
    assert rp.state("r1", bid)["cursor"] == 1
    assert rp.control("r1", bid, "step", n=2)["state"]["cursor"] == 3
    assert rp.control("r1", bid, "pause")["state"]["cursor"] == 3
    out = rp.control("r1", bid, "apply_edits", [{"kind": "food", "step": 2, "cells": [[1, 1]], "amount": 5.0}])
    assert out["state"]["cursor"] == 3 and len(out["state"]["edits"]) == 2
    assert float(np.load(branches / f"{out['id']}.npz")["food"][0, 0, 0]) == 10.0  # recomputed with both edits
    assert rp.control("r1", out["id"], "play")["state"]["cursor"] == 4
    assert rp.control("r1", out["id"], "step", n=99)["state"]["cursor"] == 4
    with pytest.raises(ValueError, match="step count"):
        rp.control("r1", out["id"], "step", n=-1)
