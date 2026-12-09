"""World edits, branch recording/running, and the branch HTTP endpoints (ADR 0008 section 6, slice 1)."""

import hashlib
import json
import os
import threading
import urllib.error
import urllib.request

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("world.world", reason="JaxLife is not importable; run scripts/link_jaxlife.sh")

from evolutionary_neural_networks.bench.arena import SEED_OFFSET, Arena  # noqa: E402
from evolutionary_neural_networks.bench.edits import apply_edit, validate_edit  # noqa: E402
from evolutionary_neural_networks.bench.replay import ArenaReplay, record_replay, run_branch  # noqa: E402
from evolutionary_neural_networks.world.config import WATER_MOVE_COST, food_world_config  # noqa: E402
from evolutionary_neural_networks.world.setup import build_world  # noqa: E402


def _config():
    return food_world_config(num_agents=16, map_size=16, seed=0)


@pytest.fixture(scope="module")
def world_and_state():
    world = build_world(_config(), food=True, shares={"mlp": 0.5, "greedy": 0.5})
    return world, world.initialize(jax.random.PRNGKey(0))


def _with_food(ws, x, y, amount):
    energy = ws.terrain.energy_amt.at[x, y].set(amount)
    return ws.replace(terrain=ws.terrain.replace(energy_amt=energy))


def test_food_edit_clamps_and_never_goes_negative(world_and_state) -> None:
    _, ws = world_and_state
    cfg = _config()
    ws = _with_food(ws, 2, 3, 60.0)
    out = apply_edit(ws, {"kind": "food", "cells": [[2, 3]], "amount": 100.0}, cfg)
    assert float(out.terrain.energy_amt[2, 3]) == cfg["FOOD_MAX_PER_CELL"] == 64.0
    out = apply_edit(ws, {"kind": "food", "cells": [[2, 3]], "amount": -1000.0}, cfg)
    assert float(out.terrain.energy_amt[2, 3]) == 0.0
    assert float(ws.terrain.energy_amt[2, 3]) == 60.0  # the input state is untouched (pure)


def test_erase_clears_food_and_cue(world_and_state) -> None:
    _, ws = world_and_state
    ws = _with_food(ws, 1, 1, 20.0).replace(
        terrain=ws.terrain.replace(energy_gain=ws.terrain.energy_gain.at[1, 1].set(2.0))
    )
    out = apply_edit(ws, {"kind": "erase", "cells": [[1, 1]]}, _config())
    assert float(out.terrain.energy_amt[1, 1]) == 0.0 and float(out.terrain.energy_gain[1, 1]) == 0.0


def test_no_food_on_water_and_no_agent_on_water(world_and_state) -> None:
    _, ws = world_and_state
    terrain = ws.terrain.replace(move_cost=ws.terrain.move_cost.at[3, 3].set(WATER_MOVE_COST))
    ws = ws.replace(terrain=terrain)
    out = apply_edit(ws, {"kind": "food", "cells": [[3, 3]], "amount": 50.0}, _config())
    assert float(out.terrain.energy_amt[3, 3]) == 0.0
    with pytest.raises(ValueError, match="water"):
        apply_edit(ws, {"kind": "agent_move", "agent": 0, "cell": [3, 3]}, _config())
    with pytest.raises(ValueError, match="water"):
        apply_edit(ws, {"kind": "agent_add", "rank": 0, "cell": [3, 3], "genome": {}}, _config())


def test_agent_move_delete_and_energy(world_and_state) -> None:
    _, ws = world_and_state
    cfg = _config()
    cell = cfg["CELL_SIZE"]
    out = apply_edit(ws, {"kind": "agent_move", "agent": 1, "cell": [2, 5]}, cfg)
    assert float(out.agent_states.pos_x[1]) == 2.5 * cell and float(out.agent_states.pos_y[1]) == 5.5 * cell
    out = apply_edit(out, {"kind": "agent_energy", "agent": 1, "energy": -4.0}, cfg)
    assert float(out.agent_states.energy[1]) == 0.0 and not bool(out.agent_states.alive[1])
    out = apply_edit(ws, {"kind": "agent_delete", "agent": 2}, cfg)
    assert not bool(out.agent_states.alive[2]) and float(out.agent_states.energy[2]) == 0.0
    with pytest.raises(ValueError, match="does not exist"):
        apply_edit(ws, {"kind": "agent_move", "agent": 999, "cell": [0, 0]}, cfg)


def test_agent_add_fills_a_dead_slot_with_the_given_genome(world_and_state) -> None:
    _, ws = world_and_state
    cfg = _config()
    genome = jax.tree.map(lambda x: x[0], ws.agent_states.genome_params)
    dead = apply_edit(ws, {"kind": "agent_delete", "agent": 5}, cfg)
    out = apply_edit(dead, {"kind": "agent_add", "rank": 3, "slot": 5, "cell": [4, 4], "genome": genome}, cfg)
    assert bool(out.agent_states.alive[5]) and float(out.agent_states.energy[5]) == cfg["INITIAL_ENERGY"]
    assert float(out.agent_states.pos_x[5]) == 4.5 * cfg["CELL_SIZE"]
    moved = jax.tree.map(lambda x: np.asarray(x[5]), out.agent_states.genome_params)
    genome_np = jax.tree.map(lambda x: np.asarray(x), genome)
    for a, b in zip(jax.tree.leaves(moved), jax.tree.leaves(genome_np), strict=True):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError, match="genome"):
        apply_edit(dead, {"kind": "agent_add", "rank": 3, "cell": [4, 4]}, cfg)


def test_unknown_and_malformed_edits_raise(world_and_state) -> None:
    _, ws = world_and_state
    cfg = _config()
    with pytest.raises(ValueError, match="unknown edit kind"):
        apply_edit(ws, {"kind": "teleport"}, cfg)
    with pytest.raises(ValueError, match="unknown edit kind"):
        validate_edit({"kind": "teleport"})
    with pytest.raises(ValueError, match="outside"):
        apply_edit(ws, {"kind": "food", "cells": [[99, 0]], "amount": 1.0}, cfg)
    with pytest.raises(ValueError, match="amount"):
        validate_edit({"kind": "food", "cells": [[0, 0]]})
    with pytest.raises(ValueError, match="messages"):
        validate_edit({"kind": "ablation", "messages": "loud"})
    out = apply_edit(ws, {"kind": "ablation", "step": 1, "messages": "zero"}, cfg)
    assert float(out.terrain.energy_amt.sum()) == float(ws.terrain.energy_amt.sum())  # a flag, not a mutation


@pytest.fixture(scope="module")
def greedy_replay():
    """A clonal greedy ArenaReplay built the way bench.replay.arena_replay builds one (seed = SEED_OFFSET + s)."""
    steps = 40
    arena = Arena(_config(), ("greedy",), steps=steps, benchmark="food-v1")
    template = arena.template(jax.random.PRNGKey(0))
    genome = arena.genome("greedy", template)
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

    replay = ArenaReplay(
        config=config,
        world=world,
        brain_types=arena.names,
        benchmark="food-v1",
        steps=steps,
        group_mode="clonal",
        ranks_of=lambda seed: [0] * k,
        make_state=lambda seed: init(jax.random.PRNGKey(SEED_OFFSET + int(seed)), group),
        group_of=lambda seed: group,
    )
    return arena, replay


def _hash(recording) -> str:
    h = hashlib.sha256()
    for k in sorted(recording["arrays"]):
        h.update(k.encode())
        h.update(np.ascontiguousarray(recording["arrays"][k]).tobytes())
    return h.hexdigest()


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


# ----- dashboard branch endpoints (fake runner: the HTTP layer only, no JAX job) -----


def _request(port, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", data=data, headers=headers, method="POST" if data is not None else "GET"
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"null")


@pytest.fixture
def branch_server(tmp_path):
    from evolutionary_neural_networks.dashboard.experiments import Experiments
    from evolutionary_neural_networks.dashboard.replays import Replays
    from evolutionary_neural_networks.dashboard.runs import Runs
    from evolutionary_neural_networks.dashboard.server import DashboardServer

    (tmp_path / "pyproject.toml").write_text("")
    run = tmp_path / "runs" / "r1" / "replays"
    run.mkdir(parents=True)
    meta = {
        "benchmark": "food-v1",
        "steps": 4,
        "seed": 3,
        "rank": 0,
        "group_mode": "clonal",
        "brain_types": ["mlp"],
        "config": {"MAP_SIZE": 32},
    }
    with open(run / "parent.npz", "wb") as f:
        np.savez(f, meta=np.array(json.dumps(meta)), food=np.zeros((5, 32, 32), np.float32))

    def fake(meta, edits, start, seed, config):
        arrays = {"food": np.zeros((5, 32, 32), np.float32), "alive": np.ones((5, 2), np.float32)}
        return {
            "meta": {**meta, "parent_seed": meta["seed"], "start_step": start, "seed": seed, "edits": edits},
            "arrays": arrays,
        }

    runs = Runs(tmp_path / "runs", tmp_path)
    server = DashboardServer(
        ("127.0.0.1", 0),
        tmp_path,
        runs,
        Experiments(tmp_path / "experiments"),
        replays=Replays(tmp_path / "runs", tmp_path, run_branch_fn=fake),
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1], tmp_path / "runs" / "r1"
    server.shutdown()
    server.server_close()


def test_branch_endpoints(branch_server) -> None:
    port, run_dir = branch_server
    status, out = _request(
        port,
        "/api/runs/r1/replays/parent.npz/branch",
        {"step": 1, "seed": 7, "edits": [{"kind": "food", "step": 1, "cells": [[0, 0]], "amount": 5.0}]},
    )
    assert status == 200 and out["id"].startswith("b1-s7-")
    assert (run_dir / "replays" / "branches" / f"{out['id']}.json").is_file()

    status, state = _request(port, f"/api/runs/r1/branches/{out['id']}/state")
    assert status == 200 and state["parent"] == "parent.npz" and state["start_step"] == 1 and state["seed"] == 7
    assert state["edits"][0]["kind"] == "food" and state["arrays"]["food"] == [5, 32, 32]

    status, out2 = _request(port, f"/api/runs/r1/branches/{out['id']}/control", {"action": "pause"})
    assert status == 200 and out2["state"]["id"] == out["id"]  # slice 1: the branch already ran to the end
    status, out3 = _request(
        port,
        f"/api/runs/r1/branches/{out['id']}/control",
        {"action": "apply_edits", "edits": [{"kind": "erase", "step": 2, "cells": [[1, 1]]}]},
    )
    assert status == 200 and out3["id"] != out["id"] and len(out3["state"]["edits"]) == 2

    assert (
        _request(port, "/api/runs/r1/replays/parent.npz/branch", {"step": 0, "seed": 1, "edits": [{"kind": "nope"}]})[0]
        == 400
    )
    assert _request(port, "/api/runs/ghost/replays/parent.npz/branch", {"step": 0, "seed": 1})[0] == 404
    assert _request(port, f"/api/runs/r1/branches/{out['id']}/control", {"action": "rewind"})[0] == 400
    assert _request(port, "/api/runs/r1/branches/b0-s0-absent/state")[0] == 404
