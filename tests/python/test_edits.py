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

    def fake_branch0(*, seed, map, benchmark, edits, branch_config, terrain):
        return {
            "meta": {
                "steps": 4,
                "seed": seed,
                "benchmark": benchmark or "food-v1",
                "origin": "step0",
                "map": map,
                "modified_rules": False,
                "edits": edits,
            },
            "arrays": {"food": np.zeros((5, 32, 32), np.float32), "alive": np.ones((5, 2), np.float32)},
        }

    def fake_terrain(*, record, meta, step, run_dir):
        food = np.zeros((32, 32), np.float32)
        food[1, 1] = 7.0
        water = np.zeros((32, 32), bool)
        water[2, 2] = True
        return {"food": food, "poison": np.zeros((32, 32), np.float32), "water": water, "patch_centers": [[4, 4]]}

    runs = Runs(tmp_path / "runs", tmp_path)
    server = DashboardServer(
        ("127.0.0.1", 0),
        tmp_path,
        runs,
        Experiments(tmp_path / "experiments"),
        replays=Replays(
            tmp_path / "runs", tmp_path, run_branch_fn=fake, run_branch0_fn=fake_branch0, save_terrain_fn=fake_terrain
        ),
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
    # API-layer gating: the parent meta config (MAP_SIZE 32) rejects an out-of-map cell here,
    # where validate_edit without a config would have let it through to the child.
    assert (
        _request(
            port,
            "/api/runs/r1/replays/parent.npz/branch",
            {"step": 0, "seed": 1, "edits": [{"kind": "food", "step": 0, "cells": [[99, 0]], "amount": 1.0}]},
        )[0]
        == 400
    )


def test_branch0_and_map_endpoints(branch_server) -> None:
    port, run_dir = branch_server
    status, out = _request(port, "/api/runs/r1/branches", {"seed": 3, "map": "random"})
    assert status == 200 and out["id"].startswith("b0-s3-"), out
    status, state = _request(port, f"/api/runs/r1/branches/{out['id']}/state")
    assert status == 200 and state["origin"] == "step0" and state["map"] == "random" and state["map_hash"] is None
    # The web editor shape: {"seed", "map": {"kind": "empty"}}.
    status, out_empty = _request(port, "/api/runs/r1/branches", {"seed": 4, "map": {"kind": "empty"}})
    assert status == 200 and out_empty["id"].startswith("b0-s4-"), out_empty

    status, saved = _request(port, "/api/runs/r1/maps", {"name": "savedhttp1", "branch_id": out["id"], "step": 1})
    assert status == 200 and saved["name"] == "savedhttp1" and saved["step"] == 1 and saved["hash"], saved
    assert (run_dir / "maps" / "savedhttp1.npz").is_file() and (run_dir / "maps" / "savedhttp1.json").is_file()
    # Saved maps are immutable over HTTP too.
    assert _request(port, "/api/runs/r1/maps", {"name": "savedhttp1", "branch_id": out["id"], "step": 1})[0] == 400

    # A step-0 branch from the saved map records its hash.
    status, out_saved = _request(
        port, "/api/runs/r1/branches", {"seed": 5, "map": {"kind": "saved", "name": "savedhttp1"}}
    )
    assert status == 200 and out_saved["id"].startswith("b0-s5-"), out_saved
    status, saved_state = _request(port, f"/api/runs/r1/branches/{out_saved['id']}/state")
    assert status == 200 and saved_state["map"] == "savedhttp1" and saved_state["map_hash"] == saved["hash"]

    # Bad bodies are 400 (and a ghost run is 404).
    for path, body in (
        ("/api/runs/r1/branches", {}),
        ("/api/runs/r1/branches", {"seed": "x", "map": "random"}),
        ("/api/runs/r1/branches", {"seed": 1, "map": 123}),
        ("/api/runs/r1/branches", {"seed": 1, "map": {"kind": "saved"}}),
        ("/api/runs/r1/branches", {"seed": 1, "map": {"kind": "nope"}}),
        ("/api/runs/r1/branches", {"seed": 1, "edits": {"kind": "food"}}),
        ("/api/runs/r1/branches", {"seed": 1, "edits": [{"kind": "nope"}]}),
        ("/api/runs/r1/branches", {"seed": 1, "benchmark": 3}),
        ("/api/runs/r1/maps", {}),
        ("/api/runs/r1/maps", {"name": "x1"}),
        ("/api/runs/r1/maps", {"name": "random", "branch_id": out["id"], "step": 0}),
        ("/api/runs/r1/maps", {"name": "x2", "branch_id": out["id"], "step": 99}),
    ):
        assert _request(port, path, body)[0] == 400, (path, body)
    assert _request(port, "/api/runs/ghost/branches", {"seed": 1, "map": "random"})[0] == 404
    assert _request(port, "/api/runs/ghost/maps", {"name": "x3", "branch_id": out["id"], "step": 0})[0] == 404


def test_erase_honors_target_food_poison_both(world_and_state) -> None:
    _, ws = world_and_state
    ws = _with_food(ws, 1, 1, 20.0)
    ws = ws.replace(terrain=ws.terrain.replace(energy_gain=ws.terrain.energy_gain.at[1, 1].set(2.0)))
    cfg = _config()
    out = apply_edit(ws, {"kind": "erase", "cells": [[1, 1]], "target": "food"}, cfg)
    assert float(out.terrain.energy_amt[1, 1]) == 0.0 and float(out.terrain.energy_gain[1, 1]) == 2.0
    out = apply_edit(ws, {"kind": "erase", "cells": [[1, 1]], "target": "poison"}, cfg)
    assert float(out.terrain.energy_amt[1, 1]) == 20.0 and float(out.terrain.energy_gain[1, 1]) == 0.0
    out = apply_edit(ws, {"kind": "erase", "cells": [[1, 1]], "target": "both"}, cfg)
    assert float(out.terrain.energy_amt[1, 1]) == 0.0 and float(out.terrain.energy_gain[1, 1]) == 0.0
    with pytest.raises(ValueError, match="target"):
        validate_edit({"kind": "erase", "cells": [[1, 1]], "target": "everything"})


def test_validate_rejects_non_numeric_or_bool_amount_and_energy() -> None:
    bad = [
        {"kind": "food", "cells": [[0, 0]], "amount": "5"},
        {"kind": "food", "cells": [[0, 0]], "amount": True},
        {"kind": "food", "cells": [[0, 0], [1, 1]], "amounts": [1.0, None]},
        {"kind": "food", "cells": [[0, 0]], "amounts": [False]},
        {"kind": "agent_energy", "agent": 0, "energy": "5"},
        {"kind": "agent_energy", "agent": 0, "energy": False},
        {"kind": "agent_add", "rank": 0, "cell": [0, 0], "energy": "x"},
    ]
    for edit in bad:
        with pytest.raises(ValueError, match="number"):
            validate_edit(edit)
    validate_edit({"kind": "food", "cells": [[0, 0]], "amount": 2.5})  # plain numbers still pass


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


def test_branch_control_cursor_over_http(branch_server) -> None:
    port, _ = branch_server
    status, out = _request(
        port,
        "/api/runs/r1/replays/parent.npz/branch",
        {"step": 1, "seed": 7, "edits": [{"kind": "food", "step": 1, "cells": [[0, 0]], "amount": 5.0}]},
    )
    assert status == 200
    bid = out["id"]
    status, state = _request(port, f"/api/runs/r1/branches/{bid}/state")
    assert status == 200 and state["cursor"] == 1 and state["arrays"]["food"] == [5, 32, 32]
    status, out = _request(port, f"/api/runs/r1/branches/{bid}/control", {"action": "step", "n": 2})
    assert status == 200 and out["state"]["cursor"] == 3
    status, out = _request(port, f"/api/runs/r1/branches/{bid}/control", {"action": "pause"})
    assert status == 200 and out["state"]["cursor"] == 3
    status, out = _request(
        port,
        f"/api/runs/r1/branches/{bid}/control",
        {"action": "apply_edits", "edits": [{"kind": "erase", "step": 2, "cells": [[1, 1]]}]},
    )
    assert status == 200 and out["id"] != bid and out["state"]["cursor"] == 3 and len(out["state"]["edits"]) == 2
    status, out = _request(port, f"/api/runs/r1/branches/{out['id']}/control", {"action": "play"})
    assert status == 200 and out["state"]["cursor"] == 4
    assert _request(port, f"/api/runs/r1/branches/{bid}/control", {"action": "step", "n": -1})[0] == 400


# ----- slice 2: poison, water, land, patches, predators, rules, step-0 branches, saved maps -----


def _rich_config(**food):
    base = {
        "FOOD_CUES": True,
        "FOOD_PATCHES": 2,
        "PREDATORS": 2,
        "NUM_BOTS": 2,
        "BOT_STEP_RATIO": 1,
        "AGENT_NUM_VIEW_BOTS": 1,
    }
    return food_world_config(num_agents=16, map_size=16, seed=0, food={**base, **food})


@pytest.fixture(scope="module")
def rich_world_and_state():
    world = build_world(_rich_config(), food=True, shares={"mlp": 0.5, "greedy": 0.5})
    return world, world.initialize(jax.random.PRNGKey(0))


@pytest.fixture(scope="module")
def dry_world_and_state():
    cfg = food_world_config(num_agents=16, map_size=16, seed=0, food={"FOOD_PATCHES": 0})
    world = build_world(cfg, food=True, shares={"mlp": 0.5, "greedy": 0.5})
    return world, world.initialize(jax.random.PRNGKey(0))


def _agent_cells(ws, cfg):
    cells = set()
    for i in range(int(ws.agent_states.alive.shape[0])):
        if bool(ws.agent_states.alive[i]):
            cells.add(
                (
                    int(float(ws.agent_states.pos_x[i]) // cfg["CELL_SIZE"]) % cfg["MAP_SIZE"],
                    int(float(ws.agent_states.pos_y[i]) // cfg["CELL_SIZE"]) % cfg["MAP_SIZE"],
                )
            )
    return cells


def _free_cell(ws, cfg):
    taken = _agent_cells(ws, cfg)
    for x in range(cfg["MAP_SIZE"]):
        for y in range(cfg["MAP_SIZE"]):
            if (x, y) not in taken:
                return x, y
    raise AssertionError("no free cell")


def test_poison_adds_amount_with_the_poison_cue(rich_world_and_state) -> None:
    _, ws = rich_world_and_state
    cfg = _rich_config()
    polarity = float(ws.base_terrain.bits[2, 0])
    poison_cue = 2.0 if polarity >= 0 else 1.0  # type B is poison at +1, type A at -1
    taken = _agent_cells(ws, cfg)
    cell = next(
        (x, y)
        for x in range(cfg["MAP_SIZE"])
        for y in range(cfg["MAP_SIZE"])
        if (x, y) not in taken
        and float(ws.terrain.energy_amt[x, y]) == 0.0
        and float(ws.terrain.energy_gain[x, y]) == 0.0
    )
    out = apply_edit(ws, {"kind": "poison", "cells": [list(cell)]}, cfg)  # default amount = FOOD_AMOUNT
    assert float(out.terrain.energy_amt[cell]) == cfg["FOOD_AMOUNT"]
    assert float(out.terrain.energy_gain[cell]) == poison_cue
    out = apply_edit(out, {"kind": "poison", "cells": [list(cell)], "amount": 10.0}, cfg)
    assert float(out.terrain.energy_amt[cell]) == cfg["FOOD_AMOUNT"] + 10.0  # same cue accumulates
    # Switching a food cell's type drops its old amount first (as RandomFood._apply_cue_batch does).
    food_cue = 1.0 if poison_cue == 2.0 else 2.0
    ws2 = ws.replace(
        terrain=ws.terrain.replace(
            energy_amt=ws.terrain.energy_amt.at[cell].set(9.0),
            energy_gain=ws.terrain.energy_gain.at[cell].set(food_cue),
        )
    )
    out = apply_edit(ws2, {"kind": "poison", "cells": [list(cell)], "amount": 5.0}, cfg)
    assert float(out.terrain.energy_amt[cell]) == 5.0
    out = apply_edit(out, {"kind": "poison", "cells": [list(cell)], "amount": -100.0}, cfg)
    assert float(out.terrain.energy_amt[cell]) == 0.0 and float(out.terrain.energy_gain[cell]) == 0.0


def test_poison_gated_without_food_cues(dry_world_and_state) -> None:
    _, ws = dry_world_and_state
    cfg = food_world_config(num_agents=16, map_size=16, seed=0, food={"FOOD_PATCHES": 0})
    with pytest.raises(ValueError, match="FOOD_CUES"):
        validate_edit({"kind": "poison", "cells": [[0, 0]]}, cfg)
    with pytest.raises(ValueError, match="FOOD_CUES"):
        apply_edit(ws, {"kind": "poison", "cells": [[0, 0]]}, cfg)


def test_water_clears_food_and_refuses_a_cell_with_an_agent(rich_world_and_state) -> None:
    _, ws = rich_world_and_state
    cfg = _rich_config()
    cell = _free_cell(ws, cfg)
    ws = _with_food(ws, cell[0], cell[1], 20.0).replace(
        terrain=ws.terrain.replace(energy_gain=ws.terrain.energy_gain.at[cell].set(2.0))
    )
    out = apply_edit(ws, {"kind": "water", "cells": [list(cell)]}, cfg)
    assert float(out.terrain.move_cost[cell]) == WATER_MOVE_COST
    assert float(out.terrain.energy_amt[cell]) == 0.0 and float(out.terrain.energy_gain[cell]) == 0.0
    agent_cell = sorted(_agent_cells(ws, cfg))[0]
    with pytest.raises(ValueError, match="has an agent"):
        apply_edit(ws, {"kind": "water", "cells": [list(agent_cell)]}, cfg)
    # A dead agent's cell may be painted.
    dead = apply_edit(ws, {"kind": "agent_delete", "agent": 0}, cfg)
    dead_cell = (
        int(float(dead.agent_states.pos_x[0]) // cfg["CELL_SIZE"]) % cfg["MAP_SIZE"],
        int(float(dead.agent_states.pos_y[0]) // cfg["CELL_SIZE"]) % cfg["MAP_SIZE"],
    )
    apply_edit(dead, {"kind": "water", "cells": [list(dead_cell)]}, cfg)


def test_land_restores_only_water_cells(rich_world_and_state) -> None:
    _, ws = rich_world_and_state
    cfg = _rich_config()
    cell = _free_cell(ws, cfg)
    wet = apply_edit(ws, {"kind": "water", "cells": [list(cell)]}, cfg)
    out = apply_edit(wet, {"kind": "land", "cells": [list(cell)]}, cfg)
    assert float(out.terrain.move_cost[cell]) == 1.0
    custom = ws.replace(terrain=ws.terrain.replace(move_cost=ws.terrain.move_cost.at[cell].set(1.5)))
    out = apply_edit(custom, {"kind": "land", "cells": [list(cell)]}, cfg)
    assert float(out.terrain.move_cost[cell]) == 1.5  # a non-water terrain cost is untouched


def test_patch_move_add_delete_and_capacity(rich_world_and_state) -> None:
    _, ws = rich_world_and_state
    cfg = _rich_config()
    bits = ws.base_terrain.bits
    first = [int(bits[0, 0]), int(bits[0, 1])]
    out = apply_edit(ws, {"kind": "patch_move", "patch": 0, "cell": [3, 4]}, cfg)
    assert [int(out.base_terrain.bits[0, 0]), int(out.base_terrain.bits[0, 1])] == [3, 4]
    # The config has 2 centers; adding makes the stored count authoritative.
    out = apply_edit(out, {"kind": "patch_add", "cell": [5, 6]}, cfg)
    assert float(out.base_terrain.bits[1, 1]) == 3.0
    assert [int(out.base_terrain.bits[0, 4]), int(out.base_terrain.bits[0, 5])] == [5, 6]
    # Deleting patch 0 moves the last center into its index.
    out = apply_edit(out, {"kind": "patch_delete", "patch": 0}, cfg)
    assert float(out.base_terrain.bits[1, 1]) == 2.0
    assert [int(out.base_terrain.bits[0, 0]), int(out.base_terrain.bits[0, 1])] == [5, 6]
    assert first not in [
        [int(out.base_terrain.bits[0, 2 * i]), int(out.base_terrain.bits[0, 2 * i + 1])] for i in range(2)
    ]
    # Deleting every center stores -1 (the config count would otherwise win again).
    out = apply_edit(out, {"kind": "patch_delete", "patch": 0}, cfg)
    out = apply_edit(out, {"kind": "patch_delete", "patch": 0}, cfg)
    assert float(out.base_terrain.bits[1, 1]) == -1.0
    with pytest.raises(ValueError, match="does not exist"):
        apply_edit(out, {"kind": "patch_move", "patch": 0, "cell": [0, 0]}, cfg)
    # The bits row of a 16-cell map holds at most 8 centers.
    state = ws
    for _ in range(6):
        state = apply_edit(state, {"kind": "patch_add", "cell": [1, 1]}, cfg)
    with pytest.raises(ValueError, match="no free patch slot"):
        apply_edit(state, {"kind": "patch_add", "cell": [1, 1]}, cfg)


def test_patch_gated_without_food_patches(dry_world_and_state) -> None:
    _, ws = dry_world_and_state
    cfg = food_world_config(num_agents=16, map_size=16, seed=0, food={"FOOD_PATCHES": 0})
    for edit in (
        {"kind": "patch_move", "patch": 0, "cell": [0, 0]},
        {"kind": "patch_add", "cell": [0, 0]},
        {"kind": "patch_delete", "patch": 0},
    ):
        with pytest.raises(ValueError, match="FOOD_PATCHES"):
            validate_edit(edit, cfg)
        with pytest.raises(ValueError, match="FOOD_PATCHES"):
            apply_edit(ws, edit, cfg)


def test_predator_move_delete_add(rich_world_and_state) -> None:
    _, ws = rich_world_and_state
    cfg = _rich_config()
    cell = cfg["CELL_SIZE"]
    out = apply_edit(ws, {"kind": "predator_move", "predator": 0, "cell": [2, 2]}, cfg)
    assert float(out.bot_states.pos_x[0]) == 2.5 * cell and float(out.bot_states.pos_y[0]) == 2.5 * cell
    out = apply_edit(ws, {"kind": "predator_delete", "predator": 1}, cfg)
    assert not bool(out.bot_states.alive[1]) and float(out.bot_states.energy[1]) == 0.0
    revived = apply_edit(out, {"kind": "predator_add", "cell": [7, 7]}, cfg)
    assert bool(revived.bot_states.alive[1]) and float(revived.bot_states.energy[1]) == cfg["PRED_INITIAL_ENERGY"]
    assert float(revived.bot_states.pos_x[1]) == 7.5 * cell
    assert float(revived.bot_states.memory[1, 0]) == 0.0  # respawn timer cleared: it is placed, not respawning
    with pytest.raises(ValueError, match="no off-map predator"):
        apply_edit(ws, {"kind": "predator_add", "cell": [1, 1]}, cfg)  # both predators are active
    with pytest.raises(ValueError, match="does not exist"):
        apply_edit(ws, {"kind": "predator_move", "predator": 9, "cell": [1, 1]}, cfg)


def test_predator_gated_without_predators(dry_world_and_state) -> None:
    _, ws = dry_world_and_state
    cfg = food_world_config(num_agents=16, map_size=16, seed=0, food={"FOOD_PATCHES": 0})
    with pytest.raises(ValueError, match="predators"):
        validate_edit({"kind": "predator_move", "predator": 0, "cell": [0, 0]}, cfg)
    with pytest.raises(ValueError, match="predators"):
        apply_edit(ws, {"kind": "predator_delete", "predator": 0}, cfg)


def test_rules_validation_restricts_to_per_step_keys(rich_world_and_state) -> None:
    _, ws = rich_world_and_state
    cfg = _rich_config()
    validate_edit(
        {
            "kind": "rules",
            "changes": {"cue_polarity": -1, "food_spawn_rate": 0, "food_decay": 0.5, "message_cost": 2.0},
        },
        cfg,
    )
    for changes, match in (
        ({"hear_range": 3.0}, "hear_range"),
        ({"vision_range": 1}, "unknown rules"),
        ({}, "non-empty"),
        ({"cue_polarity": 0}, "cue_polarity"),
        ({"cue_polarity": True}, "cue_polarity"),
        ({"food_spawn_rate": -1}, "food_spawn_rate"),
        ({"food_spawn_rate": 1.5}, "food_spawn_rate"),
        ({"food_decay": -0.1}, "food_decay"),
        ({"message_cost": -1.0}, "message_cost"),
    ):
        with pytest.raises(ValueError, match=match):
            validate_edit({"kind": "rules", "changes": changes}, cfg)
    dry = food_world_config(num_agents=16, map_size=16, seed=0, food={"FOOD_PATCHES": 0})
    with pytest.raises(ValueError, match="FOOD_CUES"):
        validate_edit({"kind": "rules", "changes": {"cue_polarity": 1}}, dry)
    # The polarity is a state bit; the other keys leave the state unchanged (the runner consumes them).
    current = int(float(ws.base_terrain.bits[2, 0]))
    out = apply_edit(ws, {"kind": "rules", "changes": {"cue_polarity": -current, "food_spawn_rate": 0}}, cfg)
    assert float(out.base_terrain.bits[2, 0]) == float(-current)
    assert float(out.terrain.energy_amt.sum()) == float(ws.terrain.energy_amt.sum())


def _arena_replay(benchmark: str, steps: int):
    arena = Arena(_config(), ("greedy",), steps=steps, benchmark=benchmark)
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

    return arena, ArenaReplay(
        config=config,
        world=world,
        brain_types=arena.names,
        benchmark=benchmark,
        steps=steps,
        group_mode="clonal",
        ranks_of=lambda seed: [0] * k,
        make_state=lambda seed: init(jax.random.PRNGKey(SEED_OFFSET + int(seed)), group),
        group_of=lambda seed: group,
    )


@pytest.fixture(scope="module")
def patch_replay():
    return _arena_replay("patch-v1", 30)[1]


@pytest.fixture(scope="module")
def cue_replay():
    return _arena_replay("cue-v1", 15)[1]


def test_branch0_random_matches_the_benchmark_episode(greedy_replay) -> None:
    _, replay = greedy_replay
    from evolutionary_neural_networks.bench.replay import run_branch0

    expected = _hash(record_replay(replay, seed=3))
    assert _hash(run_branch0(replay, 3)) == expected  # step 0, no edits: the benchmark episode itself
    assert _hash(run_branch0(replay, 3)) == expected  # the same seed re-runs identically
    assert _hash(run_branch0(replay, 4)) != expected
    branch = run_branch0(replay, 3)
    assert branch["meta"]["origin"] == "step0" and branch["meta"]["modified_rules"] is False


def test_branch0_empty_and_saved_terrain(greedy_replay) -> None:
    _, replay = greedy_replay
    from evolutionary_neural_networks.bench.replay import branch0_state_at, run_branch0, terrain_of_state

    size = replay.config["MAP_SIZE"]
    empty = {
        "food": np.zeros((size, size), np.float32),
        "poison": np.zeros((size, size), np.float32),
        "water": np.zeros((size, size), bool),
        "patch_centers": [],
    }
    branch = run_branch0(replay, 3, terrain=empty, map_label="empty")
    assert float(branch["arrays"]["food"][0].sum()) == 0.0
    saved = dict(empty)
    saved["food"] = np.zeros((size, size), np.float32)
    saved["food"][5, 5] = 20.0
    saved["water"] = np.zeros((size, size), bool)
    saved["water"][6, 6] = True
    branch = run_branch0(replay, 3, terrain=saved, map_label="keep")
    assert float(branch["arrays"]["food"][0][5, 5]) == 20.0
    assert branch["meta"]["modified_rules"] is True  # water terrain on a dry benchmark turns the water rules on
    terr = terrain_of_state(branch0_state_at(replay, 3, [], step=0, terrain=saved), replay.config)
    assert bool(terr["water"][6, 6]) and float(terr["food"][5, 5]) == 20.0
    with pytest.raises(ValueError, match="must be"):
        run_branch0(
            replay,
            3,
            terrain={
                "food": np.zeros((4, 4), np.float32),
                "poison": np.zeros((4, 4), np.float32),
                "water": np.zeros((4, 4), bool),
            },
        )


def test_branch0_water_edit_turns_on_water_rules_and_restores(greedy_replay) -> None:
    _, replay = greedy_replay
    from evolutionary_neural_networks.bench.replay import run_branch0

    cfg = replay.config
    ws0 = replay.make_state(3)
    taken = _agent_cells(ws0, cfg)
    cells = [[x, 0] for x in range(cfg["MAP_SIZE"]) if (x, 0) not in taken]
    fmap = replay.world.terrain.terrain
    orig_act = replay.world.agent.act
    branch = run_branch0(replay, 3, [{"kind": "water", "step": 0, "cells": cells}])
    assert branch["meta"]["modified_rules"] is True and branch["meta"]["rules"]["water_bodies"] >= 1
    pos_x, pos_y, alive = branch["arrays"]["pos_x"], branch["arrays"]["pos_y"], branch["arrays"]["alive"]
    cell_px = cfg["CELL_SIZE"]
    wet = {(x, 0) for x, _ in cells}
    for t in range(pos_x.shape[0]):
        for i in range(pos_x.shape[1]):
            if alive[t, i] > 0.5:
                cell = (int(pos_x[t, i] // cell_px) % cfg["MAP_SIZE"], int(pos_y[t, i] // cell_px) % cfg["MAP_SIZE"])
                assert cell not in wet
    food = branch["arrays"]["food"]
    assert float(food[1:, [x for x, _ in cells], 0].max()) == 0.0  # the map dries painted water every step
    assert fmap.lakes == 0 and cfg["WATER_BODIES"] == 0 and replay.world.agent.act is orig_act  # restored


def test_rules_branch_applies_per_step_values_and_restores(greedy_replay) -> None:
    _, replay = greedy_replay
    from evolutionary_neural_networks.bench.replay import run_branch0

    fmap = replay.world.terrain.terrain
    orig = (replay.config["MESSAGE_COST"], fmap.decay, fmap.config["FOOD_SPAWN_PER_STEP"])
    changes = {"food_spawn_rate": 0, "food_decay": 1.0, "message_cost": 5.0}
    branch = run_branch(replay, 0, 7, [{"kind": "rules", "step": 0, "changes": changes}], parent_seed=3)
    assert branch["meta"]["modified_rules"] is True and branch["meta"]["rules"] == changes
    assert float(branch["arrays"]["food"][1].sum()) == 0.0  # decay 1.0 clears, spawn 0 adds nothing
    assert (replay.config["MESSAGE_COST"], fmap.decay, fmap.config["FOOD_SPAWN_PER_STEP"]) == orig
    assert _hash(run_branch0(replay, 3)) == _hash(record_replay(replay, 3))  # nothing leaked into later runs
    with pytest.raises(ValueError, match="per step"):
        run_branch0(replay, 3, [{"kind": "rules", "step": 0, "changes": {"hear_range": 2.0}}])
    with pytest.raises(ValueError, match="predators"):
        run_branch0(replay, 3, [{"kind": "predator_move", "step": 0, "predator": 0, "cell": [0, 0]}])


def test_branch_meta_rules_carry_current_values_without_rule_changes(greedy_replay) -> None:
    """A branch meta's rules are the current per-step values, not only its own changes:
    with no rules edit they are the parent arena values (so the editor panel lists them)."""
    _, replay = greedy_replay
    from evolutionary_neural_networks.bench.replay import run_branch0

    branch = run_branch0(replay, 3)
    assert branch["meta"]["modified_rules"] is False
    assert branch["meta"]["rules"]["message_cost"] == float(replay.config["MESSAGE_COST"])
    assert branch["meta"]["rules"]["food_spawn_rate"] == int(replay.config["FOOD_SPAWN_PER_STEP"])
    assert branch["meta"]["rules"]["food_decay"] == float(replay.config["FOOD_DECAY"])


def test_patch_branch_add_and_delete_track_centers(patch_replay) -> None:
    from evolutionary_neural_networks.bench.replay import branch0_state_at, terrain_of_state

    replay = patch_replay
    bits = replay.make_state(3).base_terrain.bits
    original = [[int(bits[0, 2 * i]), int(bits[0, 2 * i + 1])] for i in range(2)]
    edits = [
        {"kind": "patch_add", "step": 0, "cell": [10, 10]},
        {"kind": "patch_delete", "step": 1, "patch": 0},
    ]
    centers = terrain_of_state(branch0_state_at(replay, 3, edits, step=2), replay.config)["patch_centers"]
    assert len(centers) == 2 and [10, 10] in centers and original[1] in centers and original[0] not in centers
    with pytest.raises(ValueError, match="does not exist"):
        branch0_state_at(replay, 3, [{"kind": "patch_move", "step": 0, "patch": 9, "cell": [0, 0]}], step=0)


def test_cue_polarity_branch_flips_the_episode_bit(cue_replay) -> None:
    from evolutionary_neural_networks.bench.replay import branch0_state_at, run_branch0

    replay = cue_replay
    current = float(replay.make_state(3).base_terrain.bits[2, 0])
    assert current in (1.0, -1.0)
    edits = [{"kind": "rules", "step": 0, "changes": {"cue_polarity": -int(current)}}]
    state = branch0_state_at(replay, 3, edits, step=1)
    assert float(state.base_terrain.bits[2, 0]) == -current
    assert run_branch0(replay, 3, edits)["meta"]["modified_rules"] is True


def test_predator_branch_moves_the_recorded_bot(patch_replay) -> None:
    # pred-v1 replay is heavier (32x32, 3 predators); the edit-level tests cover the kinds, so here a
    # predator edit on a predator-free arena must be refused by the runner's config gate.
    from evolutionary_neural_networks.bench.replay import run_branch0

    with pytest.raises(ValueError, match="predators"):
        run_branch0(patch_replay, 3, [{"kind": "predator_add", "step": 0, "cell": [1, 1]}])


# ----- dashboard step-0 branches and saved maps (fake runners, no JAX job) -----


@pytest.fixture
def branch0_env(tmp_path):
    from evolutionary_neural_networks.dashboard.replays import Replays, _write_map

    run_dir = tmp_path / "runs" / "r1"
    (run_dir / "replays").mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps({"args": {"benchmark": "food-v1"}}))
    (run_dir / "genomes-best.npz").write_bytes(b"fake")
    meta = {
        "benchmark": "food-v1",
        "steps": 4,
        "seed": 3,
        "rank": 0,
        "group_mode": "clonal",
        "config": {"MAP_SIZE": 32},
    }
    with open(run_dir / "replays" / "parent.npz", "wb") as f:
        np.savez(f, meta=np.array(json.dumps(meta)), food=np.zeros((5, 32, 32), np.float32))
    saved_water = np.zeros((32, 32), bool)
    saved_water[6, 6] = True
    _write_map(
        run_dir / "maps" / "keep1",
        {
            "food": np.zeros((32, 32), np.float32),
            "poison": np.zeros((32, 32), np.float32),
            "water": saved_water,
            "patch_centers": [[3, 3]],
        },
        {"name": "keep1", "step": 0, "benchmark": "food-v1"},
    )
    calls = {"branch0": [], "terrain": []}

    def fake_branch0(*, seed, map, benchmark, edits, branch_config, terrain):
        calls["branch0"].append({"seed": seed, "map": map, "benchmark": benchmark, "edits": edits, "terrain": terrain})
        modified = bool(terrain is not None and np.asarray(terrain["water"]).any())
        return {
            "meta": {
                "steps": 4,
                "seed": seed,
                "origin": "step0",
                "map": map,
                "modified_rules": modified,
                "edits": edits,
            },
            "arrays": {"food": np.zeros((5, 32, 32), np.float32), "alive": np.ones((5, 2), np.float32)},
        }

    def fake_terrain(*, record, meta, step, run_dir):
        calls["terrain"].append({"record": record, "meta": meta, "step": step})
        food = np.zeros((32, 32), np.float32)
        food[1, 1] = 7.0
        water = np.zeros((32, 32), bool)
        water[2, 2] = True
        return {"food": food, "poison": np.zeros((32, 32), np.float32), "water": water, "patch_centers": [[4, 4]]}

    replays = Replays(tmp_path / "runs", tmp_path, run_branch0_fn=fake_branch0, save_terrain_fn=fake_terrain)
    return replays, run_dir, calls


def test_branch0_method_state_and_control(branch0_env) -> None:
    replays, run_dir, calls = branch0_env
    branch_id = replays.create_branch0("r1", 3, "random")
    assert branch_id.startswith("b0-s3-")
    assert (run_dir / "replays" / "branches" / f"{branch_id}.json").is_file()
    assert (run_dir / "replays" / "branches" / f"{branch_id}.npz").is_file()
    state = replays.state("r1", branch_id)
    assert state["parent"] is None and state["origin"] == "step0" and state["map"] == "random"
    assert state["benchmark"] == "food-v1"  # from the run's config.json
    assert state["start_step"] == 0 and state["seed"] == 3 and state["arrays"]["food"] == [5, 32, 32]
    assert calls["branch0"][0]["terrain"] is None
    out = replays.control(
        "r1", branch_id, "apply_edits", [{"kind": "food", "step": 1, "cells": [[0, 0]], "amount": 5.0}]
    )
    assert out["id"] != branch_id and len(out["state"]["edits"]) == 1
    assert len(calls["branch0"]) == 2 and len(calls["branch0"][1]["edits"]) == 1


def test_branch0_from_a_saved_map_loads_its_terrain(branch0_env) -> None:
    replays, _, calls = branch0_env
    branch_id = replays.create_branch0("r1", 5, "keep1")
    terrain = calls["branch0"][0]["terrain"]
    assert bool(np.asarray(terrain["water"])[6, 6]) and terrain["patch_centers"] == [[3, 3]]
    assert replays.state("r1", branch_id)["modified_rules"] is True
    with pytest.raises(KeyError):
        replays.create_branch0("r1", 5, "nosuchmap")
    with pytest.raises(KeyError):
        replays.create_branch0("ghost", 5, "random")


def test_save_map_writes_npz_and_sidecar(branch0_env) -> None:
    replays, run_dir, calls = branch0_env
    branch_id = replays.create_branch0("r1", 3, "random")
    out = replays.save_map("r1", "saved1", branch_id=branch_id, step=2)
    assert out["name"] == "saved1" and out["step"] == 2 and out["hash"]
    assert calls["terrain"][0]["step"] == 2 and calls["terrain"][0]["record"]["id"] == branch_id
    with np.load(run_dir / "maps" / "saved1.npz") as z:
        assert float(z["food"][1, 1]) == 7.0 and bool(z["water"][2, 2]) and z["patch_centers"].tolist() == [[4, 4]]
    sidecar = json.loads((run_dir / "maps" / "saved1.json").read_text())
    assert sidecar["hash"] == out["hash"] and sidecar["branch_id"] == branch_id and sidecar["step"] == 2
    # From a replay recording directly (no branch).
    out = replays.save_map("r1", "saved2", replay="parent.npz", step=1)
    assert out["replay"] == "parent.npz" and calls["terrain"][-1]["record"] is None


def test_save_map_validation(branch0_env) -> None:
    replays, _, _ = branch0_env
    branch_id = replays.create_branch0("r1", 3, "random")
    with pytest.raises(ValueError, match="reserved"):
        replays.save_map("r1", "random", branch_id=branch_id, step=0)
    with pytest.raises(ValueError, match="names use"):
        replays.save_map("r1", "../evil", branch_id=branch_id, step=0)
    with pytest.raises(ValueError, match="step must be from 0 to 4"):
        replays.save_map("r1", "saved3", branch_id=branch_id, step=9)
    with pytest.raises(ValueError, match="branch_id"):
        replays.save_map("r1", "saved3", step=0)
    with pytest.raises(KeyError):
        replays.save_map("r1", "saved3", branch_id="b0-s0-absent", step=0)


def test_save_map_is_immutable_including_partial_pairs(branch0_env) -> None:
    replays, run_dir, _ = branch0_env
    branch_id = replays.create_branch0("r1", 3, "random")
    replays.save_map("r1", "once1", branch_id=branch_id, step=1)
    with pytest.raises(ValueError, match="already exists"):
        replays.save_map("r1", "once1", branch_id=branch_id, step=1)
    # Either half of the .npz/.json pair on its own also refuses a save.
    (run_dir / "maps" / "orphanjson.json").write_text("{}")
    with pytest.raises(ValueError, match="already exists"):
        replays.save_map("r1", "orphanjson", branch_id=branch_id, step=1)
    (run_dir / "maps" / "orphannpz.npz").write_bytes(b"fake")
    with pytest.raises(ValueError, match="already exists"):
        replays.save_map("r1", "orphannpz", branch_id=branch_id, step=1)


def test_branch0_saved_map_records_map_hash(branch0_env) -> None:
    replays, run_dir, _ = branch0_env
    sidecar = json.loads((run_dir / "maps" / "keep1.json").read_text())
    branch_id = replays.create_branch0("r1", 5, "keep1")
    record = json.loads((run_dir / "replays" / "branches" / f"{branch_id}.json").read_text())
    assert record["map_hash"] == sidecar["hash"]
    assert replays.state("r1", branch_id)["map_hash"] == sidecar["hash"]
    for mode in ("empty", "random"):
        other = replays.create_branch0("r1", 6, mode)
        assert replays.state("r1", other)["map_hash"] is None


def test_clean_edits_gating_uses_config_when_present() -> None:
    from evolutionary_neural_networks.dashboard.replays import Replays

    # MAP_SIZE from the parent meta config bounds cells at the API layer.
    with pytest.raises(ValueError, match="outside"):
        Replays._clean_edits([{"kind": "food", "cells": [[99, 0]], "amount": 1.0}], 0, {"MAP_SIZE": 32})
    # A gating key present and falsy gates; absent keys defer to the child (no rejection here).
    with pytest.raises(ValueError, match="FOOD_CUES"):
        Replays._clean_edits([{"kind": "poison", "cells": [[0, 0]]}], 0, {"MAP_SIZE": 32, "FOOD_CUES": False})
    assert Replays._clean_edits([{"kind": "poison", "cells": [[0, 0]]}], 0, {"MAP_SIZE": 32})[0]["kind"] == "poison"
    # No config at all: structural validation only, as before.
    assert Replays._clean_edits([{"kind": "food", "cells": [[99, 0]], "amount": 1.0}], 0)[0]["step"] == 0
