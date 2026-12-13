"""Branch HTTP endpoint tests driven by a fake runner with no JAX job."""

import json
import os
import threading
import urllib.error
import urllib.request

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("world.world", reason="JaxLife is not importable; run scripts/link_jaxlife.sh")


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


def _fake_branch(meta, edits, start, seed, config):
    arrays = {"food": np.zeros((5, 32, 32), np.float32), "alive": np.ones((5, 2), np.float32)}
    return {
        "meta": {**meta, "parent_seed": meta["seed"], "start_step": start, "seed": seed, "edits": edits},
        "arrays": arrays,
    }


def _fake_branch0(*, seed, map, benchmark, edits, branch_config, terrain):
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


def _fake_terrain(*, record, meta, step, run_dir):
    food = np.zeros((32, 32), np.float32)
    food[1, 1] = 7.0
    water = np.zeros((32, 32), bool)
    water[2, 2] = True
    return {"food": food, "poison": np.zeros((32, 32), np.float32), "water": water, "patch_centers": [[4, 4]]}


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

    runs = Runs(tmp_path / "runs", tmp_path)
    server = DashboardServer(
        ("127.0.0.1", 0),
        tmp_path,
        runs,
        Experiments(tmp_path / "experiments"),
        replays=Replays(
            tmp_path / "runs",
            tmp_path,
            run_branch_fn=_fake_branch,
            run_branch0_fn=_fake_branch0,
            save_terrain_fn=_fake_terrain,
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
