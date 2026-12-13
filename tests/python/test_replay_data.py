"""Dashboard replay data payload contract tests."""

import json
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.3")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("world.world", reason="JaxLife is not importable; run scripts/link_jaxlife.sh")

from replay_helpers import _genome_file

from evolutionary_neural_networks.bench.replay import record_episode  # noqa: E402


def test_growing_replay_data_contract(tmp_path) -> None:
    """/data meta carries the arena ranges, scout, selection, and a brain graph aligned to activity."""
    from evolutionary_neural_networks.dashboard.replays import ReplayJobs

    path, _, _ = _genome_file(tmp_path, "growing", benchmark="scout-pred-v1", copies=2, run="es-scout")
    rec = record_episode(path, rank=0, seed=0, steps=5)
    jobs = ReplayJobs(tmp_path, tmp_path, gpu_check=lambda: None)
    payload = jobs.data("es-scout", rec.path.name)
    meta, arrays = payload["meta"], payload["arrays"]
    assert meta["hear_range"] == 10.0 and meta["vision_range"] == 1 and meta["scout_vision_range"] == 4
    assert meta["scout_agent"] == 0
    assert meta["selected_agent"] == rec.info["selected_agent"]
    assert meta["activity_agents"] == rec.info["activity_agents"]
    assert meta["activity_included"] is True
    assert meta["brain"] is not None
    assert len(meta["brain"]["nodes"]) == len(arrays["activity"][-1][0])
    assert {n["group"] for n in meta["brain"]["nodes"]} == {"input", "hidden", "output"}
    assert {n["subgroup"] for n in meta["brain"]["nodes"] if n["group"] == "input"} >= {"vision", "energy"}
    assert all(n.get("label") for n in meta["brain"]["nodes"])
    node_ids = {n["id"] for n in meta["brain"]["nodes"]}
    assert meta["brain"]["synapses"]
    assert all(s["from"] in node_ids and s["to"] in node_ids for s in meta["brain"]["synapses"])
    assert np.array(arrays["food_eaten"]).shape == (5, rec.agents)


def test_replay_data_meta_editor_fields(tmp_path) -> None:
    """The /data meta carries the editor's flags, current rules, and patch centres."""
    from evolutionary_neural_networks.dashboard.replays import ReplayJobs

    path, _, _ = _genome_file(tmp_path, "lstm", run="es-meta")
    rec = record_episode(path, rank=0, seed=0, steps=3)
    jobs = ReplayJobs(tmp_path, tmp_path, gpu_check=lambda: None)
    meta = jobs.data("es-meta", rec.path.name)["meta"]
    assert meta["flags"] == {"FOOD_CUES": False, "FOOD_PATCHES": False, "PREDATORS": False}
    assert meta["rules"]["food_spawn_rate"] == 1 and meta["rules"]["food_decay"] == 0.0
    assert "cue_polarity" not in meta["rules"]  # no food cues in food-v1
    assert meta["patch_centers"] == []
    assert rec.info["flags"]["FOOD_CUES"] is False and rec.info["patch_centers"] == []


def test_replay_data_rules_from_recorded_config_recruit_style(tmp_path) -> None:
    """A recruit-v1-style recording whose info carries the recorded arena config (but no
    ready-made rules) serves those per-step rule values in /data meta.rules: recruit-v1
    spawns 4 per step with 0.025 decay and a 0.02 message cost. hear_range is captured when
    the world is built (bench.edits rejects it), so it must not appear as an editable rule.
    """
    from evolutionary_neural_networks.bench.replay import _arena_rules
    from evolutionary_neural_networks.dashboard.replays import ReplayJobs

    recruit_config = {
        "FOOD_SPAWN_PER_STEP": 4,
        "FOOD_DECAY": 0.025,
        "MESSAGE_COST": 0.02,
        "HEAR_RANGE": 32.0,
    }
    assert _arena_rules(recruit_config) == {
        "food_spawn_rate": 4,
        "food_decay": 0.025,
        "message_cost": 0.02,
    }
    run_dir = tmp_path / "es-recruit-style" / "replays"
    run_dir.mkdir(parents=True)
    info = {
        "steps": 2,
        "agents": 1,
        "map": [32, 32],
        "hear_range": 32.0,
        "config": recruit_config,
    }
    arrays = {
        "positions": np.zeros((2, 1, 2), np.float32),
        "energy": np.ones((2, 1), np.float32),
        "alive": np.ones((2, 1), bool),
        "last_action": np.zeros((2, 1, 11), np.float32),
        "sent_msgs": np.zeros((2, 1, 2), np.float32),
        "heard_msgs": np.zeros((2, 1, 2), np.float32),
        "food_per_cell": np.zeros((2, 1024), np.float32),
        "predator_positions": np.zeros((2, 0, 2), np.float32),
        "info": np.array(json.dumps(info)),
    }
    np.savez(run_dir / "genomes-r0-s0.npz", **arrays)
    meta = ReplayJobs(tmp_path, tmp_path, gpu_check=lambda: None).data("es-recruit-style", "genomes-r0-s0.npz")["meta"]
    assert meta["rules"] == {"food_spawn_rate": 4, "food_decay": 0.025, "message_cost": 0.02}
    assert "hear_range" not in meta["rules"]


def test_replay_data_truncated_file_raises_value_error(tmp_path) -> None:
    """A truncated array inside a valid zip is a ValueError (400), not StopIteration/RuntimeError."""
    import zipfile

    from evolutionary_neural_networks.dashboard.replays import ReplayJobs

    path, _, _ = _genome_file(tmp_path, "lstm", run="es-trunc")
    rec = record_episode(path, rank=0, seed=0, steps=3)
    dst = rec.path.parent / "truncated-r0-s0.npz"
    with zipfile.ZipFile(rec.path) as zin, zipfile.ZipFile(dst, "w") as zout:
        for name in zin.namelist():
            data = zin.read(name)
            if name == "positions.npy":
                data = data[:-4]
            zout.writestr(name, data)
    jobs = ReplayJobs(tmp_path, tmp_path, gpu_check=lambda: None)
    with pytest.raises(ValueError, match="truncated"):
        jobs.data("es-trunc", dst.name)
