"""Replay recording tests against Arena benchmark scores."""

import json
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.3")

import jax  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("world.world", reason="JaxLife is not importable; run scripts/link_jaxlife.sh")

from replay_helpers import _config, _genome_file

from evolutionary_neural_networks import snapshot  # noqa: E402
from evolutionary_neural_networks.bench.arena import Arena  # noqa: E402
from evolutionary_neural_networks.bench.replay import record_episode  # noqa: E402
from evolutionary_neural_networks.world.config import food_world_config  # noqa: E402


def test_recorded_episode_matches_the_bench_score(tmp_path) -> None:
    """The LSTM template genome eats on seed 1; the recording's food total is the benchmark food."""
    path, template, params = _genome_file(tmp_path, "lstm")
    rec = record_episode(path, rank=0, seed=1, steps=150)
    assert rec.path == path.parent / "replays" / "genomes-r0-s1.npz" and rec.path.is_file()

    arena = Arena(_config(), ("lstm",), steps=150, benchmark="food-v1")
    res = arena.run([arena.genome("lstm", template, {"lstm": params})], seeds=[1], batch=1)
    assert res.food[0] > 0  # the comparison below is not both-zero
    np.testing.assert_allclose(rec.food_per_agent[0], res.food[0], rtol=1e-5)

    z = np.load(rec.path)
    assert z["positions"].shape == (150, 1, 2) and z["energy"].shape == (150, 1) and z["age"].shape == (150, 1)
    assert z["alive"].shape == (150, 1) and z["last_action"].shape == (150, 1, 11)
    assert z["sent_msgs"].shape == (150, 1, 16) and z["heard_msgs"].shape == (150, 1, 16)
    assert z["food_per_cell"].shape == (
        150,
        1024,
    )  # the 32x32 arena map and z["predator_positions"].shape == (150, 0, 2)
    assert z["brain_activity"].shape == (150, 1, rec.info["activity_width"])
    np.testing.assert_allclose(z["food_eaten"].sum(), res.food[0], rtol=1e-5)
    np.testing.assert_allclose(z["energy"][-1, 0], res.final_energy[0], rtol=1e-5)
    assert int(z["alive"].sum()) == int(res.steps_alive[0])
    info = json.loads(str(z["info"]))
    assert info["benchmark"] == "food-v1" and info["seed"] == 1 and info["map"] == [32, 32]


def test_recording_matches_run_config_benchmark_score(tmp_path) -> None:
    """Recording uses the run's config.json args (benchmark recruit-v1), not the genome file's meta
    benchmark (recruit-v1-ctrl, a solo arena): the recorded clonal 4-agent food equals Arena exactly."""
    import jax.numpy as jnp

    from evolutionary_neural_networks.dashboard.replays import ReplayJobs

    path, template, params = _genome_file(tmp_path, "growing", benchmark="recruit-v1", copies=2, run="es-recruit")
    # Rewrite the genome file with a misleading meta benchmark; shapes are the recruit-v1 shapes.
    stacked = jax.tree.map(lambda x: jnp.stack([x] * 2), params)
    rows = {"params": {"growing": stacked}, "type": np.zeros(2, np.int32)}
    agents = [{"slot": i, "type": "growing", "food": 0.0} for i in range(2)]
    snapshot.save_genomes(path, _config(), ["growing"], rows, agents, meta={"benchmark": "recruit-v1-ctrl"})
    (path.parent / "config.json").write_text(
        json.dumps(
            {
                "args": {
                    "benchmark": "recruit-v1",
                    "group_mode": "clonal",
                    "steps": 150,
                    "brain": "growing",
                    "grow_hidden_max": 64,
                }
            }
        )
    )

    arena = Arena(_config(), ("growing",), steps=150, benchmark="recruit-v1")
    genome = arena.genome("growing", template, {"growing": params})
    expected = arena.run_group([[genome] * arena.num_alive], seeds=[5], batch=1).food[0]
    assert expected.sum() > 0  # seed 5 eats in recruit-v1; the comparison is not both-zero

    rec = record_episode(path, rank=0, seed=5)
    assert rec.agents == 4 and rec.info["benchmark"] == "recruit-v1"
    np.testing.assert_allclose(rec.food_per_agent, expected, rtol=1e-5, atol=1e-4)

    z = np.load(rec.path)
    assert z["age"].shape == (150, 4)
    payload = ReplayJobs(tmp_path, tmp_path, gpu_check=lambda: None).data("es-recruit", rec.path.name)
    assert np.array(payload["arrays"]["age"]).shape == (150, 4)
    np.testing.assert_allclose(np.array(payload["arrays"]["age"]), z["age"], rtol=1e-5)


def _real_run_config():
    # The run's saved config is food_world_config(64, 64) with these values: the only keys where it
    # differs from that default (verified against the run's config.json when this test was written).
    real_config = {
        **food_world_config(num_agents=64, map_size=64),
        "AGENT_NUM_VIEW_AGENTS": 3,
        "DEATH_PENALTY": 8.0,
        "GROW_COST_NEURON": 0.002,
        "GROW_COST_SYNAPSE": 0.0002,
        "GROW_INIT_CONNS": 64,
        "GROW_SOCIAL": True,
        "HEAR_RANGE": 32.0,
        "MESSAGE_COST": 0.02,
        "SCOUT_VISION_RANGE": 4,
        "VISION_RANGE": 1,
    }
    real_args = {
        "benchmark": "recruit-v1",
        "group_mode": "clonal",
        "steps": 400,
        "brain": "growing",
        "bench_top": 8,
        "grow_hidden_max": 64,
        "grow_init_conns": 64,
        "grow_cost_synapse": 0.0002,
        "grow_cost_neuron": 0.002,
    }
    return real_config, real_args


def test_recording_matches_real_run_config_bench_score(tmp_path) -> None:
    """Recording from the real es-grow-recruit-v1-dense-s1 config values equals the Arena bench food.

    The run's config.json scores genomes in recruit-v1, clonal groups of 4, 400 steps. The genome file's
    meta names the solo control arena (recruit-v1-ctrl), so the recording must take benchmark, group mode,
    and steps from the run config, as the dashboard replay child does. Seed 100001 (a val seed) is
    the seed found by probing the untrained template genome under this config (seeds 0-9, 100000, 100001:
    only seed 7 at 6.24 and seed 100001 at 515.36 group food eat on the bench), while seed 0 eats 0 too.
    Steps stay at the run's 400, because same-seed probes showed benchmark, steps, and group mode all pass
    through correctly; shortening the
    episode would weaken the bench contract this test guards.
    """
    import jax.numpy as jnp

    real_config, real_args = _real_run_config()
    run_dir = tmp_path / "es-grow-recruit-v1-dense-s1"
    run_dir.mkdir(parents=True)
    arena = Arena(real_config, ("growing",), steps=400, benchmark="recruit-v1")
    template = arena.template(jax.random.PRNGKey(0))
    params = template["params"]["growing"]
    stacked = jax.tree.map(lambda x: jnp.stack([x] * 2), params)
    rows = {"params": {"growing": stacked}, "type": np.zeros(2, np.int32)}
    agents = [{"slot": i, "type": "growing", "food": 0.0} for i in range(2)]
    path = snapshot.save_genomes(
        run_dir / "genomes-best.npz", real_config, ["growing"], rows, agents, meta={"benchmark": "recruit-v1-ctrl"}
    )
    (run_dir / "config.json").write_text(json.dumps({"args": real_args}))

    genome = arena.genome("growing", template, {"growing": params})
    expected = arena.run_group([[genome] * arena.num_alive], seeds=[100001], batch=1).food[0]
    assert expected.sum() > 0  # the template genome eats on seed 100001 under the real config

    rec = record_episode(path, rank=0, seed=100001)
    assert rec.agents == 4 and rec.steps == 400 and rec.info["benchmark"] == "recruit-v1"
    np.testing.assert_allclose(rec.food_per_agent, expected, rtol=1e-5, atol=1e-4)
    assert rec.food_per_agent.sum() > 0


def test_predator_replay_matches_the_group_score(tmp_path) -> None:
    """A clonal predator episode (4 agents, 3 predators) scores per agent like Arena.run_group."""
    path, template, params = _genome_file(tmp_path, "growing", benchmark="pred-v1", copies=2)
    rec = record_episode(path, rank=1, seed=3, steps=10)
    assert rec.agents == 4 and rec.path.name == "genomes-r1-s3.npz"

    arena = Arena(_config(), ("growing",), steps=10, benchmark="pred-v1")
    genome = arena.genome("growing", template, {"growing": params})
    expected = arena.run_group([[genome] * 4], seeds=[3], batch=1).food[0]
    np.testing.assert_allclose(rec.food_per_agent, expected, rtol=1e-4, atol=1e-4)

    z = np.load(rec.path)
    assert z["predator_positions"].shape == (10, 3, 2)
    assert z["positions"].shape == (10, 4, 2) and z["alive"].shape == (10, 4)
    assert z["brain_activity"].shape[0] == 10 and z["brain_activity"].shape[2] > 0


def test_activity_selected_only_flag(tmp_path) -> None:
    """activity="selected" stores activity for the first slot with the requested rank only."""
    path, _, _ = _genome_file(tmp_path, "lstm")
    rec = record_episode(path, rank=2, seed=0, steps=5, activity="selected")
    assert rec.activity_selected_only is True and rec.info["activity_agents"] == [0]
    z = np.load(rec.path)
    assert z["brain_activity"].shape == (5, 1, rec.info["activity_width"])
    with pytest.raises(ValueError, match="activity"):
        record_episode(path, rank=0, seed=0, steps=5, activity="everything")
    with pytest.raises(ValueError, match="seed"):
        record_episode(path, rank=0, seed=-1, steps=5)
