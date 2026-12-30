"""Check that health-specific evolution draws only from ordinary trajectories without creating artificial injuries."""

import json
from types import SimpleNamespace

import numpy as np
import torch

from evolutionary_neural_networks.scenarios.foraging import checkpoint, evolve, search


def starts():
    alive = torch.tensor([[True, True], [False, True], [True, False], [True, True], [True, True]])
    health = torch.tensor([[40, 40], [0, 40], [30, 0], [40, 39], [19, 21]], dtype=torch.float32)
    bodies = SimpleNamespace(alive=alive, health=health, energy=torch.full_like(health, 30))
    cfg = SimpleNamespace(body=SimpleNamespace(max_health=40, max_energy=150))
    state = SimpleNamespace(bodies=bodies, step=torch.arange(len(health)))
    return search.Pool.create(SimpleNamespace(state=state, cfg=cfg))


def test_pool_keeps_each_world_once_and_ignores_dead_agents():
    regular = starts()
    initial = regular.probabilities.copy()
    bodies = regular.lives.state.bodies
    saved = bodies.health.clone()
    listener = object()
    pools = [(regular, listener)]
    selected = evolve.round_pools(pools, "health")[0]
    assert selected.lives is regular.lives
    assert selected.injured().tolist() == [False, False, True, True, True]
    np.testing.assert_allclose(selected.probabilities, 0.5 * initial + np.array([0, 0, 1, 1, 1]) / 6)
    np.testing.assert_array_equal(regular.probabilities, initial)
    torch.testing.assert_close(bodies.health, saved)
    assert evolve.round_pools(pools, "motion")[0] is regular
    assert evolve.round_pools(pools, "listen")[0] is listener
    draws = selected.draws(np.random.default_rng(29), [2, 3])
    assert torch.cat(draws).unique().numel() == 5


def test_no_injury_uses_the_original_draws():
    regular = starts()
    bodies = regular.lives.state.bodies
    bodies.health[bodies.alive] = regular.lives.cfg.body.max_health
    assert regular.with_injuries() is regular


def test_health_training_keeps_generation_zero_before_any_damage(tmp_path):
    source = tmp_path / "source"
    result = tmp_path / "result"
    checkpoint.save(source, checkpoint.initialize(41), 1)
    sizes = "--generations 1 --population 4 --rounds 2 --duration 1 --stride 1 --horizon 1 --samples 1"
    budgets = "--worlds 3 --eval-worlds 2 --holdout-worlds 0 --eval-steps 6 --steps 8 --interval 2"
    options = ["--start", str(source), "--out", str(result), *sizes.split(), *budgets.split(), "--blocks", "health"]
    evolve.main(options)
    history = json.loads((result / "history.jsonl").read_text())
    assert history["block"] == "health"
    assert history["injured_starts"] == [0, 0]
    assert history["differences"] == [0.0, 0.0]
    assert history["best"] == 0
    with np.load(result / "g0000/values.npz") as initial, np.load(result / "g0001/values.npz") as after:
        assert initial.files == after.files
        for name in initial:
            np.testing.assert_array_equal(after[name], initial[name])
