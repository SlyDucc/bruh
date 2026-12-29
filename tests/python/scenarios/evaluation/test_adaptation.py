"""Check the Stage 2 score across real food schedules, seed batches and early deaths."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.scenarios.evaluation import foraging, lifetime
from evolutionary_neural_networks.scenarios.tasks import adaptation
from evolutionary_neural_networks.scenarios.world import WorldConfig
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog


class _Brain:
    def initialize_carry(self, key, obs=None):
        return key


@pytest.mark.parametrize("capacity", [2, 7])
def test_world_schedules_stay_with_each_seed_and_scores_stay_in_population_order(monkeypatch, capacity):
    chem = compile_catalog()
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=2, physics_ticks=1)
    args = SimpleNamespace(curriculum="ecosystem", steps=8, food_interval=2, plant_energy=-1.0, sparse_synapses=False)
    evaluator = foraging.ForagingEvaluator(chem, cfg, args.steps)
    seeds = [31000, 31001, 31002]
    keys = [rng.key(s) for s in seeds]
    genomes = torch.arange(6).reshape(3, 2)
    expected = evaluator._seed_worlds(list(zip(seeds, keys, strict=True)), _Brain(), groups=3)
    plans = torch.stack([adaptation.schedule(chem, s, 8, 2) for s in seeds])
    seen = []

    def run(state, batch, plan):
        assert 0 < len(batch) <= capacity
        slots = slice(len(seen), len(seen) + len(batch))
        seen.extend(batch)
        assert torch.equal(state.key, expected.key[slots])
        assert torch.equal(plan, plans.repeat_interleave(3, dim=0)[slots])
        seed_value = plan[:, 1, chem.names.index("seed")].unsqueeze(-1)
        reserve = (seed_value + batch) / 100
        ones = torch.ones_like(batch)
        return reserve, 4 * ones, ones, 20 * ones, 3 * ones, ones, -ones

    monkeypatch.setattr(foraging, "MAX_WORLDS", capacity)
    ctx = SimpleNamespace(args=args, chem=chem, brain=_Brain(), forage=evaluator, run=run)
    fitness, row = lifetime.measure(ctx, genomes, seeds, keys)
    assert torch.equal(torch.stack(seen), genomes.repeat(3, 1))
    expected = (plans[:, 1, chem.names.index("seed")].mean().item() + np.arange(6)) / 100
    np.testing.assert_allclose(fitness, expected)
    assert row["post_energy_frac"] == pytest.approx(expected.mean())
    assert row["post_best_food_frac"] == pytest.approx(1 / 3)
    assert row["post_meals"] == 3 and row["post_food"] == 20 and row["net_energy"] == -1
    assert row["alive_frac"] == 0.5 and row["reached_change_frac"] == 1


def test_fitness_uses_the_full_post_change_time_even_if_all_agents_die(monkeypatch):
    chem = compile_catalog()
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=2)
    state = SimpleNamespace(bodies=SimpleNamespace(alive=torch.ones(2, dtype=torch.bool)))
    plan = adaptation.schedule(chem, 17, 8, 2)
    alive = torch.tensor([[1, 1], [1, 0], [1, 0], [0, 0]], dtype=torch.bool)
    food = torch.tensor([[60, 60], [20, 0], [60, 0], [0, 0]])
    calls = []

    def run(state, genomes, chem, brain, config, length, **kwargs):
        start = sum(calls)
        calls.append(length)
        part = slice(start, start + length)
        state.bodies.alive = alive[part][-1]
        return state, dict(
            alive=alive[part],
            energy=torch.full_like(food[part], cfg.body.max_energy),
            food_eaten=food[part],
            food_energy_gain=food[part] / 2,
            reward_delta=torch.tensor([[2, 1], [-1, -3], [30, 0], [-1, 0]])[part],
        )

    monkeypatch.setattr(adaptation, "CHUNK_STEPS", 2)
    monkeypatch.setattr(adaptation, "run_steps", run)
    scores = adaptation.rollout(state, None, plan, chem=chem, brain=None, config=cfg, steps=8, interval=2)
    assert calls == [2, 2]
    reserve, steps, reached, gains, meals, best, net = scores
    torch.testing.assert_close(reserve, torch.tensor([1 / 6, 0]))
    assert steps.tolist() == [3, 1] and reached.tolist() == [True, False]
    assert gains.tolist() == [30, 0] and meals.tolist() == best.tolist() == [1, 0]
    assert net.tolist() == [30, -2]


def test_an_arena_population_cannot_resume_with_ecosystem_scores():
    old = SimpleNamespace(state={"arguments": {"curriculum": "lifetime", "color_periods": 8}})
    with pytest.raises(ValueError, match="--init-population"):
        lifetime.setup(SimpleNamespace(resume_population="arena.npz", population=old, curriculum="ecosystem"))
