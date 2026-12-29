"""Check that meal feedback reaches the retina through the reading of the item consumed."""

import math
from dataclasses import replace

import pytest
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import BrainConfig
from evolutionary_neural_networks.scenarios.world import WorldConfig, act_step, init_world, resolve_step
from evolutionary_neural_networks.scenarios.world.brain_io import brain_actions
from evolutionary_neural_networks.scenarios.world.step import observe_world
from evolutionary_neural_networks.sim_adapter import native
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.tensors import tree_map

CFG = WorldConfig(Config(10, 6, 10), max_agents=1, physics_ticks=1)


@pytest.fixture(params=["cpu", "cuda"] if native.cuda_available() else ["cpu"])
def catalog(request):
    with torch.device(request.param):
        yield compile_catalog()


def _brain(**kwargs):
    brain = GrowingBrain(BrainConfig(retina=True, hidden_max=0, lifetime_rigl=False, **kwargs))
    genome = brain.init(rng.key(3), None, None)
    genome["ret_w0"].zero_()
    genome["ret_a"].zero_()
    genome["ret_b"].fill_(1)
    genome["ret_log_eta"].fill_(math.log(0.1))
    return brain, tree_map(lambda x: x[None], genome)


def _start(chem, brain):
    state = init_world(CFG, chem, brain, rng.key(42), torch.tensor([[3, 1, 3]], dtype=torch.int32))
    state.bodies.facing.zero_()
    state.cells.material[4, 1, 4] = chem.names.index("fruit")
    state.cells.moisture[4, 1, 4] = 30
    state.cells.temp[4, 1, 4] = 38
    return state


@pytest.mark.parametrize("options", [{}, {"salience_far_heads": 1}, {"retina_evolve": True, "retina_init_channels": 1}])
def test_meal_after_moving_updates_the_correct_filter_on_the_next_step(catalog, options):
    brain, params = _brain(**options)
    st = _start(catalog, brain)
    obs = observe_world(st, catalog, CFG)
    front = obs.aim_features.clone()
    fruit = obs.spatial[:, 23]
    assert not torch.equal(front, fruit)
    logits, carry = brain_actions(brain, CFG.body, params, st.brain_carry, obs, st.bodies.alive)
    logits.zero_()
    logits[0, [1, 5, 8]] = 1
    after, food, (events,) = resolve_step(st, logits, carry, catalog, CFG, record_events=True, snapshot=False)
    assert food.item() == 60 and len(events) == 7
    assert after.bodies.pos.tolist() == [[4, 1, 3]]
    torch.testing.assert_close(after.brain_carry["ret_input"], fruit)
    torch.testing.assert_close(carry["ret_input"], front)
    torch.testing.assert_close(obs.aim_features, front)
    assert not carry["ret_w"].any()
    sample = fruit
    if "ret_mean" in carry:
        sample = torch.cat((fruit, fruit[:, :5] - carry["ret_mean"]), dim=-1)
    expected = 0.1 * torch.tanh(after.last_reward_delta / 8) * sample[:, :, None].expand_as(carry["ret_w"])
    if "ret_mask" in params:
        expected *= params["ret_mask"][:, None]
    obs = observe_world(after, catalog, CFG)
    _, updated = brain_actions(brain, CFG.body, params, after.brain_carry, obs, after.bodies.alive)
    torch.testing.assert_close(updated["ret_w"], expected)
    assert updated["ret_w"].abs().max() > 0.05

    missed, _, _ = resolve_step(st, torch.zeros_like(logits), carry, catalog, CFG)
    hidden, _, _ = resolve_step(st, logits, carry, catalog, CFG, record_bites=False)
    for replay in (missed, hidden):
        torch.testing.assert_close(replay.brain_carry["ret_input"], front)


def test_held_meal_uses_inventory_temperature_and_color_even_at_full_energy(catalog):
    brain, _ = _brain()
    st = _start(catalog, brain)
    st.bodies.inv_has[0, 0] = True
    st.bodies.inv_mat[0, 0] = catalog.names.index("fruit")
    st.bodies.inv_temp[0, 0] = 40
    st.bodies.energy.fill_(150)
    logits = torch.zeros(1, 13)
    logits[0, 8] = 1
    samples = torch.zeros(1, 10)
    split = act_step(st.cells, st.bodies, logits, catalog, CFG.body, st.key, samples)
    after, meal, _ = resolve_step(st, logits, st.brain_carry, catalog, CFG)
    assert not after.bodies.inv_has.any()
    assert meal.item() == split.food_eaten.item() == 60
    torch.testing.assert_close(samples, after.brain_carry["ret_input"])
    torch.testing.assert_close(samples[0, :3], catalog.color[catalog.names.index("fruit")].float() / 255)
    assert samples[0, 5].item() == pytest.approx(math.tanh(0.2), abs=1e-6)
    assert not samples[0, 6:].any()


def test_only_the_winner_of_a_contested_bite_gets_the_world_specific_color(catalog):
    cfg = replace(CFG, max_agents=2)
    brain, _ = _brain()
    fruit = catalog.names.index("fruit")
    colors = catalog.color.repeat(2, 1, 1)
    colors[1, fruit] = 75
    chem = catalog.replace(color=colors)
    pos = torch.tensor([[3, 1, 3], [5, 1, 3]], dtype=torch.int32).expand(2, 2, 3)
    st = init_world(cfg, chem, brain, rng.split(rng.key(7)), pos)
    st.bodies.facing[:] = torch.tensor([0, 2])
    st.cells.material[:, 4, 1, 3] = fruit
    logits = torch.zeros(2, 2, 13)
    logits[..., 8] = 1
    after, eaten, _ = resolve_step(st, logits, st.brain_carry, chem, cfg)
    assert (eaten.sum(-1) == 60).all()
    samples = after.brain_carry["ret_input"]
    torch.testing.assert_close(samples[eaten > 0][:, :3], colors[:, fruit].float() / 255)
    assert not samples[eaten == 0].any()
