"""Check that real action costs and prior visual choices reach the right agent on the next step."""

from dataclasses import replace

import pytest
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.genome_io import tile_genome
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import camera_bank, matter_brain_config
from evolutionary_neural_networks.scenarios.world import (
    WorldConfig,
    advance_world,
    food_energy_gain,
    init_world,
    resolve_step,
)
from evolutionary_neural_networks.scenarios.world.brain_io import brain_actions
from evolutionary_neural_networks.scenarios.world.rollout import rollout_actions
from evolutionary_neural_networks.scenarios.world.step import observe_world
from evolutionary_neural_networks.sim_adapter import native
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.tensors import tree_map

WORLD = WorldConfig(Config(10, 6, 10), max_agents=2, physics_ticks=1)


def _world(chem, config=WORLD, **options):
    brain = GrowingBrain(matter_brain_config(td_value=True, plastic_layers=True, **options))
    key = rng.key(4)
    genome = tile_genome(brain.init(key, None, None), 2)
    pos = torch.tensor([[2, 1, 3], [2, 1, 7]], dtype=torch.int32)
    state = init_world(config, chem, brain, key, pos)
    state.bodies.facing.zero_()
    state.cells.material[3, 1, 3] = chem.names.index("fruit")
    return brain, genome, state


@pytest.mark.parametrize("cost", [0.0, 0.1, 0.75])
def test_single_meal_and_missed_bite_are_charged_once_and_do_not_change_the_score(chem, cost):
    cfg = replace(WORLD, body=replace(WORLD.body, eat_cost=cost))
    brain, genome, state = _world(chem, cfg)
    obs = observe_world(state, chem, cfg, camera_bank(genome, state.brain_carry))
    logits, before = brain_actions(brain, cfg.body, genome, state.brain_carry, obs, state.bodies.alive)
    logits.zero_()
    logits[:, 8] = 1
    after, eaten, _ = resolve_step(state, logits, before, chem, cfg, snapshot=False)
    assert eaten.tolist() == [60, 0]
    assert food_energy_gain(state.bodies, after.bodies, eaten).tolist() == [50, 0]
    torch.testing.assert_close(after.brain_carry["td_cost"], torch.full((2,), cost))
    assert not before["td_cost"].any()
    assert after.last_reward_delta[1].item() == pytest.approx(0, abs=1e-5)
    view = observe_world(after, chem, cfg, camera_bank(genome, after.brain_carry))
    signal = torch.vmap(brain.sense)(genome, after.brain_carry, view)["m"]
    torch.testing.assert_close(signal, torch.tanh(torch.tensor([50 + cfg.body.life_cost, -cost]) / 8))
    assert signal[0] > 0
    if cost:
        assert signal[1] < 0
    _, updated = brain_actions(brain, cfg.body, genome, after.brain_carry, view, after.bodies.alive)
    assert not updated["td_cost"].any()
    torch.testing.assert_close(updated["hidden_shift"], 0.1 * signal[:, None, None, None] * before["hidden_trace"])


def test_dead_bodies_keep_their_memory_and_new_camera_weights_affect_the_actual_view(chem):
    brain, genome, state = _world(chem, projection_width=8)
    state.bodies.alive[1] = False
    old = tree_map(lambda x: x[1].clone(), state.brain_carry)
    genome["camera_filters"].zero_()
    genome["log_noise"].fill_(-torch.inf)
    state.brain_carry["camera_shift"][0, :, 4] = 1.0
    features = observe_world(state, chem, WORLD, camera_bank(genome, state.brain_carry), grid=brain.config.camera_grid)
    assert features.camera[0].any() and not features.camera[1].any()
    expected, memory = brain_actions(brain, WORLD.body, genome, state.brain_carry, features, state.bodies.alive)
    after, _, actual, _ = advance_world(state, genome, chem, brain, WORLD, snapshot=False)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(after.brain_carry["td_previous"], memory["td_previous"])
    torch.testing.assert_close(tree_map(lambda x: x[1], after.brain_carry), old)


@pytest.mark.parametrize("device", ["cpu", "cuda"] if native.cuda_available() else ["cpu"])
def test_batched_rollout_and_single_steps_match_with_local_learning(device):
    with torch.device(device):
        chem = compile_catalog()
        brain, genome, state = _world(chem, projection_width=16, residual_layers=2)
        batched = tree_map(lambda x: x[None], state)
        genomes = tree_map(lambda x: x[None], genome)
        for _ in range(3):
            state, _, single, _ = advance_world(state, genome, chem, brain, WORLD, snapshot=False)
            batched, _, actual, _ = advance_world(
                batched, genomes, chem, brain, WORLD, snapshot=False, policy=rollout_actions
            )
            torch.testing.assert_close(actual[0], single, atol=1e-5, rtol=1e-5)
            for name in ("td_w", "hidden_shift", "projection_shift", "camera_shift"):
                torch.testing.assert_close(batched.brain_carry[name][0], state.brain_carry[name], atol=1e-5, rtol=1e-5)
