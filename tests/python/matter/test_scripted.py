"""Tests for the scripted baseline agents (ADR 0012).

Synthetic observations use the layout of `agents/senses.py`: near index `f * 9 + u * 3 + r` in `(forward, up, right)`
order, so 22 is one step ahead, 14 is right, 12 is left, 16 is above, and 10 is below the body.
"""

from collections.abc import Mapping

import numpy as np
import pytest
import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.io import BrainObs
from evolutionary_neural_networks.scenarios.scripted import (
    AdaptiveForager,
    BlindForager,
    CarefulForager,
    ChainAgent,
    DamBuilder,
    FixedForager,
    RandomAgent,
    ReactiveForager,
    ScriptedListener,
    ScriptedScout,
    StepBuilder,
    WaitNearWater,
)
from evolutionary_neural_networks.scenarios.scripted.comm import ScriptedPeeker
from evolutionary_neural_networks.scenarios.scripted.scoring import (
    _BERM,
    _PLANT,
    _ROOM,
    _SEED,
    _WATER,
    _edible_scores,
    _far_berm_scores,
    _far_liquid_scores,
    _far_plant_scores,
    _far_seed_scores,
    _liquid_mask,
    _place_scores,
)
from evolutionary_neural_networks.scenarios.tasks.scripted_tasks import batched_params
from evolutionary_neural_networks.scenarios.tasks.stage3 import build_stage3_cells, make_stage3_rollout
from evolutionary_neural_networks.scenarios.world import WorldConfig, init_world, run_steps
from evolutionary_neural_networks.sim_adapter.agents.senses import material_features, sense_all
from evolutionary_neural_networks.sim_adapter.cells import Config, initial_cells
from evolutionary_neural_networks.sim_adapter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.tensors import tree_leaves, tree_map, tree_stack, updated

AGENTS = (
    RandomAgent,
    BlindForager,
    CarefulForager,
    ReactiveForager,
    WaitNearWater,
    ChainAgent,
    AdaptiveForager,
    FixedForager,
    DamBuilder,
    StepBuilder,
)
VOCAL_AGENTS = (ScriptedScout, ScriptedListener, ScriptedPeeker)
RED = (225 / 255, 80 / 255, 70 / 255)
GOLD = (200 / 255, 170 / 255, 80 / 255)
AIR = (170 / 255, 200 / 255, 235 / 255)
WATER = (40 / 255, 100 / 255, 220 / 255)
SOIL = (110 / 255, 80 / 255, 50 / 255)
CLAY = (180 / 255, 120 / 255, 90 / 255)
DAMP_SOIL = tuple(value * 0.85 for value in SOIL)
POWDER = 1.0 / 3.0
LIQUID = 2.0 / 3.0
type _Patch = Mapping[int, tuple[tuple[float, ...], float]]


def _obs(cells: _Patch | None = None, reward: float = 0.0, inv: bool = False):
    spatial = torch.zeros((54, 10))
    spatial[:, :3] = torch.tensor(AIR)
    spatial[:, 3] = 1.0
    for index, (rgb, state) in (cells or {}).items():
        spatial[index, :4] = torch.tensor((*rgb, state))
    scalar = torch.zeros(16)
    scalar[1] = scalar[15] = 1.0
    scalar[8] = float(inv)
    return BrainObs(
        spatial=spatial,
        scalar=scalar,
        aim_features=spatial[22],
        reward_delta=torch.tensor(reward, dtype=torch.float32),
        born=torch.tensor(False),
    )


def _eat_wins(logits) -> bool:
    """Return whether eating is the preferred interaction."""
    return _interact_choice(logits) == 1


def _interact_choice(logits) -> int:
    """Return the winning interact choice index (0 none, 1 eat, 2 pick, 3 place, 4 dig)."""
    return int(logits[7:13].argmax())


def _cells27(cells: _Patch) -> torch.Tensor:
    return _obs(cells).spatial[:27]


@pytest.mark.parametrize("cls", (*AGENTS, *VOCAL_AGENTS))
def test_scripted_agents_repeat_actions_and_preserve_carry(cls) -> None:
    agent = cls()
    obs = _obs({22: (RED, 0.0)})
    if cls in VOCAL_AGENTS:
        obs = obs.replace(scalar=torch.nn.functional.pad(obs.scalar, (0, 4)))
    params = agent.default_params()
    carry = agent.initialize_carry(rng.key(3), None)
    first, carry2 = agent.apply(params, carry, obs)
    repeat, again = agent.apply(params, carry, obs)
    second, carry3 = agent.apply(params, carry2, obs)
    width = 14 if cls in VOCAL_AGENTS else 13
    assert first.logits.shape == second.logits.shape == (width,)
    assert torch.equal(first.logits, repeat.logits)
    assert torch.isfinite(first.logits).all()
    for initial, nxt, repeated, last in zip(*map(tree_leaves, (carry, carry2, again, carry3)), strict=True):
        assert initial.shape == nxt.shape == last.shape
        assert initial.dtype == nxt.dtype == last.dtype
        assert torch.equal(nxt, repeated)


@pytest.mark.parametrize("cls", (*AGENTS, *VOCAL_AGENTS))
def test_scripted_agents_batch_like_individual_decisions(cls) -> None:
    """The same observation and key must give the same action alone and in a batch."""
    agent = cls()
    observations = [_obs({22: (RED, 0.0)}), _obs({14: (GOLD, POWDER)}), _obs()]
    if cls in VOCAL_AGENTS:
        observations = [obs.replace(scalar=torch.nn.functional.pad(obs.scalar, (0, 4))) for obs in observations]
    keys = rng.split(rng.key(4), 3)
    batch = tree_stack(observations)
    carries = torch.vmap(agent.initialize_carry)(keys, batch)
    assert all(x.shape[0] == 3 for x in tree_leaves(carries))
    params = agent.default_params()
    actual = torch.vmap(agent.apply)(batched_params(params, 3), carries, batch)
    assert actual[0].logits.shape == (3, 14 if cls in VOCAL_AGENTS else 13)
    assert torch.isfinite(actual[0].logits).all()
    expected = tree_stack(
        [
            agent.apply(params, agent.initialize_carry(key, obs), obs)
            for key, obs in zip(keys, observations, strict=True)
        ]
    )
    for batched, single in zip(tree_leaves(actual), tree_leaves(expected), strict=True):
        torch.testing.assert_close(batched, single, rtol=0, atol=0)


def test_near_layout_aims_match_senses() -> None:
    agent = ReactiveForager()
    cases = {22: (0.0, 0.0), 14: (0.0, 0.9), 12: (0.0, -0.9), 16: (0.9, 0.0), 10: (-0.9, 0.0)}
    for index, (pitch, yaw) in cases.items():
        carry = agent.initialize_carry(rng.key(0), None)
        action, _carry = agent.apply(agent.default_params(), carry, _obs({index: (RED, 0.0)}))
        logits = action.logits
        assert _eat_wins(logits), index
        assert logits[4] == pytest.approx(pitch, abs=0.01), index
        assert logits[5] == pytest.approx(yaw, abs=0.01), index


@pytest.mark.parametrize("skip_bricks", [False, True])
def test_reactive_forager_can_skip_bricks(skip_bricks) -> None:
    """A brick passes for red fruit unless the forager skips bricks. Fruit is food either way."""
    agent = ReactiveForager(skip_bricks=skip_bricks)
    carry = agent.initialize_carry(rng.key(0), None)
    brick = (165 / 255, 80 / 255, 60 / 255)
    for color, eats in ((RED, True), (brick, not skip_bricks)):
        action, _carry = agent.apply(agent.default_params(), carry, _obs({22: (color, 0.0)}))
        assert _eat_wins(action.logits) == eats


def _far_block(*parts: tuple[tuple[float, ...], int]) -> np.ndarray:
    """Return the mean channels of one far block from `(prototype, cell count)` parts."""
    total = sum(count for _proto, count in parts)
    block = np.zeros((10,), dtype=np.float32)
    block[:5] = sum(np.asarray(proto) * count for proto, count in parts) / total
    return block


def test_scoring_prototypes_match_the_catalog() -> None:
    chem = compile_catalog()
    table = np.asarray(material_features(chem))
    names = ("air", "soil", "rock", "bedrock", "water", "clay", "seed", "plant")
    for name, proto in zip(names, (*_ROOM, _WATER, _BERM, _SEED, _PLANT), strict=True):
        np.testing.assert_allclose(proto, table[chem.names.index(name)], atol=1e-3, err_msg=name)


def test_far_scores_return_the_share_of_one_cell_among_sky_and_soil() -> None:
    """One target cell in a block of 27 scores its share; the same block without it scores zero."""
    sky, soil, stone, shell = _ROOM
    cases = ((_far_berm_scores, _BERM), (_far_seed_scores, _SEED), (_far_plant_scores, _PLANT))
    for score, target in cases:
        cells = np.zeros((27, 10), dtype=np.float32)
        cells[4] = _far_block((sky, 16), (soil, 8), (stone, 2), (target, 1))
        cells[5] = _far_block((sky, 16), (soil, 8), (stone, 2), (shell, 1))
        cells[1] = _far_block((target, 1))  # below body level
        shares = score(torch.as_tensor(cells))
        assert shares[4] == pytest.approx(1 / 27, abs=1e-3), score.__name__
        assert shares[5] == pytest.approx(0.0, abs=1e-3), score.__name__
        assert shares[1] == -1.0 and shares[7] == -1.0, score.__name__


def test_chain_agent_sees_and_digs_a_berm_that_hides_the_water() -> None:
    """The sealed Stage 3 basin shows no water, so the dig must not wait for it."""
    chem = compile_catalog()
    cfg = WorldConfig(grid=Config(16, 10, 16), max_agents=1, physics_ticks=1)
    agent = ChainAgent()
    cells, _spawn, meta = build_stage3_cells(cfg.grid, chem, seed=30000, side=0)
    berm_x, _y, berm_z = (int(v) for v in meta["berm"][4])
    material = torch.where(cells.material == chem.names.index("seed"), chem.names.index("air"), cells.material)
    cells = cells.replace(material=material)
    for distance in (1, 4):
        spawn = np.asarray([[berm_x + distance, 3, berm_z]], dtype=np.int32)
        bodies = init_world(cfg, chem, agent, rng.key(0), spawn_pos=spawn, cells=cells).bodies
        spatial, _scalar, _aim = sense_all(
            cells, bodies.replace(facing=torch.tensor([2], dtype=torch.int32)), chem, cfg.body
        )
        assert not _liquid_mask(spatial[0, :27]).any()
        carry = agent.initialize_carry(rng.key(0), None) | {"phase": torch.tensor(1, dtype=torch.int32)}
        action, after = agent.apply(agent.default_params(), carry, _obs(inv=True).replace(spatial=spatial[0]))
        if distance == 1:
            assert _interact_choice(action.logits) == 4 and bool(after["dug"])
        else:
            assert float(_far_berm_scores(spatial[0, 27:]).max()) > 0.02
            assert float(action.logits[1]) > 0.5 and _interact_choice(action.logits) == 0


@pytest.mark.slow
@pytest.mark.parametrize("evaporation", [True, False])
def test_chain_agent_digs_and_floods_stage3_worlds_slow(evaporation: bool) -> None:
    """Every side of the Stage 3 room gets a dug berm and a flooded terrace."""
    chem = compile_catalog()
    if not evaporation:
        water, air = chem.names.index("water"), chem.names.index("air")
        chem = chem.replace(chance=updated(chem.chance, (water, air), 0.0))
    cfg = WorldConfig(grid=Config(16, 10, 16), max_agents=1, physics_ticks=4)
    agent = ChainAgent()
    states, berms, terraces = [], [], []
    for world in (0, 1, 2, 3, 22, 26, 27, 35):
        side = world % 4
        cells, spawn, meta = build_stage3_cells(cfg.grid, chem, seed=50000 + world, side=side)
        states.append(init_world(cfg, chem, agent, rng.key(side), spawn_pos=spawn, cells=cells))
        berms.append(meta["berm_mask"])
        terraces.append(meta["terrace_mask"])
    genomes = tree_map(lambda x: x.expand(len(states), 1, *x.shape), agent.default_params())
    rollout = make_stage3_rollout(chem, agent, cfg, 200)
    out = rollout(tree_stack(states), genomes, torch.tensor(np.stack(berms)), torch.tensor(np.stack(terraces)))
    assert out[2].all(), "berm dug"
    assert out[3].all(), "water on the terrace"


def test_place_scores_need_air_above_damp_soil() -> None:
    batch = torch.stack(
        [
            _cells27({19: (DAMP_SOIL, POWDER)}),
            _cells27({19: (SOIL, POWDER)}),
            _cells27({19: (DAMP_SOIL, POWDER), 22: (WATER, LIQUID)}),
        ]
    )
    scores = torch.vmap(_place_scores)(batch)[:, 22]
    assert scores[0] > 0.5 and (scores[1:] < 0.0).all()


def test_chain_agent_turns_at_water_while_it_looks_for_a_planting_spot() -> None:
    agent = ChainAgent()
    carry = agent.initialize_carry(rng.key(0), None) | {"phase": torch.tensor(2, dtype=torch.int32)}
    action, _carry = agent.apply(agent.default_params(), carry, _obs({22: (WATER, LIQUID)}, inv=True))
    assert abs(float(action.logits[0])) > 0.5
    assert float(action.logits[1]) == pytest.approx(0.0, abs=0.01)


def test_chain_harvest_guards_the_plant_and_eats_only_its_fruit() -> None:
    agent = ChainAgent()
    carry = agent.initialize_carry(rng.key(0), None) | {"phase": torch.tensor(3, dtype=torch.int32)}
    green = tuple(_PLANT[:3])
    guard, _carry = agent.apply(agent.default_params(), carry, _obs({22: (green, 0.0)}))
    assert not guard.logits[:7].any() and _interact_choice(guard.logits) == 0
    side, _carry = agent.apply(agent.default_params(), carry, _obs({22: (green, 0.0), 14: (RED, 0.0)}))
    assert _eat_wins(side.logits) and float(side.logits[5]) > 0.5
    top, _carry = agent.apply(agent.default_params(), carry, _obs({22: (green, 0.0), 25: (RED, 0.0)}))
    assert _eat_wins(top.logits) and float(top.logits[3]) > 0.5 and float(top.logits[1]) == 0.0


def test_starving_chain_agent_eats_the_carried_seed() -> None:
    agent = ChainAgent()
    carry = agent.initialize_carry(rng.key(0), None) | {"phase": torch.tensor(2, dtype=torch.int32)}
    for health, eats in ((1.0, False), (0.2, True)):
        obs = _obs(inv=True)
        obs = obs.replace(scalar=updated(obs.scalar, 1, health))
        action, _carry = agent.apply(agent.default_params(), carry, obs)
        assert _eat_wins(action.logits) == eats
        assert (float(action.logits[4]) > 0.5) == eats


def test_far_scores_pool_basin_and_seed_blocks() -> None:
    basin_rgb = tuple(((18 * w + 9 * r) / 27.0) for w, r in zip(WATER, (130 / 255, 130 / 255, 135 / 255), strict=True))
    cells = _cells27({5: (basin_rgb, 0.44), 4: (GOLD, 0.74)})
    gold = torch.tensor([GOLD])
    assert float(_far_liquid_scores(cells)[5]) > 0.22
    assert float(_edible_scores(cells, gold, far=True)[4]) > 0.65
    assert float(_edible_scores(cells, gold)[4]) < 0.0


def test_chain_agent_advances_only_after_pick_dig_see_place() -> None:
    agent = ChainAgent()
    params = agent.default_params()
    carry = agent.initialize_carry(rng.key(0), None)
    _a, carry = agent.apply(params, carry, _obs(inv=False))
    assert int(carry["phase"]) == 0
    _a, carry = agent.apply(params, carry, _obs(inv=True))
    assert int(carry["phase"]) == 1
    _a, carry = agent.apply(params, carry, _obs({16: (WATER, LIQUID)}, inv=True))
    assert int(carry["phase"]) == 1 and not bool(carry["dug"])
    dig_obs = _obs({22: (CLAY, POWDER)}, inv=True)
    action, carry = agent.apply(params, carry, dig_obs)
    assert _interact_choice(action.logits) == 4
    assert int(carry["phase"]) == 1 and bool(carry["dug"])
    _a, carry = agent.apply(params, carry, _obs({16: (WATER, LIQUID)}, inv=True))
    assert int(carry["phase"]) == 2
    _a, carry = agent.apply(params, carry, _obs(inv=True))
    assert int(carry["phase"]) == 2
    place_obs = _obs({19: (DAMP_SOIL, POWDER)}, inv=False)
    action, carry = agent.apply(params, carry, place_obs)
    assert _interact_choice(action.logits) == 3
    assert int(carry["phase"]) == 3


def test_adaptive_flips_after_negative_reward_fixed_does_not() -> None:
    ahead_red = {22: (RED, 0.0), 14: (GOLD, 1.0 / 3.0)}
    adaptive = AdaptiveForager()
    carry = adaptive.initialize_carry(rng.key(0), None)
    first, carry = adaptive.apply(adaptive.default_params(), carry, _obs(ahead_red))
    assert _eat_wins(first.logits)
    assert float(first.logits[5]) == pytest.approx(0.0, abs=0.01)
    assert bool(carry["pending_a"])
    second, carry = adaptive.apply(adaptive.default_params(), carry, _obs(ahead_red, reward=-20.0))
    assert float(carry["val_a"]) == pytest.approx(-10.0, abs=0.01)
    logits = second.logits
    assert _eat_wins(logits)
    assert float(logits[5]) > 0.33

    fixed = FixedForager()
    carry = fixed.initialize_carry(rng.key(0), None)
    _first, carry = fixed.apply(fixed.default_params(), carry, _obs(ahead_red))
    second, _carry = fixed.apply(fixed.default_params(), carry, _obs(ahead_red, reward=-20.0))
    logits = second.logits
    assert _eat_wins(logits)
    assert float(logits[5]) == pytest.approx(0.0, abs=0.01)


def test_careful_forager_turns_at_a_gap_and_walks_on_solid_floor() -> None:
    agent = CarefulForager()
    floor, food = {19: (SOIL, POWDER)}, {23: (RED, 0.0), 20: (SOIL, POWDER)}
    for seed in range(20):
        carry = agent.initialize_carry(rng.key(seed), None)
        # Red food ahead and to the right pulls the forager forward.
        safe, _ = agent.apply({}, carry, _obs({**floor, **food}))
        gap, _ = agent.apply({}, carry, _obs(food))
        assert float(safe.logits[1]) > 0.0 and float(safe.logits[0]) == 0.0
        assert float(gap.logits[1]) == 0.0 and float(gap.logits[0]) != 0.0
        beside, _ = agent.apply({}, carry, _obs({**floor, 14: (GOLD, POWDER), 13: (SOIL, 0.0)}))
        assert float(beside.logits[2]) == 0.0


def test_blind_patrol_walks_and_bites_ahead_then_bites_to_the_right() -> None:
    agent = BlindForager(patrol=True)
    carry = agent.initialize_carry(rng.key(0), None)
    for step in range(180):
        action, carry = agent.apply({}, carry, _obs())
        turn, fwd, side, jump, pitch, yaw = action.logits[:6].tolist()
        stands = step % 2 == 1
        assert (fwd > 0.0, yaw > 0.0, turn > 0.0) == (not stands, stands, step in (89, 179))
        assert min(turn, fwd, yaw) == side == jump == pitch == 0.0
        assert int(action.logits[7:13].argmax()) == 1  # eat


@pytest.mark.parametrize("patrol", [False, True])
def test_blind_forager_ignores_every_sense(patrol) -> None:
    agent = BlindForager(patrol=patrol)
    carry = agent.initialize_carry(rng.key(7), None)
    for _step in range(3):
        dark, next_carry = agent.apply({}, carry, _obs())
        lit, _ = agent.apply({}, carry, _obs({22: (RED, 0.0)}, reward=-20.0))
        assert torch.equal(dark.logits, lit.logits)
        assert _eat_wins(dark.logits)
        carry = next_carry


def test_random_agent_deterministic_for_fixed_seed() -> None:
    agent = RandomAgent()
    obs = _obs()
    _a1, carry_a = agent.apply({}, agent.initialize_carry(rng.key(7), None), obs)
    _a2, carry_b = agent.apply({}, agent.initialize_carry(rng.key(7), None), obs)
    seq_a = []
    seq_b = []
    for _step in range(3):
        out_a, carry_a = agent.apply({}, carry_a, obs)
        out_b, carry_b = agent.apply({}, carry_b, obs)
        seq_a.append(out_a.logits)
        seq_b.append(out_b.logits)
    for left, right in zip(seq_a, seq_b, strict=True):
        assert torch.equal(left, right)
    _a3, carry_c = agent.apply({}, agent.initialize_carry(rng.key(8), None), obs)
    seq_c = []
    for _step in range(3):
        out_c, carry_c = agent.apply({}, carry_c, obs)
        seq_c.append(out_c.logits)
    assert any(not torch.equal(left, right) for left, right in zip(seq_a, seq_c, strict=True))


def test_world_rollout_with_scripted_agent(chem: Chemistry) -> None:
    cfg = WorldConfig(grid=Config(8, 8, 8), max_agents=2, physics_ticks=2)
    cells = initial_cells(cfg.grid, chem)
    agent = ReactiveForager()
    state = init_world(cfg, chem, agent, rng.key(0), cells=cells)
    genomes = batched_params(agent.default_params(), 2)
    final, metrics = run_steps(state, genomes, chem, agent, cfg, 3)
    assert metrics["food_eaten"].shape == (3, 2)
    assert float(final.step) == 3.0
    assert bool(torch.all(torch.isfinite(final.bodies.energy)))
