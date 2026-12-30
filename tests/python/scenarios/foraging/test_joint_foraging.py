"""Exercise the recurrent readout, the ecosystem transition, and its viewer recording together."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.io import CAMERA_INPUTS, N_ACTIONS
from evolutionary_neural_networks.scenarios.evaluation.foraging import holdout_pairs
from evolutionary_neural_networks.scenarios.foraging import memory
from evolutionary_neural_networks.scenarios.foraging.benchmark import Ecosystem, evaluate
from evolutionary_neural_networks.scenarios.foraging.checkpoint import initialize, save
from evolutionary_neural_networks.scenarios.foraging.policy import LOCAL
from evolutionary_neural_networks.scenarios.foraging.rollout import FIELDS, transition
from evolutionary_neural_networks.scenarios.foraging.train import options
from evolutionary_neural_networks.scenarios.stage_common import single_grouped
from evolutionary_neural_networks.scenarios.world import WorldConfig, init_world
from evolutionary_neural_networks.scenarios.world.brain_io import brain_actions
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.sim_adapter.chemistry import compile_catalog
from evolutionary_neural_networks.viewer.replay import RecordedForaging
from evolutionary_neural_networks.viewer.runs import discover


def test_same_visible_cue_changes_the_next_choice_according_to_the_experienced_outcome():
    agent = replace(initialize(813), lifetime_rate=0.8)
    layout = agent.policy.layout
    _, motor, tool = layout.split(agent.weights)
    motor[0, -1] = 5
    tool[0, layout.shared] = 0.25
    cfg = WorldConfig(Config(10, 6, 10), max_agents=2, physics_ticks=1)
    chem = compile_catalog()
    item = chem.names.index("seed")
    prices = chem.energy.repeat(2, 1)
    prices[:, item] = torch.tensor([-1.0, 5.0])
    pos = torch.tensor([[3, 1, 3], [3, 1, 6]], dtype=torch.int32).expand(2, 2, 3)
    state = init_world(cfg, chem, agent.brain, randomness.split(randomness.key(7)), pos)
    state.bodies.facing.zero_()
    state.cells.material[:, 4, 1, [3, 6]] = item
    state = state.replace(brain_carry={**state.brain_carry, "experience": memory.start(state.bodies.energy)})
    params = single_grouped(agent.genome, 2, 2)

    def next_step(start):
        return transition(
            start,
            params,
            chem.replace(energy=prices),
            agent.brain,
            cfg,
            agent=agent,
            plan=None,
            interval=0,
            epsilon=0,
            training=False,
            rate_tick=None,
            policy=brain_actions,
        )

    after, first = next_step(state)
    assert (first["actions"][..., 8] == 1).all()
    assert (after.last_reward_delta[0] < 0).all() and (after.last_reward_delta[1] > 0).all()
    # Present exactly the same visual scene to isolate the association from a change in the target.
    again, second = next_step(after.replace(cells=state.cells))
    assert (second["actions"][0, :, 7] == 1).all()
    assert (second["actions"][1, :, 8] == 1).all()
    assert torch.equal(state.bodies.pos, again.bodies.pos)
    torch.testing.assert_close(again.brain_carry["ret_input"][0], after.brain_carry["ret_input"][0])


def test_signed_feedback_and_executed_actions_reach_the_next_step():
    agent = initialize(813)
    env = Ecosystem(8, 3, 0.0)
    pairs = holdout_pairs(2)
    _, train = next(env.episodes(agent, pairs, 1.0, True))
    _, recorded = next(env.episodes(agent, pairs, 1.0, False))
    rows = train["samples"]
    actions = recorded["actions"]
    frames = recorded["frames"]
    live = frames[..., FIELDS.index("alive")] > 0
    reward = frames[..., FIELDS.index("after_energy")] - frames[..., FIELDS.index("energy")]
    torch.testing.assert_close(rows[..., -3], torch.where(live, reward, 0), rtol=0, atol=0)
    decoded = agent.policy.actions.commands(rows[..., -6:-3].long())
    torch.testing.assert_close(decoded[live], actions[live])
    first = (
        agent.policy.layout.projected + CAMERA_INPUTS + agent.brain.config.scalar_inputs + agent.policy.active.numel()
    )
    previous = rows[..., first : first + N_ACTIONS]
    assert previous[:, 0].count_nonzero() == 0
    mask = live[:, 1:]
    torch.testing.assert_close(previous[:, 1:][mask], actions[:, :-1][mask])
    torch.testing.assert_close(rows[:, 1:, ..., -LOCAL - 11][mask], (reward[:, :-1] / 40)[mask])
    assert rows[:, 1:, ..., -LOCAL - 10 : -LOCAL - 7].count_nonzero() > 0


def test_executed_command_can_reverse_the_next_move():
    agent = initialize(813)
    policy = agent.policy
    motor = policy.layout.split(agent.weights).motor
    previous = CAMERA_INPUTS + agent.brain.config.scalar_inputs + policy.active.numel()
    motor[1, -1] = 1
    motor[2, previous + 1] = 2
    _, recorded = next(Ecosystem(3, 0, 0.0).episodes(agent, holdout_pairs(2), 0.0, False))
    motion = recorded["actions"][..., :3]
    expected = torch.tensor([[0.0, 1, 0], [0, -1, 0], [0, 1, 0]])
    torch.testing.assert_close(motion, expected[None, :, None].expand_as(motion))


def test_transfer_round_trip_and_corrupt_readout(tmp_path):
    agent = initialize(314)
    agent = replace(agent, weights=torch.linspace(-0.5, 0.5, len(agent.weights)))
    dest = tmp_path / "model"
    save(dest, agent, 3)
    other = initialize(999, dest)
    torch.testing.assert_close(other.weights, agent.weights)
    torch.testing.assert_close(other.genome["input_w"], agent.genome["input_w"])
    assert not initialize(999, dest / "body.npz").weights.any()
    with pytest.raises(FileExistsError):
        save(dest, agent, 4)
    np.savez(dest / "values.npz", weights=[1.0], active=[0])
    with pytest.raises(ValueError, match="do not match"):
        initialize(999, dest)


@pytest.mark.parametrize("interval", [0, 3])
def test_joint_commands_replay_both_agents_with_correct_energy(tmp_path, interval):
    agent = initialize(91)
    env = Ecosystem(7, interval, 0.05)
    dest = tmp_path / "record"
    stats = evaluate(agent, env, holdout_pairs(2), 1.0, dest, recording=True)
    assert 0 <= stats["fed"] <= 1
    with np.load(dest / "foraging-replay.npz") as recording:
        assert recording["fruit_decays_to_seed"].item() is True
    item = discover([dest])[str(dest)]
    assert item["stage"] == ("stage2" if interval else "stage1")
    with np.load(dest / "trace.npz") as z:
        frames = z["frames"]
    for i, x in enumerate(frames):
        sim = RecordedForaging(item, i)
        sim.reset_state()
        assert sim._chem.age_into[sim._chem.names.index("fruit")] == sim._chem.names.index("seed")
        for t in range(sim.limit):
            sim.step_once()
            b = sim._state.bodies
            np.testing.assert_array_equal(b.energy.numpy(), x[t, :, FIELDS.index("after_energy")])
            np.testing.assert_array_equal(b.pos.numpy(), x[t, :, 15:18])
            np.testing.assert_array_equal(sim.foraging.delta.numpy(), x[t, :, FIELDS.index("reward")])


def test_stage2_rejects_schedule_without_change():
    with pytest.raises(SystemExit):
        options(["--out", "test", "--stage", "2", "--steps", "100", "--interval", "100"])


@pytest.mark.parametrize("flag", ["--extra-food-density", "--transfer-ridge"])
@pytest.mark.parametrize("value", ["nan", "-0.1"])
def test_reject_invalid_fit_options_before_collecting_any_worlds(flag, value):
    with pytest.raises(SystemExit):
        options(["--out", "test", flag, value])
