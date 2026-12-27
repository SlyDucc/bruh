"""Check that every architecture receives the same sensors and drives the same motors (ADR 0033)."""

from dataclasses import fields
from types import SimpleNamespace

import pytest
import torch
from _schedule_helpers import _assert_same_tree

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.io import (
    ARCHITECTURES,
    BrainAction,
    BrainConfig,
    BrainObs,
    matter_brain_config,
)
from evolutionary_neural_networks.brains.registry import make_brain
from evolutionary_neural_networks.scenarios.world import WorldConfig, act_step, init_world, resolve_step, rollout
from evolutionary_neural_networks.scenarios.world.brain_io import brain_actions, brain_step, observations
from evolutionary_neural_networks.sim_adapter.agents import BodyConfig
from evolutionary_neural_networks.sim_adapter.cells import Config
from evolutionary_neural_networks.tensors import tree_map


@pytest.mark.parametrize("architecture", ARCHITECTURES)
@pytest.mark.parametrize("channels,scalars,outputs", [(0, 16, 13), (2, 20, 14)])
def test_every_architecture_keeps_its_action_and_memory(architecture, channels, scalars, outputs):
    body = BodyConfig(signal_channels=channels)
    config = matter_brain_config(architecture=architecture, scalar_inputs=scalars, n_outputs=outputs)
    brain = make_brain(config)
    key = rng.key(4)
    obs = BrainObs.zeros(config).replace(reward_delta=torch.tensor(3.0))
    carry = brain.initialize_carry(key, None)
    genome = brain.init(key, carry, obs)

    apply = brain_step(brain, body)
    for step in range(2):
        checked = apply(genome, carry, obs)
        direct = brain.apply(genome, carry, obs)
        assert checked[0].logits.shape == (outputs,)
        assert checked[0].logits.dtype == torch.float32
        _assert_same_tree(checked, direct, f"{architecture} step {step}")
        carry = checked[1]


class _Echo:
    def apply(self, params, carry, obs):
        return BrainAction(params), obs


def test_batched_brain_only_receives_its_senses_and_feedback():
    assert [f.name for f in fields(BrainObs)] == ["spatial", "scalar", "aim_features", "reward_delta", "born"]
    assert [f.name for f in fields(BrainAction)] == ["logits"]
    senses = tuple(
        torch.arange(6 * n, dtype=torch.float32).reshape(2, 3, *shape)
        for n, shape in ((540, (54, 10)), (16, (16,)), (10, (10,)))
    )
    obs = observations(senses, torch.arange(1, 7, dtype=torch.float32).reshape(2, 3))
    carry = tree_map(torch.zeros_like, obs)
    params = torch.arange(6 * 13, dtype=torch.float32).reshape(2, 3, 13)
    alive = torch.tensor([[True, True, False], [True, False, True]])
    can_act = torch.tensor([[True, False, True], [False, True, True]])
    logits, seen = brain_actions(_Echo(), BodyConfig(), params, carry, obs, alive, can_act)
    assert torch.equal(logits[0, 0], params[0, 0])
    assert torch.equal(logits[1, 2], params[1, 2])
    assert not logits[0, 1:].any()
    assert not logits[1, :2].any()
    for actual, expected in zip((seen.spatial, seen.scalar, seen.aim_features), senses, strict=True):
        assert torch.equal(actual[alive], expected[alive])
        assert not actual[~alive].any()
    assert seen.reward_delta.tolist() == [[1, 2, 0], [4, 0, 6]]
    assert not seen.born.any()


@pytest.mark.parametrize("width", [13, 15])
def test_wrong_width_is_rejected_before_motor_resolution(width):
    body = BodyConfig(signal_channels=2)
    obs = BrainObs.zeros(BrainConfig(scalar_inputs=20, n_outputs=14))
    with pytest.raises(ValueError, match="logits"):
        brain_step(_Echo(), body)(torch.zeros(width), None, obs)


@pytest.mark.parametrize(
    "shape,dtype",
    [((1, 13), torch.float32), ((1, 15), torch.float32), ((2, 14), torch.float32), ((1, 14), torch.int32)],
)
def test_motor_entry_points_reject_invalid_batches(chem, canonical_logit_brain, shape, dtype):
    body = BodyConfig(signal_channels=2)
    cfg = WorldConfig(Config(4, 4, 4), body=body, max_agents=1)
    state = init_world(cfg, chem, canonical_logit_brain, rng.key(0))
    logits = torch.zeros(shape, dtype=dtype)
    with pytest.raises(ValueError, match="expected logits"):
        act_step(state.cells, state.bodies, logits, chem, body, state.key)
    with pytest.raises(ValueError, match="expected logits"):
        resolve_step(state, logits, state.brain_carry, chem, cfg)


def test_incompatible_inputs_fail_before_the_brain_runs():
    with pytest.raises(ValueError, match="spatial"):
        brain_step(make_brain(matter_brain_config(spatial_cells=55)), BodyConfig())
    with pytest.raises(ValueError, match="scalar inputs"):
        brain_step(make_brain(matter_brain_config()), BodyConfig(signal_channels=1))
    apply = brain_step(_Echo(), BodyConfig())
    obs = BrainObs.zeros(BrainConfig())
    with pytest.raises(ValueError, match="aim_features"):
        apply(torch.zeros(13), None, obs.replace(aim_features=torch.zeros(11)))
    with pytest.raises(ValueError, match="scalar"):
        apply(torch.zeros(13), None, obs.replace(scalar=obs.scalar.int()))
    with pytest.raises(ValueError, match="logits"):
        apply(torch.zeros(13, dtype=torch.int32), None, obs)


def test_cuda_rollouts_reuse_isolated_policies_after_growth(monkeypatch, request):
    def compile_policy(fn, *, options, isolate_recompiles=False):
        assert fn is brain_actions
        assert isolate_recompiles
        policy_id = object()
        return lambda *args: policy_id

    monkeypatch.setattr(rollout, "_can_compile_cuda", lambda: True)
    monkeypatch.setattr(torch.compiler, "compile", compile_policy)
    rollout._cuda_policy.cache_clear()
    request.addfinalizer(rollout._cuda_policy.cache_clear)
    alive = SimpleNamespace(is_cuda=True)

    def policy(*, slots=0, mask=None, **settings):
        brain = make_brain(matter_brain_config(**settings), float_slots=slots)
        return rollout.rollout_actions(brain, BodyConfig(), None, None, None, alive, mask)

    original = policy()
    assert len({original, policy(hidden_max=128), policy(residual_layers=2), policy(slots=64), policy(mask=alive)}) == 5
    assert policy() is original
