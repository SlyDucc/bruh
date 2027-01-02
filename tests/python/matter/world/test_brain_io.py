"""Check that every architecture receives the same sensors and drives the same motors (ADR 0033)."""

from dataclasses import fields
from types import SimpleNamespace

import pytest
import torch
from _schedule_helpers import _assert_same_tree

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.growing.shared import SharedProjection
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
    assert [f.name for f in fields(BrainObs)] == [
        "spatial",
        "scalar",
        "aim_features",
        "reward_delta",
        "born",
        "camera",
        "camera_grid",
    ]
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


@pytest.fixture
def select_cuda_policy(monkeypatch, request):
    cached = rollout._cuda_policy
    cached.cache_clear()
    request.addfinalizer(cached.cache_clear)

    def capture(*key):
        return lambda *args: cached(*key)

    monkeypatch.setattr(rollout, "_can_compile_cuda", lambda: True)
    monkeypatch.setattr(rollout, "_cuda_policy", capture)
    alive = SimpleNamespace(is_cuda=True)

    def select(brain, mask=None):
        return rollout.rollout_actions(brain, BodyConfig(), None, None, None, alive, mask)

    return select


def test_cuda_rollouts_reuse_isolated_policies_after_growth(monkeypatch, select_cuda_policy):
    def compile_policy(fn, *, options, isolate_recompiles=False):
        assert isolate_recompiles
        return lambda *args: fn(*args)

    monkeypatch.setattr(torch.compiler, "compile", compile_policy)

    def policy(*, slots=0, mask=None, **settings):
        brain = make_brain(matter_brain_config(**settings), float_slots=slots)
        return select_cuda_policy(brain, mask)

    original = policy()
    assert policy(residual_layers=0) is policy(residual_layers=2) is original
    direct = policy(projection_width=0)
    assert len({original, policy(hidden_max=128), policy(slots=64), policy(mask=True), direct}) == 5
    assert policy(projection_width=0, residual_layers=2) is not direct
    assert policy() is original


def _projected_inputs(alive, depth):
    brain = make_brain(matter_brain_config(projection_width=8, residual_layers=depth, retina=False, hormones=0))
    key = rng.key(4)
    obs = BrainObs.zeros(brain.config).replace(reward_delta=torch.tensor(3.0))
    obs.spatial.fill_(0.5)
    carry = brain.initialize_carry(key, None)
    genome = brain.init(key, carry, obs)
    genome["layer_gate"].fill_(0.75)
    genome["layer_w"] *= torch.arange(2, depth + 2)[:, None, None]
    genomes, carry, obs = tree_map(lambda x: x.expand(*alive.shape, *x.shape).clone(), (genome, carry, obs))
    genomes["layer_count"][0, 0] = min(1, depth)
    genomes["layer_gate"][1, 0] = 0
    return brain, genomes, carry, obs


@pytest.mark.parametrize("field", ["layer_w", "layer_gate", "layer_count"])
@pytest.mark.parametrize("depth", [0, 1, 2])
def test_projected_policy_rejects_swapped_world_and_agent_axes(monkeypatch, select_cuda_policy, field, depth):
    monkeypatch.setattr(torch.compiler, "compile", lambda fn, **kwargs: fn)
    alive = torch.ones(2, 3, dtype=torch.bool)
    brain, genomes, carry, obs = _projected_inputs(alive, depth)
    genomes[field] = genomes[field].transpose(0, 1)
    policy = select_cuda_policy(brain)
    with pytest.raises(ValueError, match="world and agent dimensions"):
        policy(brain, BodyConfig(), genomes, carry, obs, alive)


@pytest.mark.parametrize("apply_only", [True, False])
def test_cuda_policy_respects_custom_apply(monkeypatch, select_cuda_policy, apply_only):
    class CustomBrain(GrowingBrain):
        def apply(self, genome, carry, obs):
            return BrainAction(obs.scalar[:13]), carry

    monkeypatch.setattr(torch.compiler, "compile", lambda fn, **kwargs: fn)
    alive = torch.ones(2, 3, dtype=torch.bool)
    brain, genomes, carry, obs = _projected_inputs(alive, depth=2)
    obs.scalar.fill_(0.25)
    custom = CustomBrain(brain.config)
    if apply_only:
        custom = SimpleNamespace(config=brain.config, apply=custom.apply)
    policy = select_cuda_policy(custom)
    actual = policy(custom, BodyConfig(), genomes, carry, obs, alive)
    _assert_same_tree(actual, (obs.scalar[..., :13], carry), "custom apply")


def test_projected_depth_reuses_compiled_graphs_and_matches_eager(monkeypatch, select_cuda_policy):
    graphs = []
    calls = []

    def backend(graph, inputs):
        graphs.append(graph)

        def run(*args):
            calls.append(graph)
            return graph.forward(*args)

        return run

    def compile_policy(fn, *, options, isolate_recompiles):
        return torch.compile(fn, backend=backend, fullgraph=True, isolate_recompiles=isolate_recompiles)

    monkeypatch.setattr(torch.compiler, "compile", compile_policy)
    alive = torch.tensor([[True, True], [True, False]])
    can_act = torch.tensor([[True, True], [False, True]])
    counts = []
    for depth in (0, 1, 2, 4, 0):
        brain, genomes, carry, obs = _projected_inputs(alive, depth)
        policy = select_cuda_policy(brain, can_act)
        for step in range(2):
            args = brain, BodyConfig(), genomes, carry, obs, alive, can_act
            expected = brain_actions(*args)
            calls.clear()
            actual = policy(*args)
            assert calls, f"eager fallback at depth {depth}"
            _assert_same_tree(actual, expected, f"depth {depth}, step {step}")
            carry = actual[1]
        if depth > 1:
            assert not torch.equal(actual[0][0, 0], actual[0][0, 1])
        counts.append(len(graphs))
    assert counts[0] > 0
    assert counts == [counts[0]] * len(counts)


@pytest.mark.parametrize("storage", ["dense", "packed", "quantized"])
def test_shared_matrices_preserve_readout_and_private_learning(monkeypatch, select_cuda_policy, storage):
    monkeypatch.setattr(torch.compiler, "compile", lambda fn, **kwargs: fn)
    settings = dict(synapse_slots=32, synapse_levels=7, lifetime_rigl=True) if storage == "quantized" else {}
    config = matter_brain_config(projection_width=32, residual_layers=2, **settings)
    brain = GrowingBrain(config, float_slots=32 if storage == "packed" else 0)
    key = rng.key(14)
    family = torch.vmap(lambda k: brain.prepare(brain.init(k, None, None)))(rng.split(key, 3))
    family["layer_count"][:] = torch.arange(3)
    shared, private = SharedProjection.separate(family, 4)
    alive = torch.ones(6, 2, dtype=torch.bool)
    alive[0, 1] = False
    owner = torch.arange(3).repeat(2)[:, None].expand_as(alive)
    full = tree_map(lambda x: x[owner], family)
    batch = tree_map(lambda x: x[owner], private)
    batch["shared_projection"] = shared
    # Wind and handling change the projection bias separately for each partner.
    bias = rng.normal(key, full["input_bias"].shape)
    full["input_bias"] = batch["input_bias"] = bias
    carry, obs = tree_map(
        lambda x: x.expand(*alive.shape, *x.shape).clone(), (brain.initialize_carry(key, None), BrainObs.zeros(config))
    )
    obs.camera_grid.copy_(rng.normal(key, obs.camera_grid.shape))
    obs.reward_delta.fill_(2.0)
    policy = select_cuda_policy(brain)
    for step in range(3):
        expected = brain_actions(brain, BodyConfig(), full, carry, obs, alive)
        actual = policy(brain, BodyConfig(), batch, carry, obs, alive)
        _assert_same_tree(actual, expected, f"{storage} on step {step}")
        carry = actual[1]
