"""Check structural edits and crossover when memory width and plastic source width differ."""

import pytest
import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import BrainObs, matter_brain_config
from evolutionary_neural_networks.brains.mutate import growing_crosser
from evolutionary_neural_networks.brains.mutate.structure import (
    add_connection,
    add_neuron,
    add_retina_channel,
    del_connection,
    del_neuron,
    del_retina_channel,
)

KEY = randomness.key(123)
KEYS = randomness.split(KEY, 32)


def test_first_memory_preserves_a_noise_free_recurrent_policy():
    config = matter_brain_config(hidden_max=1, n_outputs=1, projection_width=5, init_conns=3)
    brain = GrowingBrain(config)
    parent = brain.init(KEY, None, None)
    parent["log_noise"].fill_(-torch.inf)
    parent["retain"].fill_(0.9)
    child = add_neuron(KEY, parent, 1.0, n_out=1)
    assert child["node_mask"].tolist() == [1, 1]
    assert child["conn_mask"][0].sum() == 3
    assert torch.equal(child["w0"][0], parent["w0"][1])
    half = parent["input_w"][:, brain.state_start + 1] / 2
    assert half.any()
    assert torch.equal(child["input_w"][:, brain.state_start : brain.state_start + 2], half[:, None].expand(-1, 2))
    assert torch.equal(child["input_w"][:, -96:], parent["input_w"][:, -96:])

    a = b = brain.initialize_carry(KEY, None)
    obs = BrainObs.zeros(config)
    for reward in (0.0, 8.0, -4.0):
        obs = obs.replace(scalar=torch.ones_like(obs.scalar), reward_delta=torch.tensor(reward))
        original, a = brain.apply(parent, a, obs)
        action, b = brain.apply(child, b, obs)
        torch.testing.assert_close(action.logits, original.logits)
        torch.testing.assert_close(b["state"][0], b["state"][1])
        assert b["state"][0] != 0


def test_delete_then_reuse_a_slot_beyond_projection_width():
    config = matter_brain_config(hidden_max=144, n_outputs=1, residual_layers=3, stdp=True, input_rules=True)
    brain = GrowingBrain(config)
    parent = brain.init(KEY, None, None)
    slot = 143
    column = brain.state_start + slot
    parent["node_mask"][slot] = 1
    parent["conn_mask"][slot] = 1
    parent["w0"][slot] = 2
    parent["layer_w"].fill_(3)
    parent["hormone_emit"][:, slot] = 4
    deleted = del_neuron(KEY, parent, 1.0, n_out=1)
    assert not deleted["node_mask"][slot]
    for name in ("w0", "conn_mask"):
        assert not deleted[name][slot].any()
        assert torch.equal(deleted[name][-1], parent[name][-1])
    assert not deleted["input_w"][:, column].any()
    assert not deleted["hormone_emit"][:, slot].any()

    deleted["node_mask"][:slot] = 1
    deleted["conn_mask"][0, 1] = 1
    deleted["w0"][0, 1] = 0.7
    deleted["input_w"][:, column] = 8
    deleted["w0"][slot] = 9
    for name in ("hormone_rec_gain", "stdp_f", "rule_offset"):
        deleted[name][..., slot] = 7
    child = add_neuron(KEY, deleted, 1.0, n_out=1)
    assert child["node_mask"].all()
    for name in ("conn_mask", "w0", "retain", "oja"):
        assert torch.equal(child[name][slot], deleted[name][0])
    for name in ("hormone_rec_gain", "stdp_f", "rule_offset"):
        assert not child[name][..., slot].any()
    assert torch.equal(child["input_w"][:, column], deleted["input_w"][:, brain.state_start] / 2)
    assert torch.equal(child["layer_w"], parent["layer_w"])
    torch.testing.assert_close(add_neuron(KEY, child, 1.0, n_out=1), child)


def test_projected_retina_edits_leave_all_plastic_sources_available():
    config = matter_brain_config(
        hidden_max=8, n_outputs=1, projection_width=5, retina_out_channels=3, retina_evolve=True, init_conns=5
    )
    parent = GrowingBrain(config).init(KEY, None, None)
    added = add_retina_channel(KEY, parent, 1.0)
    assert added["ret_mask"].tolist() == [1, 1, 1]
    deleted = del_retina_channel(KEY, added, 1.0)
    assert deleted["ret_mask"].sum() == 2
    for name in ("conn_mask", "w0"):
        assert torch.equal(added[name], parent[name])
        assert torch.equal(deleted[name], parent[name])

    def rewire(key):
        drop, add = randomness.split(key)
        fewer = del_connection(drop, deleted, 1.0)
        return fewer["conn_mask"], add_connection(add, fewer, 1.0)["conn_mask"]

    missing, restored = torch.vmap(rewire)(KEYS)
    assert (missing.sum(dim=(1, 2)) == 4).all()
    assert (missing[:, -1] == 0).any(dim=0).all()
    assert torch.equal(restored, parent["conn_mask"].expand_as(restored))


def test_base_projection_crosses_rows_with_their_feedback_columns():
    config = matter_brain_config(hidden_max=7, n_outputs=2, projection_width=4, residual_layers=0)
    one = GrowingBrain(config).init(KEY, None, None)
    one["node_mask"].fill_(1)
    one["conn_mask"].fill_(1)
    genes = ("input_w", "w0", "retain", "camera_filters")
    one.update({name: torch.ones_like(one[name]) for name in genes})
    two = {**one, **{name: 2 * one[name] for name in genes}}
    children = torch.vmap(growing_crosser(config), in_dims=(0, None, None))(KEYS, one, two)
    sources = children["retain"]
    assert (sources == 1).any(dim=0).all() and (sources == 2).any(dim=0).all()
    assert torch.equal(children["w0"], sources[:, :, None].expand_as(children["w0"]))
    feedback = children["input_w"][:, :, -sources.shape[-1] - 96 : -96]
    filters = children["camera_filters"]
    assert torch.equal(filters, filters[:, :, :1].expand_as(filters))
    expected = filters[:, :, 0].repeat_interleave(4, dim=1).repeat(1, 3)
    camera = children["input_w"][:, :, -96:]
    assert torch.equal(camera, expected[:, None, :].expand_as(camera))
    assert torch.equal(feedback, sources[:, None, :].expand_as(feedback))
    assert children["layer_gate"].shape == (len(KEYS), 0)
    assert (children["layer_count"] == 0).all()


@pytest.mark.parametrize("width", [0, 5])
def test_extra_matrices_and_gates_stay_with_the_parent_that_supplies_depth(width):
    config = matter_brain_config(hidden_max=3, n_outputs=2, projection_width=width, residual_layers=4)
    short = GrowingBrain(config).init(KEY, None, None)
    deep = {**short, "layer_gate": -torch.ones_like(short["layer_gate"]), "layer_w": -torch.ones_like(short["layer_w"])}
    short["layer_count"] = torch.tensor(2)
    common = 2
    short["layer_w"][:common] = 1
    short["layer_gate"][:common] = 1
    cross = torch.vmap(growing_crosser(config), in_dims=(0, None, None))
    for children in (cross(KEYS, short, deep), cross(KEYS, deep, short)):
        depths = children["layer_count"]
        assert set(depths.tolist()) == {2, 4}
        gates = children["layer_gate"][:, :common]
        matrices = children["layer_w"][:, :common]
        assert torch.equal(matrices, gates[..., None, None].expand_as(matrices))
        for depth, parent in ((2, short), (4, deep)):
            assert set(gates[depths == depth].flatten().tolist()) == {-1, 1}
            for name in ("layer_w", "layer_gate"):
                suffix = children[name][depths == depth, common:]
                assert torch.equal(suffix, parent[name][common:].expand_as(suffix))


def test_batch_adds_a_live_memory_even_if_a_new_output_has_only_zero_weights():
    config = matter_brain_config(hidden_max=1, n_outputs=1, projection_width=4, init_conns=1)
    brain = GrowingBrain(config)
    parent = brain.init(KEY, None, None)
    parent["input_w"][:, brain.state_start + 1] = 0
    parent["w0"].zero_()
    parents = {name: value.expand(2, *value.shape) for name, value in parent.items()}
    rates = torch.tensor([0.0, 1.0])
    children = torch.vmap(lambda k, p, rate: add_neuron(k, p, rate, n_out=1))(KEYS[:2], parents, rates)
    torch.testing.assert_close({name: value[0] for name, value in children.items()}, parent)
    assert children["node_mask"][1, 0] == 1
    assert (children["w0"][1, 0] * children["conn_mask"][1, 0]).any()
    assert children["input_w"][1, :, brain.state_start].any()
    assert not children["input_w"][1, :, brain.state_start + 1].any()
