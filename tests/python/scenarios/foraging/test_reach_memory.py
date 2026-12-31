"""Validate body-frame sensory attribution for executed reaches and legacy command histories."""

from itertools import product
from types import SimpleNamespace

import pytest
import torch

from evolutionary_neural_networks.scenarios.foraging import actions, memory, reach, rollout
from evolutionary_neural_networks.scenarios.world.state import WorldState


def test_all_integer_headings_and_the_outside_sentinel():
    points = list(product(range(4), range(-2, 3), range(-2, 3), range(-2, 3)))
    expected = []
    for axis, x, y, z in points:
        c, s = actions.DIRECTIONS[axis]
        expected.append(actions._cell(x * c + z * s, y, z * c - x * s))
    shifts = torch.tensor([p[1:] for p in points], dtype=torch.int32).view(-1, 2, 3)
    heading = torch.tensor([p[0] for p in points], dtype=torch.uint8).view(-1, 2)
    index = reach.cell(shifts, heading)
    assert index.tolist() == expected
    patch = torch.arange(1, 1 + len(points) * actions.NEAR).float().reshape(len(points), actions.NEAR, 1)
    sample = reach.observed(patch, shifts, heading)[:, 0]
    predicted = [patch[i, k, 0].item() if k < actions.NEAR else 0 for i, k in enumerate(expected)]
    torch.testing.assert_close(sample, torch.tensor(predicted))


def test_compiled_sampler_is_private_for_masked_and_hidden_locations():
    patch = torch.randn(4, actions.NEAR, memory.CUE)
    patch[0, 13].zero_()
    delta = torch.tensor([[[1, 0, 0], [1, 0, 0]], [[1, 0, 0], [1, 0, 0]]])
    facing = torch.tensor([[0, 0], [2, 2]])
    expected = torch.zeros(4, memory.CUE)
    expected[1] = patch[1, 13]
    origin = torch.tensor([[[3, 2, 2], [1, 4, 3]], [[5, 4, 2], [8, 4, 5]]])
    destination = (delta + origin).unbind(-1)
    compiled = torch.compile(reach._contact, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(patch, origin, facing, destination), expected)


def _decision():
    patch = torch.zeros(1, actions.NEAR, memory.CUE)
    patch[0, 13, 0] = 1
    patch[0, 14, 1] = 1
    nominal = patch[:, 13:14].expand(-1, actions.POSES, -1)
    return memory.Decision(torch.zeros(1, dtype=torch.long), nominal, torch.zeros(1), patch)


def _state(origin):
    body = SimpleNamespace(
        pos=torch.tensor([[origin]], dtype=torch.int32),
        facing=torch.tensor([[0]]),
        alive=torch.tensor([[True]]),
        energy=torch.tensor([[50.0]]),
    )
    carry = {"experience": memory.start(body.energy)}
    return WorldState(None, body, carry, torch.zeros(1, 1), None, None, None)


def _step(monkeypatch, verb, *, origin=(4, 2, 4), offset=(1, 0, 1), material=2, consumed=False, enabled=True):
    state = _state(origin)
    cfg = SimpleNamespace(body=SimpleNamespace(max_energy=150))
    decision = _decision()
    if not enabled:
        decision = decision._replace(patch=None)

    def resolve(_, cmd, carry, *args, record_events, **kwargs):
        assert record_events is enabled
        target = state.bodies.pos + torch.tensor(offset)
        fake = torch.tensor([[material]])
        event = (None, None, *target.unbind(-1), fake, fake)
        after = SimpleNamespace(energy=torch.tensor([[51.0]]), pos=state.bodies.pos + 1, facing=torch.tensor([[2]]))
        if consumed:
            carry["ret_input"].zero_()
            carry["ret_input"][..., 2] = 1
        return state.replace(bodies=after, brain_carry=carry), None, (event,) if enabled else ()

    monkeypatch.setattr(rollout, "resolve_step", resolve)
    cmd = torch.zeros(1, 1, 13)
    cmd[:, :, 7 + verb] = 1
    carry = {"ret_input": torch.zeros(1, 1, 10)}
    result = rollout._resolve(state, cmd, carry, decision, None, cfg, None, True, 1.0, False, None)
    return result[0].brain_carry["experience"]


@pytest.mark.parametrize("verb", range(1, actions.KINDS))
def test_executed_location_replaces_nominal_cue_without_changing_success_rules(monkeypatch, verb):
    prior = _step(monkeypatch, verb, enabled=False)
    current = _step(monkeypatch, verb)
    assert prior.cues[0, 0, 0] == current.cues[0, 0, 1] == 1
    torch.testing.assert_close(prior.outcomes, current.outcomes)
    torch.testing.assert_close(prior.activity, current.activity)
    torch.testing.assert_close(prior.motion, current.motion)
    assert current.outcomes[0, 0, verb - 1, 0] == int(verb != 1)


def test_absolute_site_and_hidden_material_do_not_change_any_memory(monkeypatch):
    first = _step(monkeypatch, 1)
    other = _step(monkeypatch, 1, origin=(30, 7, 19), material=31)
    for a, b in zip(first, other, strict=True):
        torch.testing.assert_close(a, b)


def test_masked_and_outside_reaches_are_not_assigned_to_a_guessed_cell(monkeypatch):
    for offset in ((0, 1, 0), (-1, 0, 0), (2, 0, 0)):
        current = _step(monkeypatch, 1, offset=offset)
        assert not current.last.any()
        assert current.activity[0, 2] > 0


def test_successful_bite_retains_the_actual_sample_even_when_the_reach_was_outside(monkeypatch):
    for offset in ((1, 0, 1), (2, 0, 0)):
        current = _step(monkeypatch, 1, offset=offset, consumed=True)
        assert current.cues[0, 0, 2] == 1
        assert current.outcomes[0, 0, 0, 0] == 1
