"""Check that sharing inherited matrices preserves the order and personal inputs of each life."""

import pytest
import torch

from evolutionary_neural_networks.brains.growing import shared
from evolutionary_neural_networks.brains.growing.shared import SharedProjection


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    ("worlds", "candidates", "agents", "columns", "depth"),
    [(3, 4, 2, 553, 3), (7, 2, 1, 297, 0), (1, 3, 1, 553, 1), (12, 9, 2, 553, 1)],
)
def test_shared_matrix_vector_products_match_private_copies(device, worlds, candidates, agents, columns, depth):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    rng = torch.Generator(device=device).manual_seed(815)

    def draw(*shape):
        return torch.randn(*shape, generator=rng, device=device) * 0.1

    width = 256
    inputs = draw(candidates, width, columns)
    hidden = draw(candidates, depth, width, width)
    gates = draw(candidates, depth)
    count = torch.arange(candidates, device=device).clamp_max(depth)
    bias = draw(worlds * candidates, agents, width)
    data = draw(worlds * candidates * agents, columns)
    generator = torch.cuda if device == "cuda" else torch
    before = generator.get_rng_state()
    copies = worlds * agents
    bank, personal = SharedProjection.separate(
        dict(input_w=inputs, input_bias=bias, layer_w=hidden, layer_gate=gates, layer_count=count), copies
    )
    assert personal.keys() == {"input_bias"}
    for weights, original in ((bank.inputs, inputs), (bank.hidden, hidden)):
        if len(weights) == candidates:
            assert weights is original
        else:
            assert torch.equal(weights, original.repeat_interleave(copies, 0))
    owner = torch.arange(candidates, device=device).repeat(worlds).repeat_interleave(agents)
    expected = torch.tanh(torch.bmm(inputs[owner], data.unsqueeze(-1)).squeeze(-1) + bias.flatten(0, 1))
    for layer in range(depth):
        gate = gates[owner, layer, None]
        drive = torch.bmm(hidden[owner, layer], expected.unsqueeze(-1)).squeeze(-1)
        mixed = (1 - gate) * expected + gate * drive.tanh()
        expected = torch.where((count[owner] > layer)[:, None], mixed, expected)
    torch.testing.assert_close(bank.apply(data, bias), expected, rtol=0, atol=0)
    assert torch.equal(generator.get_rng_state(), before)


def test_only_matrices_with_matching_reductions_are_shared(monkeypatch):
    monkeypatch.setattr(shared, "_same_reduction", lambda device, dtype, n, copies, width, k, precision: width == k)
    inputs = torch.arange(2 * 4 * 7, dtype=torch.float32).view(2, 4, 7) / 256
    hidden = torch.eye(4).expand(2, 1, 4, 4).clone()
    bank, _ = SharedProjection.separate(dict(input_w=inputs, layer_w=hidden, layer_gate=torch.ones(2, 1)), 3)
    assert bank.hidden is hidden
    assert torch.equal(bank.inputs, inputs.repeat_interleave(3, dim=0))
    expected = torch.tanh(inputs.sum(-1)).tanh().repeat(3, 1)
    assert torch.equal(bank.apply(torch.ones(6, 7), torch.zeros(6, 1, 4)), expected)
