"""Check sensor symmetry, private history, decay, and the effect of the inherited projection on movement."""

import torch

from evolutionary_neural_networks.scenarios.foraging import context, plastic_readout


def adapt(stimuli, signals, kind, alive, rate):
    trace = plastic_readout.start(alive.float(), kind)
    for x, s in zip(stimuli, signals, strict=True):
        trace = plastic_readout.learn(trace, x, s, alive, rate)
    return trace


def test_permuting_either_input_axis_preserves_the_learning_rule():
    rng = torch.Generator().manual_seed(741)
    x = torch.randn(24, 4, 10, generator=rng)
    y = torch.randn(24, 4, 17, generator=rng)
    genes = torch.randn(4, 18, generator=rng)
    rate = torch.rand(4, 1, generator=rng)
    alive = torch.ones(4, dtype=torch.bool)
    old = adapt(x, y, genes, alive, rate)
    perm = torch.randperm(10, generator=rng)
    order = torch.randperm(17, generator=rng)
    other_genes = torch.cat([genes[:, order], genes[:, -1:]], 1)
    new = adapt(x[..., perm], y[..., order], other_genes, alive, rate)
    expected = plastic_readout.project(old, genes)[:, perm]
    torch.testing.assert_close(expected, plastic_readout.project(new, other_genes))
    assert torch.equal(plastic_readout.project(old, torch.zeros_like(genes)), torch.zeros_like(expected))


def test_only_observed_correlations_change_private_weights():
    genes = torch.ones(18)
    live = torch.tensor([True, True, False])
    sensory = torch.zeros(2, 3, 10)
    sensory[1, :, 7] = 0.7
    outcome = torch.zeros(2, 3, 17)
    outcome[1, :, 11] = torch.tensor([1.0, -1.0, -1.0])
    history = adapt(sensory, outcome, genes, live, torch.full((3, 1), 0.5))
    delta = plastic_readout.project(history, genes)
    assert torch.count_nonzero(delta) == 2
    assert delta[0, 7] > 0 and delta[0, 7] == -delta[1, 7]
    assert not history.seen[2]
    assert history.covariance[0, 7, 11].isclose(torch.tensor(0.175))
    fixed = torch.zeros(context.LOCAL_WIDTH)
    applied = plastic_readout.combine(fixed, delta)
    assert torch.equal(applied[:, context.WIDTH + 7 * context.STATE], delta[:, 7])
    assert torch.count_nonzero(applied) == 2
    assert not fixed.any()
    assert not plastic_readout.start(live.float(), genes).covariance.any()
