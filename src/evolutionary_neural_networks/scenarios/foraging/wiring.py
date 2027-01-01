"""Vary plastic connections in projected foragers while preserving inherited control and feature weights."""

from dataclasses import replace

import numpy as np
import torch

from evolutionary_neural_networks.scenarios.foraging import variation


def _masks(genome):
    if "input_w" not in genome:
        raise ValueError("Fan-in and wiring changes require a projected forager")
    links = genome["conn_mask"].detach().cpu().numpy() > 0.5
    nodes = genome["node_mask"].detach().cpu().numpy() > 0.5
    return links, nodes[:, None] & ~links


def _changed(genome, mask):
    before = genome["conn_mask"]
    after = before.new_tensor(mask)
    # Zero new weights preserve the initial decision. Active links can learn on the next reward.
    return dict(conn_mask=after, w0=torch.where(before == after, genome["w0"], 0.0))


def expand(agent, minimum, seed):
    """Give each active node at least this many distinct incoming features once, when founding the run."""
    if not minimum:
        return agent
    links, eligible = _masks(agent.genome)
    if not 0 < minimum <= links.shape[1]:
        raise ValueError("Initial fan-in must fit the projected feature width")
    # Rank the same feature draws for each requested minimum so larger starts include the smaller ones.
    rng = np.random.default_rng([seed, 4])
    ranks = np.where(eligible, rng.random(links.shape), np.inf).argsort(axis=1).argsort(axis=1)
    add = eligible & (ranks < minimum - links.sum(axis=1, keepdims=True))
    genome = dict(agent.genome, **_changed(agent.genome, links | add))
    return replace(agent, genome=genome)


def challenge(family, edits, seed):
    """Give the last two children only additions or only removals relative to the incumbent in slot zero."""
    if not edits:
        return
    if edits < 0 or len(family.action) < 3:
        raise ValueError("Wiring challenges require a positive edit count and two children")
    parent = {name: values[0] for name, values in family.brains.items()}
    links, unused = _masks(parent)
    rng = np.random.default_rng([seed, 5])
    for slot, candidates, add in ((-2, unused, True), (-1, links, False)):
        variation.isolate(family, slot)
        locations = np.flatnonzero(candidates)
        chosen = rng.choice(locations, min(edits, len(locations)), replace=False)
        updated = links.copy()
        updated.flat[chosen] = add
        for name, value in _changed(parent, updated).items():
            family.brains[name][slot].copy_(value)
