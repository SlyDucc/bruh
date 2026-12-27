"""Resize an evolving population between generations and track its rollout storage."""

import math
from dataclasses import replace

import torch

from evolutionary_neural_networks import randomness as rng
from evolutionary_neural_networks.brains.genome_io import upgrade_genome_io
from evolutionary_neural_networks.brains.growing.config import layer_capacity
from evolutionary_neural_networks.brains.growing.synapses_list import check_list_capacity, list_size
from evolutionary_neural_networks.brains.registry import make_brain
from evolutionary_neural_networks.scenarios.stage_common import capacity_from_counts


def checked_list_metrics(genomes, h_max: int, n_out: int, slots: int) -> dict:
    """Check fixed lists before scoring and reuse the same counts for the generation history."""
    counts = list_size(genomes["node_mask"], genomes["conn_mask"], n_out, projected="input_w" in genomes)
    metrics = capacity_from_counts(genomes, h_max, *counts)
    check_list_capacity(int(metrics["synapses_max"]), slots)
    return metrics


def widen(genomes, config):
    """Add dormant memory slots while preserving each genome's depth."""
    wider = replace(config, hidden_max=max(1, math.ceil(config.hidden_max * 1.5)))
    key = rng.key(0, device=genomes["node_mask"].device)
    upgrade = torch.vmap(lambda g: upgrade_genome_io(g, config, wider, key))
    return upgrade(genomes), wider


class Capacity:
    """Count consecutive saturated generations and rebuild shape-dependent rollouts on demand."""

    def __init__(self, args, config, rebuild):
        if config.architecture != "growing":
            raise ValueError(f"the {config.architecture} brain cannot grow or pack synapses")
        self.args = args
        self.config = config
        self.rebuild = rebuild
        saved = args.population.state if getattr(args, "resume_population", None) else {}
        self.streak = saved.get("capacity_streak", 0)
        self.slots = 0
        self.minimum_slots = saved.get("sparse_slots", 0)
        self.width = make_brain(config).n_nodes

    @property
    def will_widen(self) -> bool:
        return self.streak >= self.args.growth_patience

    def prepare(self, genomes):
        """Check the whole population before scoring a fixed-size sparse rollout."""
        previous = self.config
        if (depth := layer_capacity(genomes)) != previous.residual_layers:
            self.config = replace(previous, residual_layers=depth)
        if self.will_widen:
            genomes, self.config = widen(genomes, self.config)
            self.streak = 0
        slots = 0
        if self.args.sparse_synapses:
            counts, _ = list_size(
                genomes["node_mask"], genomes["conn_mask"], self.config.n_outputs, projected="input_w" in genomes
            )
            maximum = int(counts.max())
            # Keep one shape when mutations move the count back and forth across a bucket boundary.
            slots = max(self.slots, self.minimum_slots, 1 << (max(1, maximum) - 1).bit_length())
        if slots != self.slots or previous != self.config:
            self.slots = slots
            brain = make_brain(self.config, float_slots=slots)
            self.width = brain.n_nodes
            self.rebuild(brain)
        self.previous = previous.hidden_max
        return genomes

    def observe(self, row):
        self.streak = self.streak + 1 if row["hidden_near_cap_frac"] >= 0.8 else 0
        neurons = self.config.hidden_max + self.config.n_outputs
        row.update(
            hidden_capacity=self.config.hidden_max,
            residual_layers=self.config.residual_layers,
            expanded_from=self.previous if self.previous != self.config.hidden_max else None,
            capacity_streak=self.streak,
            sparse_slots=self.slots,
            synapse_density=row["synapses_mean"] / (neurons * self.width),
        )
