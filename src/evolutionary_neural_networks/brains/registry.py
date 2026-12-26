"""Builds the brain that a `BrainConfig` names, with the mutation, control, and size functions of that brain."""

from __future__ import annotations

import jax

from evolutionary_neural_networks.brains import growing
from evolutionary_neural_networks.brains.io import N_ACTIONS, BrainConfig
from evolutionary_neural_networks.brains.mutate import growing_mutator
from evolutionary_neural_networks.brains.mutate.effect import noise_scale
from evolutionary_neural_networks.brains.sequence import (
    FROZEN_LEAVES,
    SequenceBrain,
    sequence_learning_off,
    sequence_size,
)


def make_brain(config: BrainConfig, *, float_slots: int = 0):
    """Return the brain of `config.architecture`. Only the growing brain can pack its synapses in `float_slots`."""
    if config.architecture == "growing":
        return growing.GrowingBrain(config, float_slots=float_slots)
    if float_slots:
        raise ValueError(f"the {config.architecture} brain has no sparse synapses")
    return SequenceBrain(config)


def make_mutator(config: BrainConfig, *, scale_connections: bool = False, effect: float = 0.0, probe=None):
    """Return the `(rng, genome, std) -> genome` mutation of the brain (options: see `growing_mutator`)."""
    if config.architecture == "growing":
        return growing_mutator(config, scale_connections=scale_connections, effect=effect, probe=probe)
    if scale_connections:
        raise ValueError(f"the {config.architecture} brain has no connections to add")
    brain = SequenceBrain(config)
    limit = noise_scale(lambda _genome: brain, probe, effect) if effect else None

    def mutate(rng, genome, std: float):
        # Archives and JAX pytrees sort dictionary keys. Assign the same noise to a fresh genome's fields.
        names = [name for name in sorted(genome) if name not in FROZEN_LEAVES]
        keys = jax.random.split(rng, len(names))
        noise = {name: std * jax.random.normal(key, genome[name].shape) for name, key in zip(names, keys, strict=True)}
        scale = 1.0 if limit is None else limit(genome, noise)
        updated = {name: (genome[name] + scale * noise[name]).astype(genome[name].dtype) for name in names}
        return {**genome, **updated}

    return mutate


def _is_growing(genome: dict) -> bool:
    return "node_mask" in genome


def learning_off(genome: dict) -> dict:
    """The genome (or batch) with everything off that its brain learns with during life (ADR 0013)."""
    return growing.learning_off(genome) if _is_growing(genome) else sequence_learning_off(genome)


def network_size(genomes: dict, n_out: int = N_ACTIONS):
    """(connections in use, hidden neurons in use) for a single genome or a batch (leading axis)."""
    return growing.network_size(genomes, n_out) if _is_growing(genomes) else sequence_size(genomes)
