"""Sequence brain: senses in, a GRU, LSTM, or transformer core with fixed weights, and noisy action logits out."""

from __future__ import annotations

import math

import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.io import BrainConfig, brain_result
from evolutionary_neural_networks.brains.plasticity import INIT_WEIGHT_STD, modulator_signal
from evolutionary_neural_networks.brains.sequence.cores import linear, make_core
from evolutionary_neural_networks.brains.sequence.memory import init_memory, memory_state, update_memory
from evolutionary_neural_networks.tensors import tree_map

FROZEN_LEAVES = ("keep", "write")  # the switches of the controls, which mutation never changes
SIGNAL_GAIN = 12.0  # `linear` divides by about this much, which would hide one signal among 110 cell inputs


class SequenceBrain:
    """A brain that adapts in life through the activity that its core carries, not through its weights.

    The core therefore gets the learning signal `M(t)` and the last action as inputs, as in RL^2
    (https://arxiv.org/abs/1611.02779). With `gru_memory`, a plastic reward memory also gives it a prediction.
    """

    slots = 0  # no packed synapse list

    def __init__(self, config: BrainConfig):
        self.config = config
        self.core = make_core(config.architecture)
        self.memory = config.architecture == "gru_memory"
        cells = (config.spatial_cells + 1) * config.retina_out_channels
        # Encoded cells, body senses, last action, learning signal, a constant 1, and the predicted signal.
        self.n_in = cells + config.scalar_inputs + config.n_outputs + 2 + self.memory

    def initialize_carry(self, rng, input_shape):
        """A newborn's state: a silent core, no last action, and an unused memory."""
        return {
            "core": self.core.state(rng.device),
            "y": torch.zeros(self.config.n_outputs, device=rng.device),
            "started": torch.zeros((), dtype=torch.bool, device=rng.device),
            "rng": rng,
            **(memory_state(rng.device) if self.memory else {}),
        }

    def init(self, rng, carry, obs):
        """A random genome. Every leaf except `FROZEN_LEAVES` holds numbers that mutation can change."""
        c = self.config
        k_core, k_cell, k_out, k_memory = randomness.split(rng, 4)
        genome = {
            **self.core.init(k_core, self.n_in),
            "w_cell": randomness.normal(k_cell, (c.retina_out_channels, c.spatial_channels)),
            "w_out": self._output_weights(k_out),
            "log_noise": torch.tensor(math.log(0.2), device=rng.device),  # the start value of `GrowingBrain`
            "keep": torch.ones((), device=rng.device),
        }
        if self.memory:
            genome.update(init_memory(k_memory, c.spatial_channels), write=torch.ones((), device=rng.device))
        return genome

    def _output_weights(self, key):
        """Random output weights, small enough that a fresh agent explores with its noise and not with one habit.

        The weight of the constant input stays smallest, because it only adds a habit.
        """
        spread = torch.full((self.core.units + 1,), self.core.output_std, device=key.device)
        spread[-1] = INIT_WEIGHT_STD
        return spread * randomness.normal(key, (self.config.n_outputs, spread.numel()))

    def prepare(self, genome: dict) -> dict:
        """There is no wiring to pack."""
        return genome

    def apply(self, genome, carry, obs):
        """One step: encode the senses, run the core, and choose noisy action logits."""
        m, started = modulator_signal(carry, obs)
        rng, k_noise = randomness.split(carry["rng"])
        keep = genome["keep"]
        cells = torch.cat([obs.spatial, obs.aim_features[None]])
        encoded = torch.tanh(cells @ genome["w_cell"].T / math.sqrt(cells.shape[-1])).reshape(-1)
        inputs = [encoded, obs.scalar, keep * carry["y"], SIGNAL_GAIN * (keep * m)[None], encoded.new_ones(1)]
        state = {"started": torch.ones_like(started), "rng": rng}
        if self.memory:
            predicted, memory = update_memory(genome, carry, obs.aim_features, m, started, keep * genome["write"])
            state.update(memory)
            inputs.append(SIGNAL_GAIN * predicted[None])
        # A newborn's core is all zeros, so zeros clear it.
        before = tree_map(lambda leaf: torch.where(keep > 0.0, leaf, torch.zeros_like(leaf)), carry["core"])
        out, state["core"] = self.core.step(genome, before, torch.cat(inputs))
        noise = torch.exp(genome["log_noise"]) * randomness.normal(k_noise, carry["y"].shape)
        state["y"] = torch.tanh(linear(genome["w_out"], torch.cat((out, out.new_ones(1)))) + noise)
        return brain_result(state["y"], carry, state)


def sequence_learning_off(genome: dict) -> dict:
    """The genome (or batch) that carries nothing from step to step and never writes its memory.

    A sequence brain learns with its activity, so the control clears it on each step. Inherited weights, the
    inherited memory, and exploration noise stay.
    """
    return {**genome, "keep": torch.zeros_like(genome["keep"])}


def memory_off(genome: dict) -> dict:
    """The `gru_memory` genome (or batch) that never writes its reward memory. The core keeps its activity."""
    return {**genome, "write": torch.zeros_like(genome["write"])}


def sequence_size(genomes: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """(weights, units) for a single genome or a batch (leading axis)."""
    keep = genomes["keep"]
    weights = sum(math.prod(leaf.shape[keep.ndim :]) for name, leaf in genomes.items() if name.startswith("w_"))
    return torch.full_like(keep, weights), torch.full_like(keep, genomes["w_out"].shape[-1] - 1)
