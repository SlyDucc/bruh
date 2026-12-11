"""Shared plasticity constants and helpers for the Hebbian brains.

This module is the single source for the values shared by the stage 1
Hebbian brain, the growing brain, and the reference brains. It imports
nothing from JaxLife, so the matter mode can use it with no vendor code.
"""

from __future__ import annotations

# Logit indexes that logits_to_actions reads as x_move, y_move, eat (> 0) and reproduce (> 0).
OUTPUT_LOGITS = (0, 1, 3, 4)
# Energy change that gives M = tanh(1). One step of eating takes EAT_RATE (20%) of the cell, about +6 from a
# cell of 32; one step costs LIFE_COST (0.25) + age / 256 plus up to 1 for moving.
M_SCALE = 8.0
W_MAX = 4.0
ENERGY_SCALE = 5.0  # log energy / this, about 0.7 at the start energy of 32
# AgentState.to_obs: log energy, log age, x, y, then last_action (Action.to_repr), whose index 5 is reproduce.
REPRODUCED = 4 + 5
REPRODUCE_SIGNAL = 1.0  # M(t) after a birth: the largest value the energy signal can reach
INIT_WEIGHT_STD = 0.1  # spread of the starting weights in fresh genomes
RETAIN_MAX = 0.95  # largest share of a hidden neuron's last output that it keeps (time constant about 20 steps)
OJA_START = 0.1  # the Oja strength F of fresh genomes; older genomes get 0 (off)
TERRAIN_FIELDS = 7  # TerrainState.to_obs: energy_amt, move_cost, push_cost, energy_gain, message, reproduce, max


def n_inputs(config: dict) -> int:
    """Number of brain inputs: the food in the square view, the log energy, and a bias."""
    side = 2 * config["TERRAIN_VIEW_RANGE"] + 1
    return side * side + 2


def _eligibility(abcde, pre, post, noise):
    """A post pre + B pre + C post + D + E noise pre, shape (n_out, n_in)."""
    a, b, c, d, e = (x[:, None] for x in abcde)
    pre, post, noise = pre[None, :], post[:, None], noise[:, None]
    return a * post * pre + b * pre + c * post + d + e * noise * pre
