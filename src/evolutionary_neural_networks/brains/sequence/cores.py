"""The part of a sequence brain that carries activity from step to step: a GRU, an LSTM, or a transformer.

Each core has `units` outputs, `init(key, n_in)` for its inherited weights, `state()` for a newborn, which is all
zeros, and `step(weights, state, x) -> (output, state)`. `output_std` is the starting spread of the weights that read
its outputs.
"""

from __future__ import annotations

import math

import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.plasticity import INIT_WEIGHT_STD


def linear(weights, x):
    """Inherited weights have a spread near 1, so mutation noise is relative to them. The input count scales them."""
    return weights @ x / math.sqrt(x.shape[-1])


def _normal(key, shapes: dict) -> dict:
    keys = randomness.split(key, len(shapes))
    return {name: randomness.normal(k, shape) for k, (name, shape) in zip(keys, shapes.items(), strict=True)}


# Gated units change little from step to step. With weights as small as `INIT_WEIGHT_STD`, noise hides what they see.
GATED_OUTPUT_STD = 0.5


def _slow_gate(units: int, device):
    """Gate biases that let the units keep a value for 2 to 200 steps (Tallec and Ollivier, 2018,
    https://arxiv.org/abs/1804.11188). They are apart from the weights, so that mutation can reach other times."""
    return torch.log(torch.logspace(math.log10(2), math.log10(200), units, device=device) - 1.0)


class Gru:
    """Gated recurrent units (Cho and others, 2014, https://arxiv.org/abs/1406.1078)."""

    output_std = GATED_OUTPUT_STD

    def __init__(self, units: int):
        self.units = units

    def init(self, key, n_in: int) -> dict:
        shape = (self.units, n_in + self.units)
        weights = _normal(key, {"w_update": shape, "w_reset": shape, "w_state": shape})
        return {**weights, "b_update": -_slow_gate(self.units, key.device)}

    def state(self, device=None) -> dict:
        return {"h": torch.zeros(self.units, device=device)}

    def step(self, w: dict, state: dict, x):
        h = state["h"]
        seen = torch.cat([x, h])
        update = torch.sigmoid(linear(w["w_update"], seen) + w["b_update"])
        reset = torch.sigmoid(linear(w["w_reset"], seen))
        proposal = torch.tanh(linear(w["w_state"], torch.cat([x, reset * h])))
        h = (1.0 - update) * h + update * proposal
        return h, {"h": h}


class Lstm:
    """Long short-term memory with a forget gate (Gers and others, 2000)."""

    output_std = GATED_OUTPUT_STD

    def __init__(self, units: int):
        self.units = units

    def init(self, key, n_in: int) -> dict:
        shape = (self.units, n_in + self.units)
        weights = _normal(key, {"w_forget": shape, "w_input": shape, "w_output": shape, "w_state": shape})
        return {**weights, "b_forget": _slow_gate(self.units, key.device)}

    def state(self, device=None) -> dict:
        return {"h": torch.zeros(self.units, device=device), "cell": torch.zeros(self.units, device=device)}

    def step(self, w: dict, state: dict, x):
        seen = torch.cat([x, state["h"]])
        forget = torch.sigmoid(linear(w["w_forget"], seen) + w["b_forget"])
        write = torch.sigmoid(linear(w["w_input"], seen))
        cell = forget * state["cell"] + write * torch.tanh(linear(w["w_state"], seen))
        h = torch.sigmoid(linear(w["w_output"], seen)) * torch.tanh(cell)
        return h, {"h": h, "cell": cell}


def _normalize(x):
    """Layer normalization without learned scale and shift."""
    x = x - x.mean()
    return x / torch.sqrt(torch.mean(x**2) + 1e-6)


class Transformer:
    """One transformer block that attends over the last `WINDOW` steps.

    Weights never change in life, so the keys and values of past steps stay valid and are stored once. Each head
    lowers its scores with age (ALiBi, Press and others, 2021, https://arxiv.org/abs/2108.12409).
    """

    WINDOW = 256
    HEADS = 4
    output_std = INIT_WEIGHT_STD  # normalized outputs are already strong

    def __init__(self, units: int):
        if units % self.HEADS:
            raise ValueError(f"a transformer needs a multiple of {self.HEADS} units")
        self.units = units

    def init(self, key, n_in: int) -> dict:
        d, wide = self.units, self.units * 3 // 2
        square = (d, d)
        shapes = {"w_embed": (d, n_in), "w_query": square, "w_key": square, "w_value": square, "w_mix": square}
        weights = _normal(key, {**shapes, "w_wide": (wide, d), "w_narrow": (d, wide)})
        # The heads start with a reach of about 2, 8, 32, and 128 steps.
        return {
            **weights,
            "log_recency": -math.log(2.0) * torch.arange(1, 2 * self.HEADS, 2, dtype=torch.float32, device=key.device),
        }

    def state(self, device=None) -> dict:
        past = (self.WINDOW, self.HEADS, self.units // self.HEADS)
        return {
            "keys": torch.zeros(past, device=device),
            "values": torch.zeros(past, device=device),
            "count": torch.zeros((), dtype=torch.int32, device=device),
        }

    def step(self, w: dict, state: dict, x):
        token = linear(w["w_embed"], x)
        normal = _normalize(token)
        query, key, value = (
            linear(w[name], normal).reshape(self.HEADS, -1) for name in ("w_query", "w_key", "w_value")
        )
        slot = state["count"].long() % self.WINDOW
        keys = state["keys"].index_copy(0, slot[None], key[None])
        values = state["values"].index_copy(0, slot[None], value[None])
        age = (slot - torch.arange(self.WINDOW, device=slot.device)) % self.WINDOW
        scores = torch.einsum("thd,hd->ht", keys, query) / math.sqrt(key.shape[-1])
        scores = scores - torch.exp(w["log_recency"])[:, None] * age
        attention = torch.softmax(torch.where(age <= state["count"], scores, -torch.inf), dim=-1)
        token = token + linear(w["w_mix"], torch.einsum("ht,thd->hd", attention, values).reshape(-1))
        token = token + linear(w["w_narrow"], torch.relu(linear(w["w_wide"], _normalize(token))))
        return _normalize(token), {"keys": keys, "values": values, "count": state["count"] + 1}


# Units that give each core close to 7,600 inherited numbers with the default senses and actions.
CORES = {"gru": (Gru, 16), "gru_memory": (Gru, 16), "lstm": (Lstm, 12), "transformer": (Transformer, 24)}


def make_core(architecture: str, units: int = 0):
    """Return the core of `architecture`. With 0 units it gets its default size."""
    core, default = CORES[architecture]
    return core(units or default)
