"""Reuse one fixed input and hidden matrix per candidate across independent lives."""

from functools import cache
from typing import NamedTuple

import torch
from torch import Tensor

from evolutionary_neural_networks.brains.growing.config import active_layers


@cache
def _same_reduction(device, dtype, count, copies, width, columns, _precision):
    # A backend can switch reduction order with the batch size. Test the device once per layout
    # during warmup, without changing the run's random stream or materializing a full batch of weights.
    rng = torch.Generator(device=device).manual_seed(0)
    matrix = torch.randn((width, columns), device=device, dtype=dtype, generator=rng)
    vectors = torch.randn((count * copies, columns, 1), device=device, dtype=dtype, generator=rng)

    def product(n):
        return torch.bmm(matrix.expand(n, -1, -1), vectors[:n])

    return torch.equal(product(copies), product(count * copies)[:copies])


def _bank(matrices, copies):
    count, *_, width, columns = matrices.shape
    if copies == 1 or count == 1 or not matrices.numel():
        return matrices
    layout = matrices.device, matrices.dtype, count, copies, width, columns
    if _same_reduction(*layout, torch.get_float32_matmul_precision()):
        return matrices
    # Keep the original batch size if grouping would change results. Allocate it once for the whole life.
    return matrices.repeat_interleave(copies, dim=0)


def _multiply(matrices, rows):
    count, copies, columns = rows.shape
    if len(matrices) == count * copies:
        result = torch.bmm(matrices, rows.reshape(-1, columns, 1))
        return result.view(count, copies, -1)
    # A zero batch stride reuses the weights while retaining separate matrix-vector products.
    return torch.stack(
        [
            torch.bmm(matrix.expand(len(batch), -1, -1), batch.unsqueeze(-1)).squeeze(-1)
            for matrix, batch in zip(matrices.unbind(), rows.unbind(), strict=True)
        ]
    )


class SharedProjection(NamedTuple):
    inputs: Tensor
    hidden: Tensor
    gates: Tensor

    @classmethod
    def separate(cls, genomes, copies):
        """Leave biases in the per-body batch because wind and handling can change each bias every step."""
        rest = genomes.copy()
        gates = torch.where(active_layers(genomes), rest.pop("layer_gate"), 0.0)
        rest.pop("layer_count", None)
        inputs = _bank(rest.pop("input_w"), copies)
        hidden = _bank(rest.pop("layer_w"), copies)
        return cls(inputs, hidden, gates), rest

    def apply(self, inputs, bias):
        count, agents = len(self.gates), bias.shape[1]

        def group(x):
            # Family batches interleave candidates inside each world and keep partners adjacent.
            return x.reshape(-1, count, agents, x.shape[-1]).transpose(0, 1).flatten(1, 2)

        features = torch.tanh(_multiply(self.inputs, group(inputs)) + group(bias))
        for layer in range(self.gates.shape[-1]):
            gate = self.gates[:, layer, None, None]
            mixed = gate * torch.tanh(_multiply(self.hidden[:, layer], features))
            features = torch.where(gate == 0, features, (1.0 - gate) * features + mixed)
        return features.unflatten(1, (-1, agents)).transpose(0, 1).flatten(0, 2)
