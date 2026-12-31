"""Add optional sensory columns to the inherited input projection and motor readouts."""

from evolutionary_neural_networks.scenarios.foraging import credit


def width(projected, channels):
    return channels * (projected + credit.MOTORS + credit.TOOLS)


def response(weights, sample):
    """Use one inherited matrix or an independent row per body in a population."""
    channels = sample.shape[-1]
    matrix = weights.reshape(-1, weights.shape[-1] // channels, channels)
    return (matrix * sample.reshape(-1, 1, channels)).sum(-1)


def apply(change, params, scores):
    """Leave inherited camera and scalar columns in place, including for brains without a projection."""
    size = change.shape[-1] - credit.MOTORS - credit.TOOLS
    hidden, motion, tools = change.split((size, credit.MOTORS, credit.TOOLS), -1)
    if size:
        bias = params["input_bias"]
        params = {**params, "input_bias": bias + hidden.reshape_as(bias)}
    if scores is not None:
        motion, tools = motion + scores[0], tools + scores[1]
    return params, (motion, tools)
