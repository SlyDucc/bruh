"""Run a custom schedule so the binding dispatches each native pass independently."""

from sim.physics.support import support_pass
from sim.step import DEFAULT_PASSES


def _dispatch_support(cells, chem, key, phase):
    return support_pass(cells, chem, key, phase)


SPLIT_PASSES = tuple(_dispatch_support if fn is support_pass else fn for fn in DEFAULT_PASSES)
