"""Define the brain's motion, interaction and signal outputs and the facing axes in the x,z plane."""

import torch

from .bodies import BodyConfig

N_ACTIONS = 13
FWD = torch.tensor(((1, 0), (0, 1), (-1, 0), (0, -1)), dtype=torch.int32, device="cpu")
RIGHT = torch.roll(FWD, -1, dims=0)


def n_actions_for(cfg: BodyConfig) -> int:
    """The first signal uses logit 6 and extra channels follow the six interaction choices."""
    return N_ACTIONS + max(0, int(cfg.signal_channels) - 1)
