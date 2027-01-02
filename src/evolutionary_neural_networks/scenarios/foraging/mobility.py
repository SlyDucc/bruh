"""Scale continuous translation and jumps from inherited responses to the body's current observations."""

import numpy as np
import torch

from evolutionary_neural_networks.scenarios.foraging import thermogenesis, wind
from evolutionary_neural_networks.scenarios.world.rollout import cuda_kernel

WIDTH = len(thermogenesis.BODY) + len(wind.CHANNELS)
MAXOUT_WIDTH = 2 * WIDTH
WIDTHS = (WIDTH, MAXOUT_WIDTH)
PAIRED_MODES = ("maxout", "sampled")


def maxout(weights):
    """Give a single response a neutral second row without changing an inherited pair."""
    if weights.shape[-1] == WIDTH:
        return torch.nn.functional.pad(weights, (0, WIDTH))
    if weights.shape[-1] != MAXOUT_WIDTH:
        raise ValueError("Invalid mobility_weights shape")
    return weights


def match(left, right):
    """Allow one- and two-response controllers in the same batch."""
    if left is not None and right is not None and left.shape[-1] != right.shape[-1]:
        return maxout(left), maxout(right)
    return left, right


def _read(weights, energy, health, temperature, grounded, inventory, reward, air, cfg):
    features = thermogenesis.senses(energy, health, temperature, grounded, inventory, reward, air, cfg)
    if weights is None:
        return None, features
    rows = weights if weights.ndim == 1 else weights.reshape(*features.shape[:-1], weights.shape[-1])
    score = 1 + (features * rows[..., :WIDTH]).sum(-1)
    if rows.shape[-1] == MAXOUT_WIDTH:
        score = score.maximum((features * rows[..., WIDTH:]).sum(-1))
    return score.clamp(0, 1), features


def read(state, weights, cfg):
    """Read only present body signals and the last completed wind sample, as for voluntary heat."""
    body = state.bodies
    air = state.brain_carry.get("wind")
    if air is None:
        air = body.energy.new_zeros((*body.energy.shape, len(wind.CHANNELS)))
    project = cuda_kernel(_read) if body.energy.is_cuda else _read
    return project(
        weights,
        body.energy,
        body.health,
        body.body_temp,
        body.grounded,
        body.inv_has,
        state.last_reward_delta,
        air,
        cfg,
    )


class Sample:
    """Retain a small uniform sample of living inputs from the latest fresh training batch."""

    def __init__(self):
        self.rows = None

    def refresh(self, features, alive, worlds, seed):
        # The archive panel follows the fresh training maps in the combined batch.
        values = features[:worlds].reshape(-1, WIDTH)
        live = np.flatnonzero(alive[:worlds])
        rng = np.random.default_rng(seed)
        self.rows = values[rng.choice(live, size=min(len(live), 256), replace=False)] if live.size else None


def perturb(rows, rng, *, single=False):
    """Place a signed response across observed input differences without using any outcomes or task labels."""
    direction = np.zeros(WIDTH, dtype=np.float32)
    varying = np.flatnonzero(np.ptp(rows, axis=0) > 0)
    body = len(thermogenesis.BODY)
    groups = (varying,) if single else (varying[varying < body], varying[varying >= body])
    for group in groups:
        if group.size:
            direction[rng.choice(group)] = rng.standard_normal()
    scores = rows @ direction
    # Use a random tail so a new response leaves most previously issued controls unchanged.
    fraction = rng.uniform(0.02, 0.2)
    lower, edge = np.quantile(scores, (fraction / 4, fraction))
    spread = max(float(edge - lower), 0.05 * float(np.ptp(scores)))
    if spread:
        direction[0] = -edge
        direction *= 2 ** rng.uniform(-1, 1) / spread
    return direction


def second_response(weights, rows, seed):
    """Prefer one varying coordinate where both inherited scores are closed, falling back to all living inputs."""
    first, second = weights.detach().cpu().numpy().reshape(2, WIDTH)
    closed = rows[(1 + rows @ first <= 0) & (rows @ second <= 0)]
    rng = np.random.default_rng([seed, 4])
    for sample in (closed, rows):
        if len(sample) > 1:
            # Reverse the tail so an initially zero score opens only on the positive side of the new response.
            delta = -perturb(sample, rng, single=True)
            if delta.any():
                return delta
    return None


def _gains(pair, rows):
    first, second = pair @ rows.T
    return np.maximum(1 + first, second).clip(0, 1)


def _threshold(rows, index, rng):
    """Split distinct readings so repeated observations of one value stay on the same side."""
    values = np.sort(rows[:, index])
    cuts = np.flatnonzero(np.diff(values) > 0)
    left = rng.choice(cuts)
    a, b = float(values[left]), float(values[left + 1])
    width = max(b - a, 0.05 * float(np.ptp(values)), 1e-4)
    score = np.zeros(WIDTH, dtype=np.float32)
    score[index] = rng.choice((-1, 1)) / width
    score[0] = 0.5 - score[index] * (a + b) / 2
    return score


def sampled_pair(weights, rows, seed, delta):
    """Keep an effective draw or replace a masked one using only recent movement inputs."""
    pair = weights.detach().cpu().numpy().reshape(2, WIDTH)
    current = _gains(pair, rows)
    proposal = pair.copy()
    proposal[1] += delta
    if np.any(_gains(proposal, rows) != current):
        return proposal.ravel()
    rng = np.random.default_rng([seed, 7])
    varying = np.flatnonzero(np.ptp(rows[:, 1:], axis=0)) + 1
    if not varying.size:
        return None
    target = rng.uniform(0.02, 0.2)
    best, error = None, np.inf
    # Only the first row adds a unit offset before clipping (test_maxout_matches_legacy_reference_and_pair_by_body).
    offsets = (1, 0)
    for index in rng.choice(varying, size=8):
        candidate = pair.copy()
        row = int(rng.integers(2))
        candidate[row] = _threshold(rows, index, rng)
        candidate[row, 0] -= offsets[row]
        # Either inherited row can mask the entire other row after clipping. Also try a neutral partner.
        for reset in (False, True):
            if reset:
                candidate[1 - row].fill(0)
                candidate[1 - row, 0] = -offsets[1 - row]
            change = np.abs(_gains(candidate, rows) - current).mean()
            if change > 0 and abs(change - target) < error:
                best, error = candidate.copy().ravel(), abs(change - target)
    return best


def recenter(weights, rows, seed):
    """Expose an otherwise invisible mutation when the parent and child share one saturated response."""
    if rows is None or weights is None or len(weights) < 2 or len(rows) < 2:
        return
    pair = weights[:2, :WIDTH].detach().cpu().numpy()
    scores = rows @ pair.T
    child = scores[:, 1]
    if np.ptp(child) == 0 or np.array_equal(pair[0], pair[1]):
        return
    # Preserve the proposed direction, the untouched parent and the draws for its siblings.
    fraction = np.random.default_rng([seed, 2]).uniform(0.02, 0.2)
    if scores.min() >= 0:
        offset = -np.quantile(child, fraction)
    elif scores.max() <= -1:
        offset = -1 - np.quantile(child, 1 - fraction)
    else:
        return
    weights[1, 0].add_(float(offset))
