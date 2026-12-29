"""Golden equivalence capture for `GrowingBrain`.

Captures seeded init genomes, `apply` outputs over several steps with plasticity on, and
`mutate_growing`/`crossover_growing` outputs for tiny configs (dense, dense RigL, list RigL,
hormones with phasic receptors, STDP, predictive coding, retina on) into `golden_growing_brain.npz`.
The archived values allow float32 roundoff. Repeated PyTorch runs must match exactly.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from evolutionary_neural_networks import randomness
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import BrainObs, matter_brain_config
from evolutionary_neural_networks.brains.mutate import crossover_growing, mutate_growing

GOLDEN = Path(__file__).parent / "golden_growing_brain.npz"
REWARDS = np.asarray([4.0, -4.0, 8.0, -2.0], np.float32)

VARIANTS = {
    "dense": {"GROW_RETINA": False, "GROW_HORMONES": 0, "GROW_LIFETIME_RIGL": False},
    "dense_rigl": {"GROW_RETINA": False, "GROW_HORMONES": 0, "GROW_LIFETIME_RIGL": True},
    "list_rigl": {
        "GROW_RETINA": False,
        "GROW_HORMONES": 0,
        "GROW_LIFETIME_RIGL": True,
        "GROW_SYNAPSE_LEVELS": 3,
        "GROW_SYNAPSE_SLOTS": 32,
        "GROW_CANDIDATES": 8,
    },
    "hormones": {"GROW_RETINA": False, "GROW_HORMONES": 2, "GROW_HORMONES_PHASIC": True},
    "stdp": {"GROW_RETINA": False, "GROW_HORMONES": 0, "GROW_STDP": True},
    "pc": {"GROW_RETINA": False, "GROW_HORMONES": 0, "GROW_PREDICTIVE": True},
    "retina": {"GROW_RETINA": True, "GROW_HORMONES": 0},
}


def _obs() -> BrainObs:
    """One fixed non-zero observation shared by capture and replay."""
    spatial = (0.5 * np.random.default_rng(7).standard_normal((4, 4))).astype(np.float32)
    return BrainObs(
        spatial=torch.as_tensor(spatial),
        scalar=torch.as_tensor(np.ones((4,), np.float32)),
        aim_features=torch.zeros((4,), dtype=torch.float32),
        reward_delta=torch.as_tensor(np.float32(0.0)),
        born=torch.as_tensor(np.zeros((), bool)),
    )


def _tweak(name: str, genome: dict) -> dict:
    out = dict(genome)
    if name == "dense_rigl":
        out["log_theta_grow"] = torch.as_tensor(np.float32(np.log(0.01)))
    if name == "hormones":
        fills = {
            "hormone_emit": 0.5,
            "hormone_m_emit": 0.8,
            "hormone_rec_gain": 0.6,
            "hormone_rec_bias": 0.5,
            "hormone_rec_plast": 0.7,
            "hormone_rec_eta": 0.3,
            "hormone_rec_noise": -0.2,
            "hormone_rec_phasic_plast": 0.8,
            "hormone_rec_phasic_bias": 0.6,
        }
        for key, value in fills.items():
            out[key] = torch.full_like(out[key], value)
    if name == "stdp":
        out["stdp_f"] = torch.full_like(out["stdp_f"], 1.5)
    if name == "pc":
        # Seeded init leaves hidden nodes masked off (node_mask[:h_max] and hidden conn rows are 0),
        # which makes the predictive-coding weight update identically zero. Enable the hidden nodes
        # (h_max=4 in _init_brain) and their incoming input/state connections so the PC path runs.
        out["node_mask"][:4] = 1.0
        out["conn_mask"][:4, :8] = 1.0
        out["conn_mask"][:4, 20:24] = 1.0
    return out


def _flatten(prefix: str, tree: dict, out: dict) -> None:
    """Copies every non-RNG leaf of a nested dict into `out` under `prefix/key` keys."""
    for key, value in tree.items():
        if key == "rng":
            continue
        if isinstance(value, dict):
            _flatten(f"{prefix}/{key}", value, out)
        else:
            out[f"{prefix}/{key}"] = np.asarray(value)


def _init_brain(name: str, seed: int = 3):
    cfg = matter_brain_config(
        spatial_cells=4,
        spatial_channels=4,
        scalar_inputs=4,
        n_outputs=13,
        GROW_HIDDEN_MAX=4,
        GROW_INIT_CONNS=4,
        GROW_RESIDUAL_LAYERS=0,
        **VARIANTS[name],
    )
    brain = GrowingBrain(cfg)
    key = randomness.key(seed)
    obs = _obs()
    genome = brain.init(key, brain.initialize_carry(key, None), obs)
    return cfg, brain, brain.prepare(_tweak(name, genome)), obs


def _run_variant(name: str) -> dict:
    """Runs one variant for 4 rewarded steps and returns every captured leaf."""
    _cfg, brain, genome, obs = _init_brain(name)
    out: dict = {}
    _flatten(f"{name}/genome", genome, out)

    carry = brain.initialize_carry(randomness.key(0), None)
    logits = []
    for reward in torch.as_tensor(REWARDS):
        action, carry = brain.apply(genome, carry, obs.replace(reward_delta=reward))
        logits.append(action.logits)
    out[f"{name}/logits"] = torch.stack(logits).numpy()
    if brain.retina:
        # The archive includes the last reading in ret_e. The world now has until the next decision to correct it.
        assert torch.equal(carry["ret_input"], obs.aim_features)
        _, following = brain.apply(genome, carry, obs)
        carry["ret_e"] = following["ret_e"]
        del carry["ret_input"]
    _flatten(f"{name}/carry", carry, out)
    return out


def compute_golden() -> dict:
    out: dict = {}
    for name in VARIANTS:
        out.update(_run_variant(name))
    _cfg, _brain, genome, _obs0 = _init_brain("dense")
    _cfg2, _brain2, genome2, _obs2 = _init_brain("dense", seed=4)
    mutated = mutate_growing(randomness.key(5), genome, 0.1, n_out=13)
    _flatten("mutate/genome", mutated, out)
    child = crossover_growing(randomness.key(6), genome, genome2, n_out=13)
    _flatten("crossover/genome", child, out)
    return out


def _compare(key: str, actual: np.ndarray, expected: np.ndarray) -> None:
    """Allow float32 rounding of computed values while preserving structure and gene defaults."""
    assert actual.dtype == expected.dtype and actual.shape == expected.shape, key
    random_genes = {"abcde", "w0", "ret_w0", "ret_a", "ret_b"}
    if key.startswith("mutate/"):
        random_genes.update(("retain", "oja"))
    computed = "/carry/" in key or key.endswith("/logits") or key.rsplit("/", 1)[-1] in random_genes
    if computed and expected.dtype == np.float32:
        np.testing.assert_allclose(actual, expected, atol=6e-8, rtol=3e-7, equal_nan=False, err_msg=key)
    else:
        np.testing.assert_array_equal(actual, expected, err_msg=key)


def test_golden_precision_limits() -> None:
    """Check both sides of the float bounds and protect exact genome and structural checks."""
    value = np.array([1.0], dtype=np.float32)
    step = np.spacing(value)
    _compare("dense/logits", value + step, value)
    for name, delta in (
        ("dense/logits", 4),
        ("retina/carry/last_pre", 4),
        ("mutate/genome/w0", 4),
        ("dense/genome/conn_mask", 1),
        ("dense/genome/log_eta", 1),
    ):
        with pytest.raises(AssertionError):
            _compare(name, value + delta * step, value)
    with pytest.raises(AssertionError):
        _compare("dense/carry/node_mask", np.array([True]), np.array([False]))


def test_growing_brain_golden() -> None:
    """Compare every archived array and require byte-identical replays on the current CPU."""
    with np.load(GOLDEN, allow_pickle=False) as archive:
        captured = dict(archive)
    assert captured, "golden npz is empty"
    replayed, repeated = compute_golden(), compute_golden()
    assert set(replayed) == set(repeated) == set(captured)
    for key in sorted(captured):
        _compare(key, replayed[key], captured[key])
        assert replayed[key].tobytes() == repeated[key].tobytes(), key
