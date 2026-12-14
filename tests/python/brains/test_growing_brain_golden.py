"""Golden equivalence capture for `GrowingBrain`.

Captures seeded init genomes, `apply` outputs over several steps with plasticity on, and
`mutate_growing`/`crossover_growing` outputs for tiny configs (dense, dense RigL, list RigL,
hormones with phasic receptors, STDP, predictive coding, retina on) into `golden_growing_brain.npz`.
Reference runs require exact equality. Hosted CPU runs opt into bounded rounding checks.
"""

from __future__ import annotations

import os
from pathlib import Path

import flax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import BrainObs, matter_brain_config
from evolutionary_neural_networks.brains.mutate import crossover_growing, mutate_growing

GOLDEN = Path(__file__).parent / "golden_growing_brain.npz"
REWARDS = np.asarray([4.0, -4.0, 8.0, -2.0], np.float32)
OUT_KEYS = ("logits",)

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
        spatial=jnp.asarray(spatial),
        scalar=jnp.asarray(np.ones((4,), np.float32)),
        aim_features=jnp.zeros((4,), jnp.float32),
        reward_delta=jnp.asarray(np.float32(0.0)),
        born=jnp.asarray(np.zeros((), bool)),
    )


def _fill(array, value: float):
    """A filled copy of `array` built in numpy, so no eager kernel compiles per key."""
    arr = np.asarray(array)
    return jnp.asarray(np.full(arr.shape, value, dtype=arr.dtype))


def _tweak(name: str, genome: dict) -> dict:
    """Deterministic genome tweaks that switch each variant's plasticity path on."""
    out = dict(genome)
    if name == "dense_rigl":
        out["log_theta_grow"] = jnp.asarray(np.float32(np.log(0.01)))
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
            out[key] = _fill(out[key], value)
    if name == "stdp":
        out["stdp_f"] = _fill(out["stdp_f"], 1.5)
    if name == "pc":
        # Seeded init leaves hidden nodes masked off (node_mask[:h_max] and hidden conn rows are 0),
        # which makes the predictive-coding weight update identically zero. Enable the hidden nodes
        # (h_max=4 in _init_brain) and their incoming input/state connections so the PC path runs.
        out["node_mask"] = out["node_mask"].at[:4].set(1.0)
        out["conn_mask"] = out["conn_mask"].at[:4, :8].set(1.0).at[:4, 20:24].set(1.0)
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
    """Builds one variant brain and its seeded genome (prepared for list brains)."""
    cfg = matter_brain_config(
        spatial_cells=4,
        spatial_channels=4,
        scalar_inputs=4,
        n_outputs=13,
        GROW_HIDDEN_MAX=4,
        GROW_INIT_CONNS=4,
        **VARIANTS[name],
    )
    brain = GrowingBrain(cfg)
    key = jax.random.PRNGKey(seed)
    obs = _obs()
    params = jax.jit(lambda k, o: brain.init(k, brain.initialize_carry(k, None), o))(key, obs)
    genome = flax.core.unfreeze(params["params"] if "params" in params else params)
    genome = _tweak(name, genome)
    if brain.slots:
        genome = jax.jit(lambda g: brain.prepare(g))(genome)
    return cfg, brain, genome, obs


def _run_variant(name: str) -> dict:
    """Runs one variant for 4 rewarded steps and returns every captured leaf."""
    _cfg, brain, genome, obs = _init_brain(name)
    out: dict = {}
    _flatten(f"{name}/genome", genome, out)

    @jax.jit
    def run(genome_, carry_):
        def step(carry, reward):
            step_obs = BrainObs(
                spatial=obs.spatial,
                scalar=obs.scalar,
                aim_features=obs.aim_features,
                reward_delta=reward,
                born=obs.born,
            )
            action, carry_next = brain.apply(genome_, carry, step_obs)
            return carry_next, action.logits

        return jax.lax.scan(step, carry_, jnp.asarray(REWARDS))

    carry0 = brain.initialize_carry(jax.random.PRNGKey(0), None)
    carry, logits = run(genome, carry0)
    out[f"{name}/logits"] = np.asarray(logits)
    _flatten(f"{name}/carry", carry, out)
    return out


def compute_golden() -> dict:
    """All captured arrays for every variant plus mutate/crossover of the dense genome."""
    out: dict = {}
    for name in VARIANTS:
        out.update(_run_variant(name))
    _cfg, _brain, genome, _obs0 = _init_brain("dense")
    _cfg2, _brain2, genome2, _obs2 = _init_brain("dense", seed=4)
    mutated = mutate_growing(jax.random.PRNGKey(5), genome, 0.1, n_out=13)
    _flatten("mutate/genome", mutated, out)
    child = crossover_growing(jax.random.PRNGKey(6), genome, genome2, n_out=13)
    _flatten("crossover/genome", child, out)
    return out


def _compare(key: str, actual: np.ndarray, expected: np.ndarray, mode: str) -> None:
    """Keep genomes and discrete state exact across all CPU backends."""
    assert mode in {"exact", "cpu", "optimized"}
    assert actual.dtype == expected.dtype and actual.shape == expected.shape, key
    if expected.dtype == np.float32 and ("/carry/" in key or key.endswith("/logits")):
        if mode == "cpu" and key == "retina/carry/last_pre":
            # Hosted CPU replays differed by one or two representable float32 steps.
            assert np.isfinite(actual).all() and np.isfinite(expected).all(), key
            np.testing.assert_array_max_ulp(actual, expected, maxulp=2)
            return
        if mode == "optimized":
            # --runslow enables XLA optimizations. Allow cancellation near zero and scaling at larger magnitudes.
            np.testing.assert_allclose(actual, expected, atol=6e-8, rtol=3e-7, equal_nan=False, err_msg=key)
            return
    np.testing.assert_array_equal(actual, expected, err_msg=key)


def test_golden_precision_limits() -> None:
    """Exercise both sides of the CPU bounds and protect exact genome and structural checks."""
    value = np.array([1.0], dtype=np.float32)
    step = np.spacing(value)
    key = "retina/carry/last_pre"
    _compare(key, value + 2 * step, value, "cpu")
    _compare("dense/logits", value + step, value, "optimized")
    for name, mode, delta in (
        (key, "exact", 1),
        (key, "cpu", 3),
        ("dense/logits", "cpu", 1),
        ("dense/logits", "optimized", 4),
        ("mutate/genome/w", "optimized", 1),
    ):
        with pytest.raises(AssertionError):
            _compare(name, value + delta * step, value, mode)
    with pytest.raises(AssertionError):
        _compare("dense/carry/node_mask", np.array([True]), np.array([False]), "optimized")


def test_growing_brain_golden_bit_exact() -> None:
    """Every seeded init, step, mutate, and crossover output matches the captured golden arrays."""
    captured = dict(np.load(GOLDEN))
    assert captured, "golden npz is empty"
    replayed = compute_golden()
    assert set(replayed) == set(captured), sorted(set(replayed) ^ set(captured))[:10]
    for key in sorted(captured):
        _compare(key, replayed[key], captured[key], os.getenv("ENN_GOLDEN_MODE", "exact"))
