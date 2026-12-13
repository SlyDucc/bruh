"""Shared catalog builders and constants for the communication-stage test modules."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import BrainAction, BrainObs
from evolutionary_neural_networks.matter.actions import apply_actions
from evolutionary_neural_networks.matter.bodies import BodyConfig, is_passable
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.scripted_comm import ScriptedScout
from evolutionary_neural_networks.matter.senses import sense_all
from evolutionary_neural_networks.scenarios.comm import (
    comm_chem,
    make_comm_rollout,
)

CATALOG_DIR = Path(__file__).resolve().parents[2] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
GRID_MIN = Config(14, 8, 14)
NEAR_AHEAD = 22
_FWD_XZ = ((1, 0), (0, 1), (-1, 0), (0, -1))


def _make_chem() -> Chemistry:
    """Return the compiled shipped catalog."""
    return compile_catalog(CATALOG_DIR)


def _make_chem_c(chem: Chemistry) -> Chemistry:
    """Return the comm chemistry (no fruit rot, glass hardness 80)."""
    return comm_chem(chem)


def _mid(chem: Chemistry, name: str) -> int:
    """Return the material id for a name in a compiled catalog."""
    return chem.names.index(name)


class _StubBrain:
    """Carry-only brain for `init_world`; tests drive actions directly."""

    def initialize_carry(self, key, obs=None):
        return {"key": key}

    def default_params(self) -> dict:
        return {}

    def apply(self, params, carry, obs):
        return BrainAction(logits=jnp.zeros((13,), jnp.float32)), carry


def _logits(specs, width):
    """Build a `(A, width)` logit array from per-agent index maps."""
    arr = np.zeros((len(specs), width), dtype=np.float32)
    for i, spec in enumerate(specs):
        for index, value in spec.items():
            arr[i, index] = value
    return jnp.asarray(arr)


_GENOMES: dict = {}


def _fresh_genome(brain_cfg: dict, seed: int):
    """Return one `GrowingBrain` genome built the way `test_genome_io` does.

    Cached per (config, seed): the build is deterministic and callers
    never mutate the genome arrays in place.
    """
    key = (repr(sorted(brain_cfg.items())), seed)
    if key not in _GENOMES:
        brain = GrowingBrain(brain_cfg)
        obs = _matter_obs(int(brain_cfg["BRAIN_SCALAR_INPUTS"]), seed=21)
        genome = brain.init(jax.random.PRNGKey(seed), brain.initialize_carry(jax.random.PRNGKey(seed), None), obs)
        _GENOMES[key] = (brain, genome)
    return _GENOMES[key]


def _fruit_rgb(chem: Chemistry) -> np.ndarray:
    """Return the normalised fruit colour from the compiled catalog."""
    return np.asarray(chem.color[_mid(chem, "fruit")], dtype=np.float32) / 255.0


def _min_fruit_dist(spatial_agent, fruit_rgb: np.ndarray) -> float:
    """Return the least RGB distance to fruit over sensed cells."""
    rgb = np.asarray(spatial_agent)[..., 0:3].reshape(-1, 3)
    return float(np.linalg.norm(rgb - fruit_rgb[None, :], axis=1).min())


_SENSE_JIT: dict = {}
_APPLY_JIT: dict = {}
_PASSABLE_JIT: dict = {}


def _sense_jit(chem: Chemistry, cfg: BodyConfig):
    """Return a cached jitted `sense_all` for one (catalog, config) pair.

    Slow-tier only (mail 346): fast tests call the raw pass under
    `jax.disable_jit()` instead of paying a compile per shape.
    """
    key = (id(chem), cfg)
    if key not in _SENSE_JIT:
        _SENSE_JIT[key] = jax.jit(lambda cells, bodies: sense_all(cells, bodies, chem, cfg))
    return _SENSE_JIT[key]


def _apply_jit(chem: Chemistry, cfg: BodyConfig):
    """Return a cached jitted `apply_actions` for one (catalog, config) pair.

    Slow-tier only (mail 346), like `_sense_jit`.
    """
    key = (id(chem), cfg)
    if key not in _APPLY_JIT:
        _APPLY_JIT[key] = jax.jit(lambda cells, bodies, logits, k: apply_actions(cells, bodies, logits, chem, cfg, k))
    return _APPLY_JIT[key]


def _passable_jit(chem: Chemistry):
    """Return a cached jitted `is_passable` for one catalog.

    Slow-tier only (mail 346), like `_sense_jit`.
    """
    if id(chem) not in _PASSABLE_JIT:
        _PASSABLE_JIT[id(chem)] = jax.jit(lambda material: is_passable(material, chem))
    return _PASSABLE_JIT[id(chem)]


_ROLLOUT_JIT: dict = {}


def _comm_rollout_jit(chem_c, brain_listener, wcfg, steps_per_trial: int, trials: int, rng_keys):
    """Return the cached jitted comm rollout for one pinned configuration.

    One `make_comm_rollout` graph per (catalog, listener brain, world
    config, steps, trials, rng keys): reruns in a test reuse the same
    compiled rollout instead of recompiling (mail 369 round 2).
    """
    key = (id(chem_c), id(brain_listener), id(wcfg), steps_per_trial, trials, np.asarray(rng_keys).tobytes())
    if key not in _ROLLOUT_JIT:
        _ROLLOUT_JIT[key] = make_comm_rollout(
            chem_c,
            ScriptedScout(),
            brain_listener,
            wcfg,
            steps_per_trial=steps_per_trial,
            trials=trials,
            rng_keys=rng_keys,
        )
    return _ROLLOUT_JIT[key]


def _matter_obs(scalar_len: int, seed: int) -> BrainObs:
    """Return a fixed non-zero matter observation for genome tests."""
    rng = np.random.default_rng(seed)
    return BrainObs(
        spatial=jnp.asarray(rng.normal(0.0, 0.5, (54, 10)), dtype=jnp.float32),
        scalar=jnp.asarray(np.linspace(-0.5, 0.5, scalar_len), dtype=np.float32),
        aim_features=jnp.zeros((10,), dtype=jnp.float32),
        reward_delta=jnp.zeros((), dtype=jnp.float32),
        born=jnp.zeros((), dtype=jnp.bool_),
    )
