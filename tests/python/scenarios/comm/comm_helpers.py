"""Shared catalog builders and constants for the communication-stage test modules."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from evolutionary_neural_networks.brains.genome_io import tile_genome
from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import BrainAction, BrainObs
from evolutionary_neural_networks.matter.agents.actions import apply_actions
from evolutionary_neural_networks.matter.agents.bodies import BodyConfig, is_passable
from evolutionary_neural_networks.matter.agents.senses import sense_all
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.scripted.comm import ScriptedScout
from evolutionary_neural_networks.matter.world import WorldConfig, init_world
from evolutionary_neural_networks.scenarios.tasks.comm import (
    build_comm_cells,
    comm_chem,
    food_side_draw,
    make_comm_rollout,
)

CATALOG_DIR = Path(__file__).resolve().parents[4] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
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


class _CounterListener:
    """Noop listener whose carry counts applies (`carry["n"] + 1` per step).

    One-field carry for the single-compile listener-carry test in
    `test_comm_rollout.py`: after `trials=2, steps_per_trial=2` the
    final count is 4 only if the rollout keeps the listener carry
    across trials (a per-trial reset would leave 2). Logits are
    zeros of width 14, matching the scout's channel count.
    """

    def initialize_carry(self, key, obs=None):
        return {"n": jnp.zeros((), jnp.int32)}

    def default_params(self) -> dict:
        return {}

    def apply(self, params, carry, obs):
        return BrainAction(logits=jnp.zeros((14,), jnp.float32)), {"n": carry["n"] + 1}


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

    Shared by the default comm tests and the slow tier (brief 372
    section 3B): one cached compile per shape instead of an eager
    primitive storm.
    """
    key = (id(chem), cfg)
    if key not in _SENSE_JIT:
        _SENSE_JIT[key] = jax.jit(lambda cells, bodies: sense_all(cells, bodies, chem, cfg))
    return _SENSE_JIT[key]


def _apply_jit(chem: Chemistry, cfg: BodyConfig):
    """Return a cached jitted `apply_actions` for one (catalog, config) pair.

    Shared by the default comm tests and the slow tier, like `_sense_jit`.
    """
    key = (id(chem), cfg)
    if key not in _APPLY_JIT:
        _APPLY_JIT[key] = jax.jit(lambda cells, bodies, logits, k: apply_actions(cells, bodies, logits, chem, cfg, k))
    return _APPLY_JIT[key]


def _passable_jit(chem: Chemistry):
    """Return a cached jitted `is_passable` for one catalog.

    Shared by the slow tier, like `_sense_jit`.
    """
    if id(chem) not in _PASSABLE_JIT:
        _PASSABLE_JIT[id(chem)] = jax.jit(lambda material: is_passable(material, chem))
    return _PASSABLE_JIT[id(chem)]


_INIT_JIT: dict = {}


def _init_world_jit(chem: Chemistry, wcfg: WorldConfig, brain):
    """Return a cached jitted `init_world` for one (catalog, config, brain type).

    Mail 386 item 6 (round 3 storm rows): eager `init_world` compiles one
    kernel per op on the concrete grid (the counter rollout setup and
    the comm pair worlds each paid several). With `cells` and
    `spawn_pos` given, `init_world` is pure under jit (see
    `matter.world.reset_bodies`), so one cached compile serves every
    world of the same shape in a test. Brains used here are stateless
    stubs, so the cache keys on the brain type, not the instance.
    """
    key = (id(chem), wcfg, type(brain))
    if key not in _INIT_JIT:
        _INIT_JIT[key] = jax.jit(lambda cells, spawn, k: init_world(wcfg, chem, brain, k, spawn_pos=spawn, cells=cells))
    return _INIT_JIT[key]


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


_COUNTER_SETUPS: dict = {}


def _counter_setup(chem_c, worlds: int):
    """Build stacked comm states for the counter-listener rollout.

    Same layout, facing, and keys as the `GrowingBrain` setup in
    `test_comm_rollout.py`, but states are seeded with the
    `_CounterListener` brain (its agent-1 carry is the rollout
    listener carry) and listener genomes are unused zeros.
    """
    cache_key = (id(chem_c), worlds)
    if cache_key in _COUNTER_SETUPS:
        return _COUNTER_SETUPS[cache_key]
    brain_listener = _CounterListener()
    wcfg = WorldConfig(grid=GRID_MIN, body=BodyConfig(signal_channels=2), max_agents=2, physics_ticks=1)
    init_jit = _init_world_jit(chem_c, wcfg, brain_listener)
    states_list, west_list, east_list, food_list = [], [], [], []
    for w in range(worlds):
        cells, spawn, meta = build_comm_cells(GRID_MIN, chem_c, seed=9200 + w, side=w % 4, food_side=w % 2)
        state = init_jit(cells, jnp.asarray(spawn, dtype=jnp.int32), jax.random.PRNGKey(9300 + w))
        state = state.replace(bodies=state.bodies.replace(facing=jnp.asarray(meta["init_facing"], dtype=jnp.int32)))
        states_list.append(state)
        west_list.append(np.asarray(meta["west_mask"]))
        east_list.append(np.asarray(meta["east_mask"]))
        food_list.append(int(meta["food_side"]))
    states = jax.tree.map(lambda *xs: jnp.stack(xs), *states_list)
    setup = {
        "brain_listener": brain_listener,
        "wcfg": wcfg,
        "states": states,
        "scout_genomes": tile_genome(ScriptedScout().default_params(), worlds),
        "listener_genomes": jnp.zeros((worlds, 1), jnp.float32),
        "west": jnp.asarray(np.stack(west_list)),
        "east": jnp.asarray(np.stack(east_list)),
        "food0": jnp.asarray(food_list, dtype=jnp.int32),
        "rng_keys": jax.random.split(jax.random.PRNGKey(12345), worlds),
        "worlds": worlds,
    }
    _COUNTER_SETUPS[cache_key] = setup
    return setup


def _assert_rollout_outputs(out, worlds: int, steps_per_trial: int, trials: int) -> None:
    """Pin all 9 rollout outputs: shapes, dtypes, and value bounds.

    Restored from the pre-shrink food-side test (mail 353): group
    food sums the per-trial food, per-trial food is never negative,
    the scout signal mean is finite, alive steps stay within the
    total step count, and a correct final choice implies some
    chamber was entered.
    """
    assert len(out) == 9
    group_food, alive, scout_sig, correct, chose_any, t_correct, t_food, food_seq, _carry = out
    assert np.asarray(group_food).shape == (worlds,) and np.asarray(group_food).dtype == np.float32
    assert np.asarray(alive).shape == (worlds, 2) and np.asarray(alive).dtype == np.float32
    assert np.asarray(scout_sig).shape == (worlds, 2) and np.asarray(scout_sig).dtype == np.float32
    assert np.asarray(correct).shape == (worlds,) and np.asarray(correct).dtype == np.bool_
    assert np.asarray(chose_any).shape == (worlds,) and np.asarray(chose_any).dtype == np.bool_
    assert np.asarray(t_correct).shape == (worlds, trials) and np.asarray(t_correct).dtype == np.bool_
    assert np.asarray(t_food).shape == (worlds, trials) and np.asarray(t_food).dtype == np.float32
    assert np.asarray(food_seq).shape == (worlds, trials) and np.asarray(food_seq).dtype == np.int32
    np.testing.assert_allclose(np.asarray(group_food), np.asarray(t_food).sum(axis=1), atol=1e-3)
    assert bool(np.all(np.asarray(t_food) >= 0.0))
    assert bool(np.all(np.isfinite(np.asarray(scout_sig))))
    total = steps_per_trial * trials
    assert bool(np.all(np.asarray(alive) >= 0.0) and np.all(np.asarray(alive) <= total))
    assert bool(np.all(~np.asarray(correct) | np.asarray(chose_any)))


def _assert_food_seq(setup, out) -> None:
    """Pin the 2-trial food sequence: trial 0 passed sides, trial 1 the draw."""
    food_seq = np.asarray(out[7])
    assert food_seq.shape == (setup["worlds"], 2) and food_seq.dtype == np.int32
    np.testing.assert_array_equal(food_seq[:, 0], np.asarray(setup["food0"]))
    keys = np.asarray(setup["rng_keys"])
    for w in range(setup["worlds"]):
        assert int(food_seq[w, 1]) == int(food_side_draw(jnp.asarray(keys[w]), 1))


def _assert_rerun_equal(out, out_b) -> None:
    """Pin a rerun: the first 8 outputs and every final-carry leaf match."""
    for idx in range(8):
        np.testing.assert_array_equal(np.asarray(out[idx]), np.asarray(out_b[idx]))
    for leaf_a, leaf_b in zip(jax.tree.leaves(out[8]), jax.tree.leaves(out_b[8]), strict=True):
        np.testing.assert_array_equal(np.asarray(leaf_a), np.asarray(leaf_b))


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
