"""Contract tests for the static rate schedule of `run_steps`.
Static `run_steps`: zero runtime `cond`s in the main loop, bit-exact vs the runtime-cond
reference. Default tier k=4 (S=2), k=8 (S=1); `run_steps` static only when S <= 2.
The `run_ticks` siblings live in `test_tick_speed.py`.
"""

from itertools import product
from unittest.mock import Mock

import jax
import jax.numpy as jnp
import pytest
from _schedule_helpers import _assert_same_tree, _count_primitives

from evolutionary_neural_networks.brains.io import BrainAction
from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.step import DEFAULT_PASS_RATES, pass_rates_for_ticks
from evolutionary_neural_networks.matter.world import WorldConfig, init_world, run_steps, step_world
from sim import native

pytestmark = pytest.mark.xdist_group("world")

SMALL_GRID = Config(4, 4, 4)
AGENTS = 2
CANONICAL_CFG = WorldConfig(grid=Config(8, 8, 8), max_agents=2, physics_ticks=1, use_pass_rates=True)
CANONICAL_K4_CFG = WorldConfig(grid=Config(8, 8, 8), max_agents=2, physics_ticks=4, use_pass_rates=True)


class _StubBrain:
    """No-op brain: zero logits, step counter in the carry. Isolates the schedule."""

    def initialize_carry(self, key, obs=None):
        return {"key": key, "step": jnp.zeros((), jnp.int32)}

    def apply(self, params, carry, obs):
        del params, obs
        return BrainAction(logits=jnp.zeros((13,), jnp.float32)), {"key": carry["key"], "step": carry["step"] + 1}


@pytest.fixture(scope="module")
def brain() -> _StubBrain:
    """Return the stub brain used by the fast schedule tests."""
    return _StubBrain()


def _cfg(physics_ticks: int) -> WorldConfig:
    """Return the 4 cube world config with `physics_ticks` ticks per step."""
    return WorldConfig(grid=SMALL_GRID, max_agents=AGENTS, physics_ticks=physics_ticks)


@pytest.fixture(scope="module")
def init_state(chem, brain: _StubBrain):
    """Return one starting world state with two agents on the 4 cube grid."""
    return init_world(_cfg(1), chem, brain, jax.random.PRNGKey(0))


@pytest.fixture(scope="module", autouse=True)
def _clear_jax_caches():
    """Clear JAX caches at module teardown (this file retains several S=2 graphs)."""
    yield
    jax.clear_caches()


def _zero_metrics(count: int) -> dict:
    """Return zero last-step metrics with the step metric shapes (mirrors the world layer)."""
    return {
        "alive_count": jnp.zeros((), jnp.int32),
        "energy_mean": jnp.zeros((), jnp.float32),
        "health_mean": jnp.zeros((), jnp.float32),
        "reward_delta": jnp.zeros((count,), jnp.float32),
        "food_eaten": jnp.zeros((count,), jnp.float32),
        "food_energy_gain": jnp.zeros((count,), jnp.float32),
        "alive": jnp.zeros((count,), jnp.bool_),
    }


@native.reference()
def _reference_traced_steps(state, genomes, chem, brain, cfg, n_steps, rate_start_tick):
    """Reference traced rollout: a fori loop calling `step_world` with a traced schedule."""
    rate_start = jnp.asarray(rate_start_tick, jnp.int32)

    def body(index, carry):
        sched = rate_start + index * jnp.asarray(cfg.physics_ticks, jnp.int32)
        next_state, metrics = step_world(carry[0], genomes, chem, brain, cfg, rate_tick=sched)
        return next_state, metrics

    init = (state, _zero_metrics(int(state.bodies.pos.shape[0])))
    return jax.lax.fori_loop(jnp.zeros((), jnp.int32), jnp.asarray(n_steps, jnp.int32), body, init)


@pytest.fixture(scope="module")
def reference_fn(chem, brain: _StubBrain):
    """Return a getter for the traced-count reference, compiled once per k and shared."""
    cache: dict = {}

    def get_fn(cfg: WorldConfig):
        fn = jax.jit(lambda s, g, n, r: _reference_traced_steps(s, g, chem, brain, cfg, n, r))
        return cache.setdefault(cfg.physics_ticks, fn)

    return get_fn


def _assert_static_matches_reference(
    chem, brain, cfg, state, genomes, reference_fn, n_steps: int, rate_start: int
) -> None:
    """Assert one static-count rollout matches the reference at every prefix step, bit for bit."""
    fn = jax.jit(lambda s, g: run_steps(s, g, chem, brain, cfg, n_steps, rate_start_tick=rate_start))
    static_state, static_metrics = fn(state, genomes)
    ref_fn = reference_fn(cfg)
    for j in range(n_steps):
        ref_state, ref_metrics = ref_fn(
            state, genomes, jnp.asarray(j + 1, jnp.int32), jnp.asarray(rate_start, jnp.int32)
        )
        sliced = {key: value[j] for key, value in static_metrics.items()}
        _assert_same_tree(sliced, ref_metrics, f"k={cfg.physics_ticks} r={rate_start} n={n_steps} metrics[{j}]")
    _assert_same_tree(static_state, ref_state, f"k={cfg.physics_ticks} r={rate_start} n={n_steps}")


_ZERO_COND_PARAMS = [(4, 2), (8, 2)] + [pytest.param(k, n, marks=pytest.mark.slow) for k in (4, 8) for n in (4, 5)]


@pytest.mark.parametrize(("physics_ticks", "n_steps"), _ZERO_COND_PARAMS)
@native.reference()
def test_run_steps_static_schedule_has_zero_runtime_conds(chem, brain, init_state, physics_ticks, n_steps) -> None:
    """Static `run_steps` zero conds (no compile): default (4,2), (8,2) (S<=2); slow k in (4, 8) at n=4,5."""
    cfg, genomes = _cfg(physics_ticks), jnp.zeros((AGENTS,), jnp.float32)
    fn = lambda s, g: run_steps(s, g, chem, brain, cfg, n_steps, rate_start_tick=0)  # noqa: E731
    counts = _count_primitives(jax.make_jaxpr(fn)(init_state, genomes).jaxpr, {})
    conds = counts.get("cond", 0)
    assert conds == 0, f"k={physics_ticks} n_steps={n_steps}: {conds} conds (counts: {dict(sorted(counts.items()))})"


@pytest.mark.parametrize("physics_ticks", [4, 8])
@native.reference()
def test_run_steps_traced_schedule_conds_only_in_tail(chem, brain, init_state, physics_ticks) -> None:
    """Traced `run_steps`: conds only in tail body (k=4 S=2 at n=2; k=8 S=1 at n=3; S>2 falls back)."""
    cfg, genomes = _cfg(physics_ticks), jnp.zeros((AGENTS,), jnp.float32)
    args = (init_state, genomes, jnp.asarray(2 if physics_ticks == 4 else 3, jnp.int32))
    traced = jax.make_jaxpr(lambda s, g, n: run_steps(s, g, chem, brain, cfg, n, rate_start_tick=0))(*args)
    bodies = [_count_primitives(e.params["body_jaxpr"], {}) for e in traced.jaxpr.eqns if "body_jaxpr" in e.params]
    super_counts = next(c for c in bodies if "optimization_barrier" in c)
    super_conds, tail_conds = super_counts.get("cond", 0), sum(c.get("cond", 0) for c in bodies)
    tail_conds -= super_conds
    assert super_conds == 0 and tail_conds > 0, f"k={physics_ticks}: super={super_conds} tail={tail_conds}"


def test_pass_rates_for_ticks_preserves_life_cadence() -> None:
    """Scaling below 4 ticks keeps life and moisture on a 2-step cadence; 4+ ticks stay unchanged."""
    assert pass_rates_for_ticks(1) == (1, 1, 1, 1, 1, 1, 2, 1, 2)
    assert pass_rates_for_ticks(2) == (1, 1, 1, 1, 1, 1, 4, 1, 4)
    assert pass_rates_for_ticks(3) == (1, 1, 1, 1, 1, 1, 6, 1, 6)
    assert pass_rates_for_ticks(4) == DEFAULT_PASS_RATES
    assert pass_rates_for_ticks(8) == DEFAULT_PASS_RATES


def test_run_steps_k5_takes_fallback(chem, brain, init_state, monkeypatch, reference_fn) -> None:
    """k=5 (S=8) with int rate_start skips both static fns; result still bit-exact vs the reference."""
    boom = Mock(side_effect=AssertionError("static path taken at k=5"))
    for name in ("_run_steps_static_int", "_run_steps_static_traced"):
        monkeypatch.setattr(f"evolutionary_neural_networks.matter.world.rollout.{name}", boom)
    genomes = jnp.zeros((AGENTS,), jnp.float32)
    _assert_static_matches_reference(chem, brain, _cfg(5), init_state, genomes, reference_fn, 1, 0)


def test_run_steps_k1_takes_static(chem, brain, init_state, monkeypatch) -> None:
    mock = Mock(side_effect=AssertionError("static-int taken"))
    monkeypatch.setattr("evolutionary_neural_networks.matter.world.rollout._run_steps_static_int", mock)
    with pytest.raises(AssertionError, match="static-int taken"):
        run_steps(init_state, jnp.zeros((AGENTS,), jnp.float32), chem, brain, _cfg(1), 1, rate_start_tick=0)
    assert mock.call_count == 1 and mock.call_args.args[7] == 2


def test_run_steps_k4_still_takes_static(chem, brain, init_state, monkeypatch) -> None:
    mock = Mock(side_effect=AssertionError("static-int taken"))
    monkeypatch.setattr("evolutionary_neural_networks.matter.world.rollout._run_steps_static_int", mock)
    with pytest.raises(AssertionError, match="static-int taken"):
        run_steps(init_state, jnp.zeros((AGENTS,), jnp.float32), chem, brain, _cfg(4), 1, rate_start_tick=0)
    assert mock.call_count == 1 and mock.call_args.args[7] == 2


@pytest.mark.parametrize("traced_count", [False, True])
@pytest.mark.parametrize(("clock", "expected"), [(2**31 - 3, 2), (2**31 - 1, 1)])
def test_run_steps_wraps_the_signed_rate_clock(chem, brain, init_state, traced_count, clock, expected) -> None:
    """Life runs at 2147483646 and -2147483646 when those multiples of six fall within the rollout."""
    genomes = jnp.zeros((AGENTS,), jnp.float32)
    residue = clock % 6

    @jax.jit
    def age(state, start, count):
        after, _ = run_steps(
            state,
            genomes,
            chem,
            brain,
            _cfg(3),
            count if traced_count else 2,
            rate_start_tick=start,
            rate_start_mod=residue,
        )
        return after.cells.age[0, 0, 0]

    # Reuse the same compiled rollout with a negative start that has the same residue.
    assert age(init_state, residue - 6, 2) == 1
    assert age(init_state, clock, 2) == expected


def test_run_steps_zero_steps_returns_init_state(chem, brain, init_state) -> None:
    """n_steps=0: both dispatch paths return the initial state unchanged, with zero-length metrics."""
    genomes = jnp.zeros((AGENTS,), jnp.float32)
    for physics_ticks in (1, 2, 5):
        cfg = _cfg(physics_ticks)
        state, metrics = run_steps(init_state, genomes, chem, brain, cfg, 0, rate_start_tick=3)
        _assert_same_tree(state, init_state, f"k={physics_ticks} n_steps=0 state")
        for key, value in metrics.items():
            assert value.shape[0] == 0, f"k={physics_ticks} n_steps=0: metrics[{key}] shape {value.shape}"


_MATRIX_PARAMS = [
    pytest.param(k, n, r, marks=pytest.mark.slow) if (k, n, r) != (4, 2, 3) else (k, n, r)
    for k, n, r in product((1, 2, 3, 4), (1, 2), (0, 3))
]


@pytest.mark.parametrize(("physics_ticks", "n_steps", "rate_start"), _MATRIX_PARAMS)
def test_run_steps_bit_exact_small_matrix(
    chem, brain, init_state, reference_fn, physics_ticks, n_steps, rate_start
) -> None:
    """Static `run_steps` bit-exact vs shared reference; default [4-2-3] only (n=2=S, one scan block)."""
    cfg, genomes = _cfg(physics_ticks), jnp.zeros((AGENTS,), jnp.float32)
    _assert_static_matches_reference(chem, brain, cfg, init_state, genomes, reference_fn, n_steps, rate_start)


def _assert_canonical_one_step(chem, brain, cfg, ref_fn, label: str) -> None:
    state = init_world(cfg, chem, brain, jax.random.PRNGKey(0))
    genomes = jnp.zeros((2, 13), jnp.float32)
    static_fn = jax.jit(lambda s, g: run_steps(s, g, chem, brain, cfg, 1, rate_start_tick=0))
    static_state, static_metrics = static_fn(state, genomes)
    ref_state, ref_metrics = ref_fn(state, genomes)
    _assert_same_tree(static_state, ref_state, f"{label} state")
    _assert_same_tree({key: value[0] for key, value in static_metrics.items()}, ref_metrics, f"{label} metrics")


def test_run_steps_canonical_grid_k4_one_step_matches_step_world(chem, canonical_logit_brain) -> None:
    ref_fn = jax.jit(lambda s, g: step_world(s, g, chem, canonical_logit_brain, CANONICAL_K4_CFG))
    _assert_canonical_one_step(chem, canonical_logit_brain, CANONICAL_K4_CFG, ref_fn, "canonical k=4 n=1")


@pytest.mark.slow
def test_run_steps_canonical_one_step_matches_step_world(chem, canonical_logit_brain, canonical_step_logit) -> None:
    """Canonical k=1 (S=8) one-step vs `canonical_step_logit` (slow; 10.7 s). Fast sibling: k=4 test above."""
    _assert_canonical_one_step(chem, canonical_logit_brain, CANONICAL_CFG, canonical_step_logit, "canonical n=1")


@pytest.mark.parametrize("n_steps", [1, pytest.param(2, marks=pytest.mark.slow)])
def test_run_steps_traced_n_steps_bit_exact_small(chem, brain, init_state, reference_fn, n_steps) -> None:
    """Traced-count `run_steps` k=4 (S=2) vs shared fori reference (rate 0); default n=1 also checks n=3."""
    cfg = _cfg(4)
    g = jnp.zeros((AGENTS,), jnp.float32)
    new_fn = jax.jit(lambda s, g, n: run_steps(s, g, chem, brain, cfg, n, rate_start_tick=0))
    ref_fn = reference_fn(cfg)
    zero = jnp.zeros((), jnp.int32)
    for count in (n_steps, 3) if n_steps == 1 else (n_steps,):
        traced_n = jnp.asarray(count, jnp.int32)
        _assert_same_tree(new_fn(init_state, g, traced_n), ref_fn(init_state, g, traced_n, zero), f"n={count}")


@pytest.mark.slow
def test_run_steps_bit_exact_full_matrix_slow(chem, brain, init_state, reference_fn) -> None:
    """Full static matrix k=1..8, rate {0,3}, n {1,2,3,5,8,9} (slow). Fast siblings: canonical k=4, [4-2-3]."""
    genomes = jnp.zeros((AGENTS,), jnp.float32)
    for physics_ticks in range(1, 9):
        cfg = _cfg(physics_ticks)
        for rate_start in (0, 3):
            for n_steps in (1, 2, 3, 5, 8, 9):
                _assert_static_matches_reference(
                    chem, brain, cfg, init_state, genomes, reference_fn, n_steps, rate_start
                )
        jax.clear_caches()


@pytest.mark.slow
def test_run_steps_traced_n_steps_bit_exact_slow(chem, brain, init_state, reference_fn) -> None:
    """Traced-count k=1 (S=8) n{1,2} and k=4 n{1,2,5,9} (slow) vs shared reference. Fast sibling: traced k=4 above."""
    g = jnp.zeros((AGENTS,), jnp.float32)
    zero = jnp.zeros((), jnp.int32)
    for physics_ticks, counts in ((1, (1, 2)), (4, (1, 2, 5, 9))):
        cfg = _cfg(physics_ticks)
        new_fn = jax.jit(lambda s, g, n, cfg=cfg: run_steps(s, g, chem, brain, cfg, n, rate_start_tick=0))
        ref_fn = reference_fn(cfg)
        for n_steps in counts:
            traced_n = jnp.asarray(n_steps, jnp.int32)
            label = f"k={physics_ticks} n={n_steps}"
            _assert_same_tree(new_fn(init_state, g, traced_n), ref_fn(init_state, g, traced_n, zero), label)
        jax.clear_caches()
