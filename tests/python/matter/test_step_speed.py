"""Contract tests for the static rate schedule (brief 276, sections 1.1 and 3.1).

`run_steps` with a Python-int `rate_start_tick` and `run_ticks` with a static start must trace
with zero runtime `cond` primitives in the main loop and must match a runtime-cond reference
(`step_world` / `run_tick` with a traced schedule) bit for bit on every `Cells` field, every
and every metric.

Default tier (mails 369, 372): the k=2 `make_jaxpr` checks (no compile), the zero-step
edges, the `run_ticks` zero-cond trace at n_ticks=1, bit-exact `[2-2-0]` and `[2-1-3]`
(rate_start 3), the traced-count k=1 n_steps=1 case (`_run_steps_static_traced`), and the
traced `run_ticks` fori case at n_ticks=1 (`_run_ticks_fori`). Every other bit-exact case
measured 4.2-46.1 s cold, so it is slow below, each naming its fast sibling.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.io import BrainAction
from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.step import DEFAULT_PASS_RATES, DEFAULT_PASSES, run_tick, run_ticks
from evolutionary_neural_networks.matter.world import WorldConfig, WorldState, init_world, run_steps, step_world

CATALOG_DIR = Path(__file__).resolve().parents[3] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"
SMALL_GRID = Config(4, 4, 4)
AGENTS = 2


class _StubBrain:
    """No-op brain: zero logits, step counter in the carry. Isolates the schedule."""

    def initialize_carry(self, key, obs=None):
        return {"key": key, "step": jnp.zeros((), jnp.int32)}

    def apply(self, params, carry, obs):
        del params, obs
        return BrainAction(logits=jnp.zeros((13,), jnp.float32)), {"key": carry["key"], "step": carry["step"] + 1}


@pytest.fixture(scope="module")
def chem() -> Chemistry:
    """Return the compiled shipped catalog."""
    return compile_catalog(CATALOG_DIR)


@pytest.fixture(scope="module")
def brain() -> _StubBrain:
    """Return the stub brain used by the fast schedule tests."""
    return _StubBrain()


def _cfg(physics_ticks: int) -> WorldConfig:
    """Return the 4 cube world config with `physics_ticks` ticks per step."""
    return WorldConfig(grid=SMALL_GRID, max_agents=AGENTS, physics_ticks=physics_ticks)


@pytest.fixture(scope="module")
def init_state(chem: Chemistry, brain: _StubBrain) -> WorldState:
    """Return one starting world state with two agents on the 4 cube grid."""
    return init_world(_cfg(1), chem, brain, jax.random.PRNGKey(0))


def _raw(arr) -> np.ndarray:
    """Return raw integer bits for one host leaf, so bf16 and float32 compare exactly."""
    leaf = jnp.asarray(arr)
    if leaf.dtype == jnp.bfloat16:
        return np.asarray(leaf.view(jnp.uint16))
    if leaf.dtype == jnp.float32:
        return np.asarray(leaf.view(jnp.uint32))
    return np.asarray(leaf)


def _assert_same_tree(first, second, label: str) -> None:
    """Assert two pytrees match bit for bit leaf by leaf, with shape checks."""
    first_leaves = jax.tree.leaves(first)
    second_leaves = jax.tree.leaves(second)
    assert len(first_leaves) == len(second_leaves), f"{label}: leaf count differs"
    for index, (leaf_first, leaf_second) in enumerate(zip(first_leaves, second_leaves, strict=True)):
        first_raw = _raw(leaf_first)
        second_raw = _raw(leaf_second)
        assert first_raw.shape == second_raw.shape, (
            f"{label}: leaf {index} shape {first_raw.shape} != {second_raw.shape}"
        )
        np.testing.assert_array_equal(first_raw, second_raw, err_msg=f"{label}: leaf {index}")


def _zero_metrics(count: int) -> dict:
    """Return zero last-step metrics with the step metric shapes (mirrors the world layer)."""
    return {
        "alive_count": jnp.zeros((), jnp.int32),
        "energy_mean": jnp.zeros((), jnp.float32),
        "health_mean": jnp.zeros((), jnp.float32),
        "reward_delta": jnp.zeros((count,), jnp.float32),
        "food_eaten": jnp.zeros((count,), jnp.float32),
        "alive": jnp.zeros((count,), jnp.bool_),
    }


def _reference_traced_steps(state, genomes, chem, brain, cfg, n_steps, rate_start_tick):
    """Reference traced rollout: a fori loop calling `step_world` with a traced schedule."""
    rate_start = jnp.asarray(rate_start_tick, jnp.int32)
    count = int(state.bodies.pos.shape[0])

    def body(index, carry):
        sched = rate_start + index * jnp.asarray(cfg.physics_ticks, jnp.int32)
        next_state, metrics = step_world(carry[0], genomes, chem, brain, cfg, rate_tick=sched)
        return next_state, metrics

    init = (state, _zero_metrics(count))
    return jax.lax.fori_loop(jnp.zeros((), jnp.int32), jnp.asarray(n_steps, jnp.int32), body, init)


@pytest.fixture(scope="module")
def reference_fn(chem: Chemistry, brain: _StubBrain):
    """Return a getter for the traced-count reference, compiled once per k and shared (mail 365)."""
    cache: dict = {}

    def get_fn(cfg: WorldConfig):
        fn = cache.get(cfg.physics_ticks)
        if fn is None:
            fn = jax.jit(lambda s, g, n, r: _reference_traced_steps(s, g, chem, brain, cfg, n, r))
            cache[cfg.physics_ticks] = fn
        return fn

    return get_fn


def _assert_static_matches_reference(
    chem, brain, cfg, init_state, genomes, reference_fn, n_steps: int, rate_start: int
) -> None:
    """Assert one static-count rollout matches the reference at every prefix step, bit for bit."""
    label = f"k={cfg.physics_ticks} rate_start_tick={rate_start} n_steps={n_steps}"
    static_state, static_metrics = jax.jit(
        lambda s, g: run_steps(s, g, chem, brain, cfg, n_steps, rate_start_tick=rate_start)
    )(init_state, genomes)
    ref_fn = reference_fn(cfg)
    ref_state = None
    for j in range(n_steps):
        ref_state, ref_metrics = ref_fn(
            init_state, genomes, jnp.asarray(j + 1, jnp.int32), jnp.asarray(rate_start, jnp.int32)
        )
        sliced = {key: value[j] for key, value in static_metrics.items()}
        _assert_same_tree(sliced, ref_metrics, f"{label} metrics[{j}]")
    if ref_state is not None:
        _assert_same_tree(static_state, ref_state, label)


def _count_primitives(jaxpr, counts: dict) -> dict:
    """Count every primitive in a jaxpr, recursing into nested sub-jaxprs (scan bodies included)."""
    for eqn in jaxpr.eqns:
        counts[eqn.primitive.name] = counts.get(eqn.primitive.name, 0) + 1
        stack = list(eqn.params.values())
        while stack:
            value = stack.pop()
            if hasattr(value, "eqns"):
                _count_primitives(value, counts)
            elif isinstance(value, dict):
                stack.extend(value.values())
            elif isinstance(value, (list, tuple)):
                stack.extend(value)
    return counts


# k=2 stays default (mail 369): the k=2 rows are the fast siblings of the slow k values below.
_K_PARAMS = [k if k == 2 else pytest.param(k, marks=pytest.mark.slow) for k in range(1, 9)]


@pytest.mark.parametrize("physics_ticks", _K_PARAMS)
def test_run_steps_static_schedule_has_zero_runtime_conds(chem, brain, init_state, physics_ticks) -> None:
    """Static `run_steps` traces with zero conds, n_steps 4 and 5 (make_jaxpr, no compile; slow except k=2)."""
    cfg = _cfg(physics_ticks)
    genomes = jnp.zeros((AGENTS,), jnp.float32)
    for n_steps in (4, 5):
        traced = jax.make_jaxpr(
            lambda s, g, cfg=cfg, n=n_steps: run_steps(s, g, chem, brain, cfg, n, rate_start_tick=0)
        )(init_state, genomes)
        counts = _count_primitives(traced.jaxpr, {})
        conds = counts.get("cond", 0)
        assert conds == 0, (
            f"k={physics_ticks} n_steps={n_steps}: {conds} cond primitives in static run_steps jaxpr "
            f"(counts: {dict(sorted(counts.items()))})"
        )


@pytest.mark.parametrize("physics_ticks", _K_PARAMS)
def test_run_steps_traced_schedule_conds_only_in_tail(chem, brain, init_state, physics_ticks) -> None:
    """Traced `run_steps`: conds only in the tail, matching one reference step body (slow except k=2)."""
    cfg = _cfg(physics_ticks)
    genomes = jnp.zeros((AGENTS,), jnp.float32)
    args = (init_state, genomes, jnp.asarray(3, jnp.int32))
    new_jaxpr = jax.make_jaxpr(lambda s, g, n: run_steps(s, g, chem, brain, cfg, n, rate_start_tick=0))
    ref_jaxpr = jax.make_jaxpr(lambda s, g, n: _reference_traced_steps(s, g, chem, brain, cfg, n, 0))
    conds = _count_primitives(new_jaxpr(*args).jaxpr, {}).get("cond", 0)
    ref_conds = _count_primitives(ref_jaxpr(*args).jaxpr, {}).get("cond", 0)
    assert conds == ref_conds > 0, f"k={physics_ticks}: {conds} conds, tail-only reference has {ref_conds}"


def test_run_steps_zero_steps_returns_init_state(chem, brain, init_state) -> None:
    """n_steps=0: the static path returns the initial state unchanged, with zero-length metrics."""
    genomes = jnp.zeros((AGENTS,), jnp.float32)
    for physics_ticks in (1, 2, 5):
        cfg = _cfg(physics_ticks)
        state, metrics = run_steps(init_state, genomes, chem, brain, cfg, 0, rate_start_tick=3)
        _assert_same_tree(state, init_state, f"k={physics_ticks} n_steps=0 state")
        for key, value in metrics.items():
            assert value.shape[0] == 0, f"k={physics_ticks} n_steps=0: metrics[{key}] shape {value.shape}"


# Default (mails 369, 372): only [2-2-0] and [2-1-3] (rate_start=3); other 10 cases measured 4.9-28.3 s cold.
_MATRIX_PARAMS = [
    pytest.param(k, n, r, marks=pytest.mark.slow) if (k, n, r) not in {(2, 2, 0), (2, 1, 3)} else (k, n, r)
    for k in (1, 2, 3)
    for n in (1, 2)
    for r in (0, 3)
]


@pytest.mark.parametrize(("physics_ticks", "n_steps", "rate_start"), _MATRIX_PARAMS)
def test_run_steps_bit_exact_small_matrix(
    chem, brain, init_state, reference_fn, physics_ticks, n_steps, rate_start
) -> None:
    """Static `run_steps` bit-exact vs runtime-cond reference. Default params: [2-2-0] and [2-1-3].

    One static compile per case, reference shared per k (module fixture), checked at every
    prefix. Each default param is the fast sibling of the slow params of this test.
    """
    cfg = _cfg(physics_ticks)
    genomes = jnp.zeros((AGENTS,), jnp.float32)
    _assert_static_matches_reference(chem, brain, cfg, init_state, genomes, reference_fn, n_steps, rate_start)


@pytest.mark.parametrize("n_steps", [1, pytest.param(2, marks=pytest.mark.slow)])
def test_run_steps_traced_n_steps_bit_exact_small(chem, brain, init_state, n_steps) -> None:
    """Traced-count `run_steps` (`_run_steps_static_traced`) at k=1 matches the fori reference.

    Default param n_steps=1; n_steps=2 slow (46.1 s / 2 compiles cold for the pair).
    Fast sibling: the n_steps=1 param of this test.
    """
    cfg = _cfg(1)
    genomes = jnp.zeros((AGENTS,), jnp.float32)
    new_fn = jax.jit(lambda s, g, n: run_steps(s, g, chem, brain, cfg, n, rate_start_tick=0))
    ref_fn = jax.jit(lambda s, g, n: _reference_traced_steps(s, g, chem, brain, cfg, n, 0))
    traced_n = jnp.asarray(n_steps, jnp.int32)
    _assert_same_tree(new_fn(init_state, genomes, traced_n), ref_fn(init_state, genomes, traced_n), f"n={n_steps}")


def _demo_cells(chem: Chemistry):
    """Return 4-cube cells with a few placed materials, for physics-level schedule tests."""
    cells = initial_cells(SMALL_GRID, chem)
    material = np.array(cells.material)
    placed = "1,1,1=wood 1,2,1=wood 2,2,1=wood 1,1,2=sand 1,2,2=sand 2,1,3=water"
    placed += " 2,2,3=water 3,3,3=rock 0,3,2=plant 3,1,3=oil 2,3,0=fire"
    for item in placed.split():
        coord_text, name = item.split("=")
        material[tuple(int(v) for v in coord_text.split(","))] = chem.names.index(name)
    temp = chem.start_temp[jnp.asarray(material, jnp.uint8)].astype(jnp.bfloat16)
    return cells.replace(material=jnp.asarray(material, jnp.uint8), temp=temp)


def _reference_run_ticks(cells, chem, key, start_tick, n_ticks, passes, rates, traced_count: bool):
    """Reference ticks: a scan (or fori when `traced_count`) calling `run_tick` with a traced schedule."""
    start = jnp.asarray(start_tick, jnp.int32)

    def tick(carry, offset):
        return run_tick(carry, chem, key, start + offset, passes, rates, rate_tick=start + offset)

    if traced_count:
        return jax.lax.fori_loop(
            jnp.zeros((), jnp.int32), jnp.asarray(n_ticks, jnp.int32), lambda i, c: tick(c, i), cells
        )
    out, _ = jax.lax.scan(lambda c, o: (tick(c, o), None), cells, jnp.arange(n_ticks, dtype=jnp.int32), unroll=1)
    return out


@pytest.mark.slow
def test_run_ticks_static_one_tick_bit_exact(chem) -> None:
    """Static `run_ticks` at n_ticks=1 matches the runtime-cond reference. Slow: 10.4 s / 2 compiles cold.

    Fast siblings: `test_run_steps_bit_exact_small_matrix[2-2-0]` and the n_ticks=1 trace below.
    """
    cells = _demo_cells(chem)
    key = jax.random.PRNGKey(11)
    new_fn = jax.jit(lambda c, k: run_ticks(c, chem, k, 0, 1, rates=DEFAULT_PASS_RATES, rate_tick=0))
    ref_fn = jax.jit(lambda c, k: _reference_run_ticks(c, chem, k, 0, 1, DEFAULT_PASSES, DEFAULT_PASS_RATES, False))
    _assert_same_tree(new_fn(cells, key), ref_fn(cells, key), "static run_ticks n_ticks=1")


@pytest.mark.parametrize("n_ticks", [1, pytest.param(19, marks=pytest.mark.slow)])
def test_run_ticks_static_schedule_has_zero_runtime_conds(chem, n_ticks) -> None:
    """Static `run_ticks` traces with zero conds (n_ticks=1 default, 0.1 s; 19 slow, 1.7 s cold)."""
    cells = _demo_cells(chem)
    key = jax.random.PRNGKey(11)
    traced = jax.make_jaxpr(lambda c, k, n=n_ticks: run_ticks(c, chem, k, 0, n, rates=DEFAULT_PASS_RATES, rate_tick=0))(
        cells, key
    )
    counts = _count_primitives(traced.jaxpr, {})
    conds = counts.get("cond", 0)
    assert conds == 0, f"static run_ticks n_ticks={n_ticks}: {conds} cond primitives in jaxpr"


@pytest.mark.slow
def test_run_ticks_sandbox_traced_bit_exact(chem) -> None:
    """Sandbox pattern (traced start, 3 passes, 1 tick) matches the scan reference. Slow: 8.1 s / 2 compiles.

    Fast sibling: `test_run_steps_bit_exact_small_matrix[2-2-0]`.
    """
    cells = _demo_cells(chem)
    key = jax.random.PRNGKey(11)
    sub_passes, sub_rates = DEFAULT_PASSES[:3], DEFAULT_PASS_RATES[:3]
    sandbox_new = jax.jit(lambda c, k, t: run_ticks(c, chem, k, t, 1, passes=sub_passes, rates=sub_rates))
    sandbox_ref = jax.jit(lambda c, k, t: _reference_run_ticks(c, chem, k, t, 1, sub_passes, sub_rates, False))
    start = jnp.asarray(3, jnp.int32)
    _assert_same_tree(sandbox_new(cells, key, start), sandbox_ref(cells, key, start), "sandbox traced start")


@pytest.mark.parametrize("n_ticks", [1, pytest.param(2, marks=pytest.mark.slow)])
def test_run_ticks_traced_fori_bit_exact(chem, n_ticks) -> None:
    """Traced count/start `run_ticks` (`_run_ticks_fori`, 3 passes) matches the fori reference.

    Default param n_ticks=1; n_ticks=2 slow (21.4 s / 2 compiles cold for the pair).
    Fast sibling: the n_ticks=1 param of this test.
    """
    cells = _demo_cells(chem)
    key = jax.random.PRNGKey(11)
    sub_passes, sub_rates = DEFAULT_PASSES[:3], DEFAULT_PASS_RATES[:3]
    traced_new = jax.jit(
        lambda c, k, t, m: run_ticks(c, chem, k, t, m, passes=sub_passes, rates=sub_rates, rate_tick=t)
    )
    traced_ref = jax.jit(lambda c, k, t, m: _reference_run_ticks(c, chem, k, t, m, sub_passes, sub_rates, True))
    count = jnp.asarray(n_ticks, jnp.int32)
    start = jnp.asarray(2, jnp.int32)
    _assert_same_tree(traced_new(cells, key, start, count), traced_ref(cells, key, start, count), "traced ticks")


@pytest.mark.slow
def test_run_steps_bit_exact_full_matrix_slow(chem, brain, init_state, reference_fn) -> None:
    """Full static matrix: k 1..8, rate_start {0, 3}, n_steps {1, 2, 3, 5, 8, 9}. Fast sibling: `[2-2-0]`."""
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
def test_run_steps_traced_n_steps_bit_exact_slow(chem, brain, init_state) -> None:
    """Traced-count execution at k=4, n_steps {1, 2, 5, 9}. Fast siblings: `[2-2-0]`, traced k=1 n=1 param."""
    cfg = _cfg(4)
    genomes = jnp.zeros((AGENTS,), jnp.float32)
    new_fn = jax.jit(lambda s, g, n: run_steps(s, g, chem, brain, cfg, n, rate_start_tick=0))
    ref_fn = jax.jit(lambda s, g, n: _reference_traced_steps(s, g, chem, brain, cfg, n, 0))
    for n_steps in (1, 2, 5, 9):
        traced_n = jnp.asarray(n_steps, jnp.int32)
        _assert_same_tree(new_fn(init_state, genomes, traced_n), ref_fn(init_state, genomes, traced_n), f"n={n_steps}")


@pytest.mark.slow
def test_run_ticks_bit_exact_full_slow(chem) -> None:
    """Static `run_ticks` sweep n_ticks {1, 4, 8, 12, 19}. Fast sibling: zero-cond trace at n_ticks=1."""
    cells = _demo_cells(chem)
    key = jax.random.PRNGKey(11)
    for n_ticks in (1, 4, 8, 12, 19):
        new_fn = jax.jit(lambda c, k, n=n_ticks: run_ticks(c, chem, k, 0, n, rates=DEFAULT_PASS_RATES, rate_tick=0))
        ref_fn = jax.jit(
            lambda c, k, n=n_ticks: _reference_run_ticks(c, chem, k, 0, n, DEFAULT_PASSES, DEFAULT_PASS_RATES, False)
        )
        _assert_same_tree(new_fn(cells, key), ref_fn(cells, key), f"static run_ticks n_ticks={n_ticks}")
        traced = jax.make_jaxpr(
            lambda c, k, n=n_ticks: run_ticks(c, chem, k, 0, n, rates=DEFAULT_PASS_RATES, rate_tick=0)
        )(cells, key)
        conds = _count_primitives(traced.jaxpr, {}).get("cond", 0)
        assert conds == 0, f"static run_ticks n_ticks={n_ticks}: {conds} cond primitives in jaxpr"
        jax.clear_caches()


@pytest.mark.slow
def test_run_ticks_traced_patterns_full_slow(chem) -> None:
    """Full-passes traced patterns (sandbox 12 ticks, fori 7 ticks). Fast sibling: n_ticks=1 zero-cond trace."""
    cells = _demo_cells(chem)
    key = jax.random.PRNGKey(11)
    sandbox_new = jax.jit(lambda c, k, t: run_ticks(c, chem, k, t, 12, passes=DEFAULT_PASSES, rates=DEFAULT_PASS_RATES))
    sandbox_ref = jax.jit(
        lambda c, k, t: _reference_run_ticks(c, chem, k, t, 12, DEFAULT_PASSES, DEFAULT_PASS_RATES, False)
    )
    start = jnp.asarray(3, jnp.int32)
    _assert_same_tree(sandbox_new(cells, key, start), sandbox_ref(cells, key, start), "sandbox traced start")
    traced_new = jax.jit(lambda c, k, t, m: run_ticks(c, chem, k, t, m, rates=DEFAULT_PASS_RATES, rate_tick=t))
    traced_ref = jax.jit(
        lambda c, k, t, m: _reference_run_ticks(c, chem, k, t, m, DEFAULT_PASSES, DEFAULT_PASS_RATES, True)
    )
    start2, count = jnp.asarray(2, jnp.int32), jnp.asarray(7, jnp.int32)
    _assert_same_tree(traced_new(cells, key, start2, count), traced_ref(cells, key, start2, count), "traced ticks")
