"""Contract tests for the static rate schedule (brief 276, sections 1.1 and 3.1).

Static `run_steps` and `run_ticks` must trace with zero runtime `cond`s in the main loop and match a
runtime-cond reference bit for bit. Default tier (brief 372 section 3D, mails 369/372; round 4 mail
386 items 4+8, mail 389): smallest-S cases at k=4 (S=2) — traced n=1 and n=3 (one block plus tail,
same compiled fns), matrix [4-2-3], canonical-grid one-step, tail-cond trace at n=2 — zero-cond
traces at k in (2, 4), zero-step edges, `run_ticks` trace at n=1, 3-pass `run_ticks` n=2 and fori
n=1 (already minimum; round3 rows 6.7-7.2 s cold, 1.2 s warm). k=1 (S=8) stays slow, each case
naming its fast sibling. Flags (amendment 7): jit-vs-jit in one process under one flag set (test-only
XLA -O0 default runs; default optimization under `--runslow`). No hard-coded float constants here.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.brains.io import BrainAction
from evolutionary_neural_networks.matter.cells import Config, initial_cells
from evolutionary_neural_networks.matter.step import DEFAULT_PASS_RATES, DEFAULT_PASSES, run_tick, run_ticks
from evolutionary_neural_networks.matter.world import WorldConfig, init_world, run_steps, step_world

pytestmark = pytest.mark.xdist_group("world")

SMALL_GRID = Config(4, 4, 4)
AGENTS = 2
# Mirrors CANONICAL_WORLD_CFG in tests/python/conftest.py (8x8x8, 2 agents, 1 tick, pass rates on).
CANONICAL_CFG = WorldConfig(grid=Config(8, 8, 8), max_agents=2, physics_ticks=1, use_pass_rates=True)
# Round-4 smallest-S canonical-grid cfg: same grid, brain and rates as canonical, k=4 (S=2).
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
    first_leaves, second_leaves = jax.tree.leaves(first), jax.tree.leaves(second)
    assert len(first_leaves) == len(second_leaves), f"{label}: leaf count differs"
    for index, (leaf_first, leaf_second) in enumerate(zip(first_leaves, second_leaves, strict=True)):
        first_raw, second_raw = _raw(leaf_first), _raw(leaf_second)
        msg = f"{label}: leaf {index} shape {first_raw.shape} != {second_raw.shape}"
        assert first_raw.shape == second_raw.shape, msg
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
def reference_fn(chem, brain: _StubBrain):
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
    chem, brain, cfg, state, genomes, reference_fn, n_steps: int, rate_start: int
) -> None:
    """Assert one static-count rollout matches the reference at every prefix step, bit for bit."""
    label = f"k={cfg.physics_ticks} rate_start_tick={rate_start} n_steps={n_steps}"
    fn = jax.jit(lambda s, g: run_steps(s, g, chem, brain, cfg, n_steps, rate_start_tick=rate_start))
    static_state, static_metrics = fn(state, genomes)
    ref_fn = reference_fn(cfg)
    for j in range(n_steps):
        args = (state, genomes, jnp.asarray(j + 1, jnp.int32), jnp.asarray(rate_start, jnp.int32))
        ref_state, ref_metrics = ref_fn(*args)
        sliced = {key: value[j] for key, value in static_metrics.items()}
        _assert_same_tree(sliced, ref_metrics, f"{label} metrics[{j}]")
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


# Default zero-cond traces (2,2), (4,2) only; slow: k=1 n=2, all k at n=4,5 (former param + full sweep merged).
_ZERO_COND_PARAMS = [(2, 2), (4, 2)] + [
    pytest.param(k, n, marks=pytest.mark.slow) for k in range(1, 9) for n in ((2,) if k == 1 else (4, 5))
]


@pytest.mark.parametrize(("physics_ticks", "n_steps"), _ZERO_COND_PARAMS)
def test_run_steps_static_schedule_has_zero_runtime_conds(chem, brain, init_state, physics_ticks, n_steps) -> None:
    """Static `run_steps` zero conds (no compile): default (2,2), (4,2); slow k=1 n=2 and all k at n=4,5."""
    cfg = _cfg(physics_ticks)
    genomes = jnp.zeros((AGENTS,), jnp.float32)
    fn = lambda s, g: run_steps(s, g, chem, brain, cfg, n_steps, rate_start_tick=0)  # noqa: E731
    counts = _count_primitives(jax.make_jaxpr(fn)(init_state, genomes).jaxpr, {})
    conds = counts.get("cond", 0)
    assert conds == 0, f"k={physics_ticks} n_steps={n_steps}: {conds} conds (counts: {dict(sorted(counts.items()))})"


# Default k=4 (S=2) only, traced n=2 (round3 warm rows: k=1 4.4 s, k=2 3.7 s, k=4 2.8 s); other k slow at n=3.
_TAIL_PARAMS = [4] + [pytest.param(k, marks=pytest.mark.slow) for k in (1, 2, 3, 5, 6, 7, 8)]


@pytest.mark.parametrize("physics_ticks", _TAIL_PARAMS)
def test_run_steps_traced_schedule_conds_only_in_tail(chem, brain, init_state, physics_ticks) -> None:
    """Traced `run_steps`: conds only in tail vs reference body (default k=4 S=2; others slow)."""
    cfg = _cfg(physics_ticks)
    genomes = jnp.zeros((AGENTS,), jnp.float32)
    args = (init_state, genomes, jnp.asarray(2 if physics_ticks == 4 else 3, jnp.int32))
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


# Default param is [4-2-3] only (k=4, n=2=S one whole scan block, rate_start=3; mail 389); others slow.
_MATRIX_PARAMS = [
    pytest.param(k, n, r, marks=pytest.mark.slow) if (k, n, r) != (4, 2, 3) else (k, n, r)
    for k in (1, 2, 3, 4)
    for n in (1, 2)
    for r in (0, 3)
]


@pytest.mark.parametrize(("physics_ticks", "n_steps", "rate_start"), _MATRIX_PARAMS)
def test_run_steps_bit_exact_small_matrix(
    chem, brain, init_state, reference_fn, physics_ticks, n_steps, rate_start
) -> None:
    """Static `run_steps` bit-exact vs reference; default [4-2-3] only (n=2=S, one whole scan block).
    [4-1-3], [2-1-3] and [4-2-0] are slow here and in the full slow matrix; canonical/3-pass tests
    below add default coverage. Round3 row [2-1-3] 12.4 s at k=2 S=4.
    """
    cfg = _cfg(physics_ticks)
    genomes = jnp.zeros((AGENTS,), jnp.float32)
    _assert_static_matches_reference(chem, brain, cfg, init_state, genomes, reference_fn, n_steps, rate_start)


def _assert_canonical_one_step(chem, brain, cfg, ref_fn, label: str) -> None:
    """Assert static `run_steps` n=1 rate 0 matches jitted `step_world` for one canonical-grid cfg."""
    state = init_world(cfg, chem, brain, jax.random.PRNGKey(0))
    genomes = jnp.zeros((2, 13), jnp.float32)
    static_fn = jax.jit(lambda s, g: run_steps(s, g, chem, brain, cfg, 1, rate_start_tick=0))
    static_state, static_metrics = static_fn(state, genomes)
    ref_state, ref_metrics = ref_fn(state, genomes)
    _assert_same_tree(static_state, ref_state, f"{label} state")
    _assert_same_tree({key: value[0] for key, value in static_metrics.items()}, ref_metrics, f"{label} metrics")


def test_run_steps_canonical_grid_k4_one_step_matches_step_world(chem, canonical_logit_brain) -> None:
    """Bit-exact (372 3D case a, round4): canonical grid and logit brain at k=4 (S=2), n=1, rate 0."""
    ref_fn = jax.jit(lambda s, g: step_world(s, g, chem, canonical_logit_brain, CANONICAL_K4_CFG))
    _assert_canonical_one_step(chem, canonical_logit_brain, CANONICAL_K4_CFG, ref_fn, "canonical k=4 n=1")


@pytest.mark.slow
def test_run_steps_canonical_one_step_matches_step_world(chem, canonical_logit_brain, canonical_step_logit) -> None:
    """Canonical k=1 (S=8) one-step vs `canonical_step_logit` (slow; 10.7 s). Fast sibling: k=4 test above."""
    _assert_canonical_one_step(chem, canonical_logit_brain, CANONICAL_CFG, canonical_step_logit, "canonical n=1")


@pytest.mark.parametrize("n_steps", [1, pytest.param(2, marks=pytest.mark.slow)])
def test_run_steps_traced_n_steps_bit_exact_small(chem, brain, init_state, n_steps) -> None:
    """Traced-count `run_steps` k=4 (S=2) vs fori reference. Default n=1, plus n=3 reusing the same
    compiled fns (one block plus tail, so `super_body` runs; no extra compile, mail 389). n=2 and
    k=1 are in the slow traced test below (36.0 s at k=1 S=8).
    """
    cfg = _cfg(4)
    genomes = jnp.zeros((AGENTS,), jnp.float32)
    new_fn = jax.jit(lambda s, g, n: run_steps(s, g, chem, brain, cfg, n, rate_start_tick=0))
    ref_fn = jax.jit(lambda s, g, n: _reference_traced_steps(s, g, chem, brain, cfg, n, 0))
    for count in (n_steps, 3) if n_steps == 1 else (n_steps,):
        traced_n = jnp.asarray(count, jnp.int32)
        _assert_same_tree(new_fn(init_state, genomes, traced_n), ref_fn(init_state, genomes, traced_n), f"n={count}")


def _demo_cells(chem):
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
        zero = jnp.zeros((), jnp.int32)
        return jax.lax.fori_loop(zero, jnp.asarray(n_ticks, jnp.int32), lambda i, c: tick(c, i), cells)
    out, _ = jax.lax.scan(lambda c, o: (tick(c, o), None), cells, jnp.arange(n_ticks, dtype=jnp.int32), unroll=1)
    return out


def test_run_ticks_static_three_pass_two_ticks_bit_exact(chem) -> None:
    """Bit-exact (372 3D case b): static 3-pass `run_ticks` n=2 vs scan reference (6.7 s cold, 1.2 s warm)."""
    cells, key = _demo_cells(chem), jax.random.PRNGKey(11)
    sub_passes, sub_rates = DEFAULT_PASSES[:3], DEFAULT_PASS_RATES[:3]
    new_fn = jax.jit(lambda c, k: run_ticks(c, chem, k, 0, 2, passes=sub_passes, rates=sub_rates, rate_tick=0))
    ref_fn = jax.jit(lambda c, k: _reference_run_ticks(c, chem, k, 0, 2, sub_passes, sub_rates, False))
    _assert_same_tree(new_fn(cells, key), ref_fn(cells, key), "3-pass static run_ticks n_ticks=2")


@pytest.mark.slow
def test_run_ticks_static_one_tick_bit_exact(chem) -> None:
    """Static 8-pass `run_ticks` n=1 vs reference (slow, restored mail 389). Fast sibling: 3-pass test."""
    cells, key = _demo_cells(chem), jax.random.PRNGKey(11)
    new_fn = jax.jit(lambda c, k: run_ticks(c, chem, k, 0, 1, rates=DEFAULT_PASS_RATES, rate_tick=0))
    ref_fn = jax.jit(lambda c, k: _reference_run_ticks(c, chem, k, 0, 1, DEFAULT_PASSES, DEFAULT_PASS_RATES, False))
    _assert_same_tree(new_fn(cells, key), ref_fn(cells, key), "static run_ticks n_ticks=1")


@pytest.mark.parametrize("n_ticks", [1, pytest.param(19, marks=pytest.mark.slow)])
def test_run_ticks_static_schedule_has_zero_runtime_conds(chem, n_ticks) -> None:
    """Static `run_ticks` traces with zero conds (n_ticks=1 default, 19 slow)."""
    cells, key = _demo_cells(chem), jax.random.PRNGKey(11)

    def fn(c, k, n=n_ticks):
        return run_ticks(c, chem, k, 0, n, rates=DEFAULT_PASS_RATES, rate_tick=0)

    traced = jax.make_jaxpr(fn)(cells, key)
    conds = _count_primitives(traced.jaxpr, {}).get("cond", 0)
    assert conds == 0, f"static run_ticks n_ticks={n_ticks}: {conds} cond primitives in jaxpr"


@pytest.mark.slow
def test_run_ticks_sandbox_traced_bit_exact(chem) -> None:
    """Sandbox traced start, 3 passes, 1 tick vs scan reference (slow). Fast sibling: 3-pass test."""
    cells, key = _demo_cells(chem), jax.random.PRNGKey(11)
    sub_passes, sub_rates = DEFAULT_PASSES[:3], DEFAULT_PASS_RATES[:3]
    sandbox_new = jax.jit(lambda c, k, t: run_ticks(c, chem, k, t, 1, passes=sub_passes, rates=sub_rates))
    sandbox_ref = jax.jit(lambda c, k, t: _reference_run_ticks(c, chem, k, t, 1, sub_passes, sub_rates, False))
    start = jnp.asarray(3, jnp.int32)
    _assert_same_tree(sandbox_new(cells, key, start), sandbox_ref(cells, key, start), "sandbox traced")


@pytest.mark.parametrize("n_ticks", [1, pytest.param(2, marks=pytest.mark.slow)])
def test_run_ticks_traced_fori_bit_exact(chem, n_ticks) -> None:
    """Traced 3-pass `run_ticks` vs fori reference. Default n=1 (round3 row 7.2 s cold, 1.2 s warm); n=2 slow."""
    cells, key = _demo_cells(chem), jax.random.PRNGKey(11)
    sub_passes, sub_rates = DEFAULT_PASSES[:3], DEFAULT_PASS_RATES[:3]
    new_fn = jax.jit(lambda c, k, t, m: run_ticks(c, chem, k, t, m, passes=sub_passes, rates=sub_rates, rate_tick=t))
    ref_fn = jax.jit(lambda c, k, t, m: _reference_run_ticks(c, chem, k, t, m, sub_passes, sub_rates, True))
    count, start = jnp.asarray(n_ticks, jnp.int32), jnp.asarray(2, jnp.int32)
    _assert_same_tree(new_fn(cells, key, start, count), ref_fn(cells, key, start, count), "traced ticks")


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
def test_run_steps_traced_n_steps_bit_exact_slow(chem, brain, init_state) -> None:
    """Traced-count k=1 (S=8) n{1,2} and k=4 n{1,2,5,9} (slow). Fast sibling: traced k=4 n=1 param above."""
    genomes = jnp.zeros((AGENTS,), jnp.float32)
    for physics_ticks, counts in ((1, (1, 2)), (4, (1, 2, 5, 9))):
        cfg = _cfg(physics_ticks)
        new_fn = jax.jit(lambda s, g, n, cfg=cfg: run_steps(s, g, chem, brain, cfg, n, rate_start_tick=0))
        ref_fn = jax.jit(lambda s, g, n, cfg=cfg: _reference_traced_steps(s, g, chem, brain, cfg, n, 0))
        for n_steps in counts:
            traced_n = jnp.asarray(n_steps, jnp.int32)
            label = f"k={physics_ticks} n={n_steps}"
            _assert_same_tree(new_fn(init_state, genomes, traced_n), ref_fn(init_state, genomes, traced_n), label)
        jax.clear_caches()


@pytest.mark.slow
def test_run_ticks_bit_exact_full_slow(chem) -> None:
    """Static 8-pass `run_ticks` n {1,4,8,12,19} + traces (slow). Fast siblings: 3-pass test, n=1 trace."""
    cells, key = _demo_cells(chem), jax.random.PRNGKey(11)
    passes, rates = DEFAULT_PASSES, DEFAULT_PASS_RATES
    for n_ticks in (1, 4, 8, 12, 19):
        new_fn = jax.jit(lambda c, k, n=n_ticks: run_ticks(c, chem, k, 0, n, rates=rates, rate_tick=0))
        ref_fn = jax.jit(lambda c, k, n=n_ticks: _reference_run_ticks(c, chem, k, 0, n, passes, rates, False))
        _assert_same_tree(new_fn(cells, key), ref_fn(cells, key), f"static run_ticks n_ticks={n_ticks}")

        def fn(c, k, n=n_ticks):
            return run_ticks(c, chem, k, 0, n, rates=rates, rate_tick=0)

        traced = jax.make_jaxpr(fn)(cells, key)
        conds = _count_primitives(traced.jaxpr, {}).get("cond", 0)
        assert conds == 0, f"static run_ticks n_ticks={n_ticks}: {conds} cond primitives in jaxpr"
        jax.clear_caches()


@pytest.mark.slow
def test_run_ticks_traced_patterns_full_slow(chem) -> None:
    """Traced patterns: 12-tick sandbox + 7-tick fori (slow). Fast siblings: fori n=1 param, 3-pass test."""
    cells, key = _demo_cells(chem), jax.random.PRNGKey(11)
    passes, rates = DEFAULT_PASSES, DEFAULT_PASS_RATES
    sandbox_new = jax.jit(lambda c, k, t: run_ticks(c, chem, k, t, 12, passes=passes, rates=rates))
    sandbox_ref = jax.jit(lambda c, k, t: _reference_run_ticks(c, chem, k, t, 12, passes, rates, False))
    start = jnp.asarray(3, jnp.int32)
    _assert_same_tree(sandbox_new(cells, key, start), sandbox_ref(cells, key, start), "sandbox traced start")
    traced_new = jax.jit(lambda c, k, t, m: run_ticks(c, chem, k, t, m, rates=rates, rate_tick=t))
    traced_ref = jax.jit(lambda c, k, t, m: _reference_run_ticks(c, chem, k, t, m, passes, rates, True))
    start2, count = jnp.asarray(2, jnp.int32), jnp.asarray(7, jnp.int32)
    _assert_same_tree(traced_new(cells, key, start2, count), traced_ref(cells, key, start2, count), "traced ticks")
