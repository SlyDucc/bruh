"""Contract tests for the static rate schedule (brief 276, sections 1.1 and 3.1).

`run_steps` with a Python-int `rate_start_tick` and `run_ticks` with a
static start must trace with zero runtime `cond` primitives and must
match a runtime-cond reference loop (traced schedule passed to
`step_world` / `run_tick`) bit for bit on every `Cells` field, every
`Bodies` field, and every metric. The matrix covers `k` in 1..8 (all
super-step periods), even and odd step counts including 0, counts
below and above the super-step, non-zero rate starts, a traced step
count, static and traced `run_ticks`, and the sandbox calling pattern
(traced start tick, no `rate_tick`).

The fast tests use a stub brain: the schedule under test lives in the
physics passes and the step staging, not in brain math, and a stub
keeps the many-rollout matrix inside a feasible CPU compile budget
(one mega-jit per `k`, all combos compared in-graph). The slow GPU
tests at the end use the real `GrowingBrain` at Gate-5 size.
"""

import statistics
import time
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
GRID = Config(8, 8, 8)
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


@pytest.fixture(scope="module")
def init_state(chem: Chemistry, brain: _StubBrain) -> WorldState:
    """Return one starting world state with two agents on the 8 cube grid."""
    cfg = WorldConfig(grid=GRID, max_agents=AGENTS, physics_ticks=4)
    return init_world(cfg, chem, brain, jax.random.PRNGKey(0))


def _cfg(physics_ticks: int) -> WorldConfig:
    """Return the 8 cube world config with `physics_ticks` ticks per step."""
    return WorldConfig(grid=GRID, max_agents=AGENTS, physics_ticks=physics_ticks)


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


def _leaf_mismatch(first, second):
    """Return a traced count of unequal raw bits between two leaves (shapes must match)."""
    if jnp.asarray(first).dtype == jnp.bfloat16:
        first = first.view(jnp.uint16)
        second = second.view(jnp.uint16)
    elif jnp.asarray(first).dtype == jnp.float32:
        first = first.view(jnp.uint32)
        second = second.view(jnp.uint32)
    return jnp.sum(first != second)


def _pair_mismatch(first, second):
    """Return a traced mismatch count between two (state, metrics) pairs, shapes included."""
    total = jnp.zeros((), jnp.int32)
    for leaf_first, leaf_second in zip(jax.tree.leaves(first), jax.tree.leaves(second), strict=True):
        if leaf_first.shape != leaf_second.shape:
            total = total + 1
            continue
        total = total + _leaf_mismatch(leaf_first, leaf_second)
    return total


def _reference_static_steps(state, genomes, chem, brain, cfg, n_steps: int, rate_start_tick: int):
    """Reference rollout: a plain scan calling `step_world` with a traced schedule (runtime conds)."""
    rate_start = jnp.asarray(rate_start_tick, jnp.int32)

    def body(carry, offset):
        sched = rate_start + offset * jnp.asarray(cfg.physics_ticks, jnp.int32)
        next_state, metrics = step_world(carry, genomes, chem, brain, cfg, rate_tick=sched)
        return next_state, metrics

    return jax.lax.scan(body, state, jnp.arange(n_steps, dtype=jnp.int32), unroll=1)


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


def test_run_steps_static_schedule_has_zero_runtime_conds(chem, brain, init_state) -> None:
    """Static `run_steps` traces with zero conds for every k in 1..8 at n_steps 4 and 5."""
    genomes = jnp.zeros((AGENTS,), jnp.float32)
    for physics_ticks in range(1, 9):
        cfg = _cfg(physics_ticks)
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


def test_run_steps_bit_exact_even_odd_and_all_k(chem, brain, init_state) -> None:
    """Static `run_steps` is bit-exact vs the runtime-cond reference across k, n_steps, rate starts.

    One mega-jit per k runs every (rate_start_tick, n_steps) pair for the
    new static path and the reference scan from the same initial state
    and compares every leaf in-graph, so the matrix costs one compile
    per k instead of one per combination. n_steps=0 is included: both
    paths must return the initial state with zero-length stacked metrics.
    """
    genomes = jnp.zeros((AGENTS,), jnp.float32)
    labels = []
    for physics_ticks in range(1, 9):
        cfg = _cfg(physics_ticks)

        def mega(state, genome, cfg=cfg):
            mismatches = []
            for rate_start in (0, 3):
                for n_steps in (0, 1, 2, 3, 5, 8, 9):
                    new_pair = run_steps(state, genome, chem, brain, cfg, n_steps, rate_start_tick=rate_start)
                    ref_pair = _reference_static_steps(state, genome, chem, brain, cfg, n_steps, rate_start)
                    mismatches.append(_pair_mismatch(new_pair, ref_pair))
            return jnp.stack(mismatches)

        result = jax.jit(mega)(init_state, genomes)
        combo_labels = [
            f"k={physics_ticks} rate_start_tick={rate_start} n_steps={n_steps}"
            for rate_start in (0, 3)
            for n_steps in (0, 1, 2, 3, 5, 8, 9)
        ]
        for label, count in zip(combo_labels, np.asarray(result).tolist(), strict=True):
            if count != 0:
                labels.append(f"{label}: {count} mismatched leaves/bits")
    assert not labels, "static run_steps diverged from runtime-cond reference:\n" + "\n".join(labels)


def test_run_steps_traced_n_steps_bit_exact(chem, brain, init_state) -> None:
    """Traced `n_steps` (fori path) matches the reference bit for bit and traces with zero conds."""
    cfg = _cfg(4)
    genomes = jnp.zeros((AGENTS,), jnp.float32)
    traced = jax.make_jaxpr(lambda s, g, n: run_steps(s, g, chem, brain, cfg, n, rate_start_tick=0))(
        init_state, genomes, jnp.asarray(3, jnp.int32)
    )
    counts = _count_primitives(traced.jaxpr, {})
    conds = counts.get("cond", 0)
    assert conds == 0, f"traced-n run_steps jaxpr has {conds} cond primitives (counts: {dict(sorted(counts.items()))})"

    new_fn = jax.jit(lambda s, g, n: run_steps(s, g, chem, brain, cfg, n, rate_start_tick=0))
    ref_fn = jax.jit(lambda s, g, n: _reference_traced_steps(s, g, chem, brain, cfg, n, 0))
    for n_steps in (1, 2, 5, 9):
        traced_n = jnp.asarray(n_steps, jnp.int32)
        new_pair = new_fn(init_state, genomes, traced_n)
        ref_pair = ref_fn(init_state, genomes, traced_n)
        _assert_same_tree(new_pair, ref_pair, f"traced n_steps={n_steps}")


def _demo_cells(chem: Chemistry):
    """Return 8-cube cells with a few placed materials, for physics-level schedule tests."""
    cells = initial_cells(GRID, chem)
    material = np.array(cells.material)
    placements = {
        (3, 1, 3): "wood",
        (3, 2, 3): "wood",
        (4, 2, 3): "wood",
        (2, 1, 5): "sand",
        (2, 2, 5): "sand",
        (5, 1, 2): "water",
        (5, 2, 2): "water",
        (6, 3, 5): "rock",
        (1, 4, 6): "plant",
        (6, 1, 6): "oil",
        (4, 4, 1): "fire",
    }
    for coord, name in placements.items():
        material[coord] = chem.names.index(name)
    temp = chem.start_temp[jnp.asarray(material, jnp.uint8)].astype(jnp.bfloat16)
    return cells.replace(material=jnp.asarray(material, jnp.uint8), temp=temp)


def _reference_run_ticks_scan(cells, chem, key, start_tick, n_ticks, rates):
    """Reference ticks: a scan calling `run_tick` with a traced schedule (runtime conds)."""
    start = jnp.asarray(start_tick, jnp.int32)

    def body(carry, offset):
        sched = start + offset
        return run_tick(carry, chem, key, start + offset, rates=rates, rate_tick=sched), None

    out, _ = jax.lax.scan(body, cells, jnp.arange(n_ticks, dtype=jnp.int32), unroll=1)
    return out


def _reference_run_ticks_fori(cells, chem, key, start_tick, n_ticks, rates):
    """Reference traced ticks: a fori loop calling `run_tick` with a traced schedule."""
    start = jnp.asarray(start_tick, jnp.int32)

    def body(index, carry):
        return run_tick(carry, chem, key, start + index, rates=rates, rate_tick=start + index)

    return jax.lax.fori_loop(jnp.zeros((), jnp.int32), jnp.asarray(n_ticks, jnp.int32), body, cells)


def test_run_ticks_static_and_sandbox_traced_bit_exact(chem) -> None:
    """`run_ticks` is bit-exact for static and traced starts, with zero conds in the static jaxpr."""
    cells = _demo_cells(chem)
    key = jax.random.PRNGKey(11)

    def mega(c, k):
        mismatches = []
        for n_ticks in (1, 4, 8, 12, 19):
            new_cells = run_ticks(c, chem, k, 0, n_ticks, rates=DEFAULT_PASS_RATES, rate_tick=0)
            ref_cells = _reference_run_ticks_scan(c, chem, k, 0, n_ticks, DEFAULT_PASS_RATES)
            mismatches.append(_pair_mismatch(new_cells, ref_cells))
        return jnp.stack(mismatches)

    result = jax.jit(mega)(cells, key)
    for n_ticks, count in zip((1, 4, 8, 12, 19), np.asarray(result).tolist(), strict=True):
        assert count == 0, f"static run_ticks n_ticks={n_ticks}: {count} mismatched leaves/bits vs reference"
    for n_ticks in (1, 4, 8, 12, 19):
        traced = jax.make_jaxpr(
            lambda c, k, n=n_ticks: run_ticks(c, chem, k, 0, n, rates=DEFAULT_PASS_RATES, rate_tick=0)
        )(cells, key)
        counts = _count_primitives(traced.jaxpr, {})
        conds = counts.get("cond", 0)
        assert conds == 0, f"static run_ticks n_ticks={n_ticks}: {conds} cond primitives in jaxpr"

    # Sandbox pattern (viewer/sandbox_sim.py): traced start tick, traced
    # or static count, rates given, no rate_tick.
    sandbox_new = jax.jit(lambda c, k, t: run_ticks(c, chem, k, t, 12, passes=DEFAULT_PASSES, rates=DEFAULT_PASS_RATES))
    sandbox_ref = jax.jit(lambda c, k, t: _reference_run_ticks_scan(c, chem, k, t, 12, DEFAULT_PASS_RATES))
    start = jnp.asarray(3, jnp.int32)
    _assert_same_tree(sandbox_new(cells, key, start), sandbox_ref(cells, key, start), "sandbox traced start")

    traced_new = jax.jit(lambda c, k, t, m: run_ticks(c, chem, k, t, m, rates=DEFAULT_PASS_RATES, rate_tick=t))
    traced_ref = jax.jit(lambda c, k, t, m: _reference_run_ticks_fori(c, chem, k, t, m, DEFAULT_PASS_RATES))
    count = jnp.asarray(7, jnp.int32)
    start = jnp.asarray(2, jnp.int32)
    _assert_same_tree(traced_new(cells, key, start, count), traced_ref(cells, key, start, count), "traced ticks")


def _require_gpu() -> None:
    """Skip unless the default JAX backend is a GPU."""
    backend = jax.default_backend()
    if backend != "gpu":
        pytest.skip(f"step-speed GPU bars need a GPU backend; default backend is {backend!r}")


def _compile_seconds(jitted_fn, args) -> float:
    """Return wall seconds for `lower().compile()` of one jitted function (compile-time report)."""
    start = time.perf_counter()
    jitted_fn.lower(*args).compile()
    return time.perf_counter() - start


def _median_seconds(jitted_fn, args, reps: int = 5):
    """Warm up once, then return (median wall seconds, last output) over `reps` timed calls."""
    output = jitted_fn(*args)
    jax.block_until_ready(output)
    samples = []
    for _ in range(reps):
        start = time.perf_counter()
        output = jitted_fn(*args)
        jax.block_until_ready(output)
        samples.append(time.perf_counter() - start)
    return statistics.median(samples), output


@pytest.fixture(scope="module")
def gate5(chem: Chemistry):
    """Return (states, genomes, brain, cfg) at Gate-5 size: 64 worlds x 16 agents, 32x16x32, k=4.

    Skips on non-GPU backends before building anything heavy. States are
    seeded demo worlds stacked over the world axis, as in the Gate-5
    speed experiment; genomes are independent random GrowingBrain genomes.
    """
    _require_gpu()
    from evolutionary_neural_networks.brains.growing import GrowingBrain
    from evolutionary_neural_networks.brains.io import matter_brain_config
    from evolutionary_neural_networks.viewer.matter_sim import build_demo_cells, make_random_genomes

    worlds, agents = 64, 16
    brain = GrowingBrain(matter_brain_config())
    cfg = WorldConfig(grid=Config(32, 16, 32), max_agents=agents, physics_ticks=4)
    states = []
    for world in range(worlds):
        seed = 1000 + world
        cells, candidates = build_demo_cells(cfg.grid, chem, seed)
        spawn_pos = None
        if candidates is not None and len(candidates) >= agents:
            picks = np.rint(np.linspace(0, len(candidates) - 1, agents)).astype(int)
            spawn_pos = candidates[picks]
        states.append(init_world(cfg, chem, brain, jax.random.PRNGKey(seed), spawn_pos=spawn_pos, cells=cells))
    stacked = jax.tree.map(lambda *leaves: jnp.stack(leaves), *states)
    flat_genomes = make_random_genomes(brain, worlds * agents, 0)
    genomes = jax.tree.map(lambda x: x.reshape((worlds, agents) + x.shape[1:]), flat_genomes)
    return stacked, genomes, brain, cfg


@pytest.mark.slow
def test_gpu_inloop_support_and_physics_bars(chem, gate5) -> None:
    """In-loop GPU bars: support <= 0.10 ms/tick and 4-tick physics <= 5.0 ms/step at 64 worlds.

    All timing happens inside one jit (`fori_loop` over 50 calls, median
    of 5 reps). Compile seconds for both functions are reported in the
    assert messages (a report, not a bar here; see the bench script for
    the >50% growth flag). The physics body unrolls the 4 ticks with a
    static per-tick schedule (`rate_tick` as a Python int offset), which
    is the static path after the schedule change.
    """
    from evolutionary_neural_networks.matter.passes.support import support_pass

    stacked, _genomes, _brain, cfg = gate5
    worlds = int(stacked.cells.material.shape[0])
    cells = stacked.cells
    key = jax.random.PRNGKey(0)
    loop_calls = 50

    def support_body(index, carry):
        keys = jax.random.split(jax.random.fold_in(key, index), worlds)
        return jax.vmap(lambda c, k: support_pass(c, chem, k, index % 8))(carry, keys)

    support_fn = jax.jit(lambda c: jax.lax.fori_loop(0, loop_calls, support_body, c))
    support_compile_s = _compile_seconds(support_fn, (cells,))
    support_s, _out = _median_seconds(support_fn, (cells,), reps=5)
    support_ms = support_s * 1000.0 / loop_calls
    assert support_ms <= 0.10, (
        f"support_pass in-loop is {support_ms:.4f} ms/tick at {worlds} worlds "
        f"(bar <= 0.10 ms/tick; compile {support_compile_s:.2f}s; backend gpu)"
    )

    ticks = int(cfg.physics_ticks)

    def physics_body(index, carry):
        keys = jax.random.split(jax.random.fold_in(key, index), worlds)
        out = carry
        for offset in range(ticks):
            tick = index * ticks + offset
            out = jax.vmap(
                lambda c, k, off=offset, tk=tick: run_tick(c, chem, k, tk, rates=DEFAULT_PASS_RATES, rate_tick=off)
            )(out, keys)
        return out

    physics_fn = jax.jit(lambda c: jax.lax.fori_loop(0, loop_calls, physics_body, c))
    physics_compile_s = _compile_seconds(physics_fn, (cells,))
    physics_s, _out = _median_seconds(physics_fn, (cells,), reps=5)
    physics_ms = physics_s * 1000.0 / loop_calls
    assert physics_ms <= 5.0, (
        f"physics ({ticks} ticks/step, static schedule) in-loop is {physics_ms:.4f} ms/step at {worlds} worlds "
        f"(bar <= 5.0 ms/step; compile {physics_compile_s:.2f}s; backend gpu)"
    )
    print(
        f"support {support_ms:.4f} ms/tick (compile {support_compile_s:.2f}s); "
        f"physics {physics_ms:.4f} ms/step (compile {physics_compile_s:.2f}s)"
    )


@pytest.mark.slow
def test_gpu_gate5_run_steps_at_least_25pct_faster(chem, gate5) -> None:
    """End-to-end Gate-5 bar: full 100-step run_steps is >= 25% faster than the runtime-cond reference.

    64 worlds x 16 agents, 32x16x32, k=4, 100 steps in one jit, both
    paths timed in the same process (median of 3 reps). Both ms/step
    numbers, the speedup, and both compile seconds are in the assert
    message. Final materials must also match bit for bit.
    """
    stacked, genomes, brain, cfg = gate5
    steps = 100

    def new_rollout(state, genome):
        return jax.vmap(lambda s, g: run_steps(s, g, chem, brain, cfg, steps, rate_start_tick=0))(state, genome)

    def ref_rollout(state, genome):
        return jax.vmap(lambda s, g: _reference_static_steps(s, g, chem, brain, cfg, steps, 0))(state, genome)

    new_fn = jax.jit(new_rollout)
    ref_fn = jax.jit(ref_rollout)
    new_compile_s = _compile_seconds(new_fn, (stacked, genomes))
    ref_compile_s = _compile_seconds(ref_fn, (stacked, genomes))
    ref_s, ref_out = _median_seconds(ref_fn, (stacked, genomes), reps=3)
    new_s, new_out = _median_seconds(new_fn, (stacked, genomes), reps=3)
    new_ms = new_s * 1000.0 / steps
    ref_ms = ref_s * 1000.0 / steps
    speedup_pct = (ref_ms - new_ms) * 100.0 / ref_ms if ref_ms > 0 else 0.0
    np.testing.assert_array_equal(
        np.asarray(new_out[0].cells.material),
        np.asarray(ref_out[0].cells.material),
        err_msg=f"gate5 final materials differ (new {new_ms:.3f} ms/step vs ref {ref_ms:.3f} ms/step)",
    )
    assert new_ms <= 0.75 * ref_ms, (
        f"gate5 run_steps {steps} steps: new {new_ms:.3f} ms/step vs reference {ref_ms:.3f} ms/step "
        f"({speedup_pct:.1f}% faster, bar >= 25% faster); "
        f"compile new {new_compile_s:.2f}s vs reference {ref_compile_s:.2f}s"
    )
    print(
        f"gate5 new {new_ms:.3f} ms/step (compile {new_compile_s:.2f}s) vs "
        f"reference {ref_ms:.3f} ms/step (compile {ref_compile_s:.2f}s): {speedup_pct:.1f}% faster"
    )
