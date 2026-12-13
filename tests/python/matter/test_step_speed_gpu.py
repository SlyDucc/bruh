"""Slow GPU bar tests for the exact step-speed changes (brief 276, section 3.3).

These tests hold the in-loop GPU latency bars for `support_pass`, the
4-tick physics step, and the full Gate-5 `run_steps` rollout. They run
only with `--runslow` on a GPU backend and skip otherwise. The fast
bit-exactness contract tests live in `test_step_speed.py`.
"""

import statistics
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from evolutionary_neural_networks.matter.cells import Config
from evolutionary_neural_networks.matter.chemistry import Chemistry, compile_catalog
from evolutionary_neural_networks.matter.step import DEFAULT_PASS_RATES, run_tick
from evolutionary_neural_networks.matter.world import WorldConfig, init_world, run_steps, step_world

pytestmark = pytest.mark.xdist_group("passes")

CATALOG_DIR = Path(__file__).resolve().parents[3] / "src" / "evolutionary_neural_networks" / "matter" / "catalog"


@pytest.fixture(scope="module")
def chem() -> Chemistry:
    """Return the compiled shipped catalog."""
    return compile_catalog(CATALOG_DIR)


def _reference_static_steps(state, genomes, chem, brain, cfg, n_steps: int, rate_start_tick: int):
    """Reference rollout: a plain scan calling `step_world` with a traced schedule (runtime conds)."""
    rate_start = jnp.asarray(rate_start_tick, jnp.int32)

    def body(carry, offset):
        sched = rate_start + offset * jnp.asarray(cfg.physics_ticks, jnp.int32)
        next_state, metrics = step_world(carry, genomes, chem, brain, cfg, rate_tick=sched)
        return next_state, metrics

    return jax.lax.scan(body, state, jnp.arange(n_steps, dtype=jnp.int32), unroll=1)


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
