"""Exercise the agent-facing API against JAX with all cell fields and independent keys."""

import dataclasses
import hashlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sim.cells import Config, initial_cells
from sim.chemistry import compile_catalog
from sim.fluids.flow import enable_flow
from sim.step import DEFAULT_PASS_RATES, DEFAULT_PASSES, run_tick, run_ticks


@pytest.fixture(scope="module")
def chem():
    return compile_catalog()


def world(chem, seed=85, grid=(10, 8, 6)):
    rng = np.random.default_rng(seed)
    cells = initial_cells(Config(*grid), chem)
    fields = {}
    for name, field in vars(cells).items():
        if name == "material":
            values = rng.integers(len(chem.names), size=grid)
        elif field.dtype == jnp.bfloat16:
            lo, hi = (-250, 700) if name == "temp" else (0, 20)
            values = rng.uniform(lo, hi, size=field.shape)
        else:
            values = rng.integers(0, 256, size=grid)
        fields[name] = jnp.asarray(values, field.dtype)
    return cells.replace(**fields)


def compare(got, expected, context):
    assert type(got) is type(expected)
    for field in dataclasses.fields(expected):
        left, right = getattr(got, field.name), getattr(expected, field.name)
        if left is None or right is None:
            assert left is right, (context, field.name)
            continue
        a, b = np.asarray(left), np.asarray(right)
        assert (a.shape, a.dtype) == (b.shape, b.dtype), (context, field.name)
        assert np.isfinite(a).all() and np.isfinite(b).all(), (context, field.name)
        if a.tobytes() != b.tobytes():
            raw = np.dtype(f"u{a.itemsize}")
            diff = a.view(raw) != b.view(raw)
            i = tuple(int(n) for n in np.argwhere(diff)[0])
            raise AssertionError(f"{context}, {field.name}{i}: native {a[i]}, JAX {b[i]}, {diff.sum()} differences")


def test_comparison_detects_every_field(chem):
    cells = enable_flow(world(chem), chem)
    for name, field in vars(cells).items():
        with pytest.raises(AssertionError, match=name):
            compare(cells.replace(**{name: field.at[(0,) * field.ndim].set(123)}), cells, "negative control")


def test_guide_draws():
    key = jax.random.fold_in(jax.random.key(42), 130)
    draws = jax.random.uniform(jax.random.split(key)[0], (2, 2, 2, 4, 2), dtype=jnp.float32)
    assert (
        hashlib.sha256(draws.tobytes()).hexdigest()
        == "14bceb70d3b65a180df5b06fdfeb231955a130e86b39a8dae783a597bdf359a7"
    )


def test_standalone_replay(chem, monkeypatch):
    """Match the original JAX run on a clean installation without an external checkout."""
    from sim.physics.moisture import hydrate_cells

    monkeypatch.delenv("SIM_REFERENCE", raising=False)
    cells = initial_cells(Config(8, 8, 8), chem)
    material = cells.material.at[1:7, 1:3, 1:7].set(chem.names.index("soil"))
    material = material.at[2:5, 3, 1:6].set(chem.names.index("water")).at[3, 4, 3].set(chem.names.index("seed"))

    def grow(c):
        soaked = hydrate_cells(c, chem, steps=12, ground_saturation=0.35, seed=7)
        return soaked, run_ticks(soaked, chem, jax.random.key(7), 0, 8, rates=DEFAULT_PASS_RATES)

    start, end = jax.jit(grow)(cells.replace(material=material))

    # Recorded with the original package at 46a40e4. Include every array in pytree order.
    def digest(state):
        return hashlib.sha256(b"".join(field.tobytes() for field in jax.tree.leaves(state))).hexdigest()

    assert digest(start) == "5830e7f8ca81a506e060cca26b41c25d390a79d63ea8f0922c31957574ea4914"
    assert digest(end) == "086d058b8c598acd2a0d3887008a22b13d439813277226b697d3411378f03659"


def paired(fn, *args, expect_native=True):
    from sim import native

    with native.reference():
        reference = jax.jit(lambda *a: fn(*a)).lower(*args)
    candidate = jax.jit(fn).lower(*args)
    assert ("sim_ticks" in candidate.as_text()) == expect_native
    assert all(name not in reference.as_text() for name in ("sim_ticks", "sim_pipe"))
    return candidate.compile(), reference.compile()


@pytest.mark.parametrize("fn", DEFAULT_PASSES, ids=lambda fn: fn.__name__)
def test_each_pass(chem, fn):
    keys = jax.random.split(jax.random.key(92), 8)
    phases = jnp.arange(8, dtype=jnp.int32)
    cells = world(chem)

    def one(c, key, tick):
        return run_tick(c, chem, key, tick, passes=(fn,))

    inputs = cells, keys, phases
    candidate, reference = paired(jax.vmap(one, (None, 0, 0)), *inputs)
    compare(candidate(*inputs), reference(*inputs), f"seed=92 {fn.__name__} world=phase")


def test_tick_replay(chem):
    keys = jax.random.split(jax.random.PRNGKey(27), 3)
    cells = jax.tree.map(lambda *xs: jnp.stack(xs), *(world(chem, s) for s in [4, 8, 15]))
    ticks = jnp.asarray([3, 8, 11], jnp.int32)

    def one(c, k, t):
        return run_tick(c, chem, k, t, rates=DEFAULT_PASS_RATES, rate_tick=t + 2)

    candidate, reference = paired(jax.vmap(one), cells, keys, ticks)
    for off in range(10):
        expected = reference(cells, keys, ticks + off)
        actual = candidate(cells, keys, ticks + off)
        compare(actual, expected, f"seed=27 ticks={ticks + off}")
        compare(candidate(cells, keys, ticks + off), actual, f"replay offset={off}")
        cells = actual


def test_scheduled_batch(chem):
    args = world(chem).replace(moisture=None, dig_progress=None), jax.random.split(jax.random.key(9), 2)

    def many(c, k):
        return run_ticks(c, chem, k, 5, 9, rates=DEFAULT_PASS_RATES, rate_tick=8)

    candidate, reference = paired(jax.vmap(many, (None, 0)), *args)
    actual = candidate(*args)
    compare(actual, reference(*args), "seed=9, tick=5..13, schedule=8..16")
    compare(candidate(args[0], args[1][::-1]), jax.tree.map(lambda a: a[::-1], actual), "permuted worlds")


def test_dynamic_count_and_rates(chem):
    def simulate(c, key, count, rates):
        return run_ticks(c, chem, key, 12, count, rates=rates, rate_tick=3, select_rates=True)

    args = world(chem), jax.random.key(191), jnp.int32(3), jnp.array(DEFAULT_PASS_RATES, dtype=jnp.int32)
    candidate, reference = paired(simulate, *args)
    compare(candidate(*args), reference(*args), "seed=191 dynamic count and rates")
    compare(candidate(*args[:2], jnp.int32(0), args[-1]), args[0], "zero ticks")


def test_fluid_tick(chem):
    grid = (6, 8, 10)
    cells = enable_flow(world(chem, grid=grid), chem)
    keys = jax.random.split(jax.random.key(48), 2)

    def tick(c, k, t):
        return run_tick(c, chem, k, t, rates=DEFAULT_PASS_RATES)

    state = jax.tree.map(lambda a: jnp.stack([a, a]), cells)
    candidate, reference = paired(jax.vmap(tick, (0, 0, None)), state, keys, jnp.int32(0))
    for t in range(9):
        args = state, keys, jnp.int32(t)
        expected = reference(*args)
        state = candidate(*args)
        compare(state, expected, f"seed=48 fluid tick={t}")


def test_nested_batches_and_catalog(chem):
    passes = (DEFAULT_PASSES[5],)
    cells = world(chem).replace(material=jnp.full((10, 8, 6), chem.names.index("metal"), jnp.uint8))
    keys = jax.random.split(jax.random.key(2), (2, 3))

    def simulate(k, dt):
        return run_tick(cells, chem.replace(tick_s=dt), k, 2, passes=passes)

    args = keys, jnp.array([0.01, 0.05], dtype=jnp.float32)
    candidate, reference = paired(jax.vmap(jax.vmap(simulate, (0, None))), *args)
    compare(candidate(*args), reference(*args), "seed=2 nested batch with per-world chemistry")


@pytest.mark.parametrize(("steps", "saturation"), [(0, 0.8), (1, 1.25), (12, 0.35)])
def test_hydrate(chem, steps, saturation):
    from sim.physics.moisture import hydrate_cells

    cells = world(chem)
    material = cells.material.at[1:-1, 1:3, 1:-1].set(chem.names.index("soil"))
    cells = cells.replace(material=material.at[2, 3, 2].set(chem.names.index("water")))

    def hydrate(c):
        return hydrate_cells(c, chem, steps=steps, ground_saturation=saturation, seed=17)

    candidate, reference = paired(hydrate, cells)
    compare(candidate(cells), reference(cells), f"hydration seed=17 steps={steps} saturation={saturation}")


def test_legacy_and_typed_keys(chem):
    cells = world(chem)
    keys = jax.random.PRNGKey(31), jax.random.key(31)
    outputs = [run_ticks(cells, chem, key, 0, 3) for key in keys]
    compare(*outputs, "seed=31 key encodings")
    compare(run_ticks(cells, chem, keys[0], 0, 0), cells, "no steps")


def test_custom_schedule_keeps_python_callable(chem):
    def custom(c, chem, key, phase):
        return c.replace(age=c.age + phase.astype(c.age.dtype))

    state = world(chem)
    out = jax.jit(lambda c: run_ticks(c, chem, jax.random.key(7), 1, 2, (custom,)))(state)
    compare(out, state.replace(age=state.age + 3), "custom pass")


@pytest.mark.parametrize("fn", DEFAULT_PASSES, ids=lambda fn: fn.__name__)
def test_direct_pass(chem, fn):
    def one(c, key, phase):
        return fn(c, chem, key, phase)

    inputs = world(chem), jax.random.split(jax.random.key(91), 3), jnp.array([-1, 4, 9], jnp.int32)
    candidate, reference = paired(jax.vmap(one, (None, 0, 0)), *inputs)
    compare(candidate(*inputs), reference(*inputs), f"seed=91 {fn.__name__} direct")


def test_direct_flow(chem):
    from sim.fluids.flow import flow_pass

    inputs = enable_flow(world(chem), chem), jax.random.key(123), jnp.int32(7)
    candidate, reference = paired(lambda c, k, p: flow_pass(c, chem, k, p), *inputs)
    compare(candidate(*inputs), reference(*inputs), "seed=123 direct flow")


def test_deep_light(chem):
    cells = initial_cells(Config(4, 40, 4), chem)
    cells = cells.replace(material=jnp.zeros_like(cells.material))
    chem = chem.replace(transparency=chem.transparency.at[0].set(np.float32(0.9561726)))
    candidate, reference = paired(lambda c: DEFAULT_PASSES[6](c, chem, jax.random.key(9), 0), cells)
    compare(candidate(cells), reference(cells), "seed=9 deep column light")


def test_heat_and_charge_rounding(chem):
    grid = (32, 16, 32)
    size = (64, *grid)
    rng = np.random.default_rng(152)
    keys = jax.random.split(jax.random.key(47), size[0])
    ticks = jnp.arange(size[0], dtype=jnp.int32)
    initial = initial_cells(Config(*grid), chem)
    batch = jax.tree.map(lambda x: jnp.broadcast_to(x, (size[0], *x.shape)), initial)
    for index in (5, 3):
        material = rng.integers(0, len(chem.names), size=size, dtype=np.uint8)
        if index == 5:
            material[:, ::2, :, :] = chem.names.index("metal")
        cells = batch.replace(
            material=jnp.asarray(material),
            temp=jnp.asarray(rng.uniform(-300, 1300, size=size), jnp.bfloat16),
            charge=jnp.asarray(rng.integers(-128, 128, size=size, dtype=np.int8)),
            age=jnp.asarray(rng.integers(0, 256, size=size, dtype=np.uint8)),
            burn=jnp.asarray(rng.integers(0, 3, size=size, dtype=np.uint8)),
            moisture=jnp.asarray(rng.integers(0, 256, size=size, dtype=np.uint8)),
        )
        for passes in ((DEFAULT_PASSES[index],), DEFAULT_PASSES[3:6]):

            def simulate(c, k, t, passes=passes):
                return run_tick(c, chem, k, t, passes=passes)

            args = cells, keys, ticks
            candidate, reference = paired(jax.vmap(simulate), *args)
            compare(candidate(*args), reference(*args), f"seed=47 index={index} passes={len(passes)}")


def test_fallback_for_nonstandard_fields(chem):
    cells = world(chem)
    cells = cells.replace(temp=cells.temp.astype(jnp.float32))
    lowered = jax.jit(lambda c: run_tick(c, chem, jax.random.key(0), 0, passes=DEFAULT_PASSES[3:4])).lower(cells)
    assert "sim_ticks" not in lowered.as_text()


@pytest.mark.parametrize("iterations", [0, 1, 2, 4, 16])
@pytest.mark.parametrize("fixed_grid", [False, True])
def test_project_velocity(chem, iterations, fixed_grid):
    from sim.fluids.pressure import project_velocity

    cells = world(chem)
    materials = jnp.array([chem.names.index(name) for name in ("air", "water", "steam", "oil", "rock")], jnp.uint8)
    cells = cells.replace(material=materials[cells.material % len(materials)])
    rng = np.random.default_rng(244)
    shape = cells.material.shape
    velocity = jnp.asarray(rng.uniform(-1, 1, size=(2, 3, *shape)), jnp.float32)
    pressure = jnp.asarray(rng.uniform(0, 200, size=(2, *shape)), jnp.float32)
    thresholds = jnp.asarray(rng.uniform(0, 1, size=velocity.shape), jnp.float32)

    def project(c, v, p, cap):
        return project_velocity(cells if fixed_grid else c, chem, v, p, iterations, interface_pa=cap)

    for fn, args in (
        (project, (cells, velocity[0], pressure[0], thresholds[0])),
        (jax.vmap(project, (None, 0, 0, 0)), (cells, velocity, pressure, thresholds)),
    ):
        candidate, reference = paired(fn, *args, expect_native=iterations > 1)
        for a, b in zip(candidate(*args), reference(*args), strict=True):
            np.testing.assert_array_equal(a.view(jnp.uint32), b.view(jnp.uint32))


@pytest.mark.parametrize("interface", [False, True])
def test_shared_pressure_faces(chem, interface):
    from sim.fluids.pressure import project_velocity

    grid = (8, 8, 8)
    cells = initial_cells(Config(*grid), chem)
    rng = np.random.default_rng(237)
    velocity = jnp.asarray(rng.uniform(-2, 2, size=(3, *grid)), jnp.float32)
    pressure = jnp.asarray(rng.uniform(-100, 100, size=(4, *grid)), jnp.float32)
    threshold = jnp.asarray(rng.uniform(0, 1, size=velocity.shape), jnp.float32)

    def solve(c, v, p, cap):
        return project_velocity(c, chem, v, p, 16, interface_pa=cap if interface else None)

    args = cells, velocity, pressure, threshold
    candidate, reference = paired(jax.vmap(solve, (None, None, 0, None)), *args)
    for a, b in zip(candidate(*args), reference(*args), strict=True):
        np.testing.assert_array_equal(a.view(jnp.uint32), b.view(jnp.uint32))


@pytest.mark.parametrize("separate_reload", [False, True])
def test_refresh_flow_masks(chem, separate_reload):
    from sim.fluids.flow import refresh_flow

    cells = world(chem, grid=(6, 18, 8)).replace(moisture=None)
    candidate, reference = paired(lambda c: enable_flow(c, chem), cells)
    state = candidate(cells)
    compare(state, reference(cells), "seed=85 initialize flow")
    rng = np.random.default_rng(573)
    state = state.replace(
        **{
            name: jnp.asarray(rng.uniform(-1, 1, size=value.shape), jnp.float32)
            for name, value in vars(state).items()
            if value is not None and value.dtype == jnp.float32
        }
    )
    changed, reload = jnp.asarray(rng.uniform(size=(2, 3, *cells.material.shape)) < 0.1)

    def refresh(c, edits, masks):
        return refresh_flow(c, chem, edits, reload=masks if separate_reload else None)

    args = state, changed, reload
    candidate, reference = paired(jax.vmap(refresh, (None, 0, 0)), *args)
    compare(candidate(*args), reference(*args), f"seed=573 refresh separate_reload={separate_reload}")


def test_gas_diffusion(chem):
    from sim.fluids.diffusion import gas_diffusion_pass

    cells = world(chem)
    gas = jnp.array([chem.names.index(name) for name in ("air", "steam", "vapor", "smoke")], jnp.uint8)
    cells = cells.replace(material=gas[cells.material % 4])
    keys = jax.random.split(jax.random.key(6), 5)
    reserved = jnp.indices(cells.material.shape)[0] == 3

    def mix(k, d):
        return gas_diffusion_pass(cells, chem, k, d, reserved=reserved)

    args = keys, jnp.array([0, 0.02, 0.1, 0.16, 1.0], jnp.float32)
    candidate, reference = paired(jax.vmap(mix), *args)
    compare(candidate(*args), reference(*args), "seed=6 reserved gas")


def test_column_history(chem):
    from sim.fluids import column_flow_pass, initial_column_flow

    inputs = world(chem)
    start, reference_start = paired(lambda c: initial_column_flow(c, chem), inputs)
    motion = start(inputs)
    compare(motion, reference_start(inputs), "seed=85 initial column")
    rng = np.random.default_rng(843)
    shape = motion.velocity_m_s.shape
    motion = motion.replace(
        velocity_m_s=jnp.array(rng.uniform(-3, 3, size=shape), jnp.float32),
        displacement=jnp.array(rng.uniform(-1, 0, size=shape), jnp.float32),
    )

    def step(c, flow):
        return column_flow_pass(c, chem, flow)

    candidate, reference = paired(step, inputs, motion)
    for t in range(8):
        expected, previous = reference(inputs, motion)
        inputs, motion = candidate(inputs, motion)
        compare(inputs, expected, f"seed=843 column tick={t}")
        compare(motion, previous, f"seed=843 column tick={t}")


def test_column_pressure_support(chem):
    """Near balance, the CPU and GPU references round the supported gas velocity differently."""
    from sim.cells import interior_mask
    from sim.fluids import ColumnFlow, column_flow_pass, gas_diffusion_pass
    from sim.physics.move import move_pass

    cells = initial_cells(Config(6, 6, 6), chem)
    grid = cells.material.shape
    smoke = interior_mask(grid) & (jnp.indices(grid).sum(axis=0) % 2 == 1)
    material = jnp.where(smoke, chem.names.index("smoke"), cells.material)
    cells = cells.replace(material=material.at[2, 3, 2].set(chem.names.index("sand")))
    state = enable_flow(cells, chem)
    motion = ColumnFlow(state.pressure_pa, state.exchange_m_s, state.exchange_displacement)
    reserved = jnp.zeros(grid, bool).at[3, 3, 3].set(True)
    seed = 3 if jax.config.x64_enabled else 42
    key = jax.random.key(seed)

    def step(c, flow):
        c = move_pass(c, chem, key, 0, blocked=reserved)
        c = move_pass(c, chem, key, 0, powders_only=True, blocked=reserved)
        c = gas_diffusion_pass(c, chem, key, 1.0, reserved=reserved)
        return column_flow_pass(c, chem, flow)

    candidate, reference = paired(step, cells, motion)
    actual, expected = candidate(cells, motion), reference(cells, motion)
    assert expected[1].velocity_m_s.ravel()[46] < 0
    for a, b in zip(actual, expected, strict=True):
        compare(a, b, f"seed={seed} column gas head")


@pytest.mark.parametrize(
    ("grid", "batch"),
    [
        ((10, 8, 6), None),
        ((12, 8, 14), None),
        ((8, 8, 22), None),
        ((16, 12, 16), None),
        ((6, 8, 6), 2),
        ((6, 10, 6), 3),
        ((10, 8, 6), 3),
        ((8, 12, 8), 4),
        ((8, 8, 14), 8),
        ((12, 10, 8), 16),
        ((6, 8, 6), 32),
    ],
)
def test_pipe_motion(chem, grid, batch):
    from sim import native
    from sim.fluids import initial_pipe_flow, pipe_flow_pass

    material = jnp.full(grid, chem.names.index("rock"), jnp.uint8)
    for y in range(1, 7):
        material = material.at[2, y, 2].set(chem.names.index("air" if y == 6 else "water"))
        material = material.at[3, y, 2].set(chem.names.index("water" if y == 1 else "air"))

    def filled_pipe(seed):
        return world(chem, seed, grid).replace(material=material)

    def step(c, h):
        return pipe_flow_pass(c, chem, h)

    if batch is None:
        cells = filled_pipe(85)
        history = initial_pipe_flow(cells)
    else:
        cells = jax.tree.map(lambda *xs: jnp.stack(xs), *(filled_pipe(85 + i) for i in range(batch)))
        history = jax.vmap(initial_pipe_flow)(cells)
        step = jax.vmap(step)

    with native.reference():
        old = jax.jit(lambda c, h: step(c, h)).lower(cells, history)
    new = jax.jit(step).lower(cells, history)
    assert "sim_pipe" in new.as_text() and "sim_pipe" not in old.as_text()
    candidate, reference = new.compile(), old.compile()
    for i in range(8):
        expected, motion = reference(cells, history)
        cells, history = candidate(cells, history)
        compare(cells, expected, f"seed=85 grid={grid} batch={batch} pipe cells step={i}")
        compare(history, motion, f"seed=85 grid={grid} batch={batch} pipe history step={i}")


def test_pipe_path_ties(chem):
    from sim import native
    from sim.fluids.parcels import face_neighbors
    from sim.schema.base import GAS, LIQUID

    _pipe_sources = native.reference_function("fluids.pipe", "_pipe_sources")

    grid = (8, 10, 8)
    neighbors = face_neighbors(grid)
    heights = jnp.indices(grid)[1].ravel()
    rng = np.random.default_rng(899)
    materials = np.array([chem.names.index(m) for m in ["rock", "water", "air", "oil", "steam"]], np.uint8)
    batch = jnp.array(rng.choice(materials, size=(12, *grid), p=[0.08, 0.41, 0.38, 0.03, 0.1]))
    used = jnp.asarray(rng.uniform(size=(12, batch[0].size)) < 0.1)

    def search(mat, occupied, candidate):
        state = chem.state[mat].ravel()
        gas = state == GAS
        remaining = (state == LIQUID) & gas[neighbors[3]] & ~occupied & ~occupied[neighbors[3]]
        if candidate:
            return native.pipe_sources(mat, gas, remaining, occupied)
        return _pipe_sources(mat.ravel(), gas, remaining, occupied, heights, neighbors)

    baseline = jax.jit(jax.vmap(lambda m, u: search(m, u, False)))(batch, used)
    actual = jax.jit(jax.vmap(lambda m, u: search(m, u, True)))(batch, used)
    assert np.any(np.asarray(baseline[1]) != np.arange(batch[0].size))
    for a, b in zip(actual, baseline, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("powders_only", [False, True])
@pytest.mark.parametrize("blocked", [False, True])
def test_movement_options(chem, powders_only, blocked):
    from sim.physics.move import move_pass

    cells = world(chem, seed=212)
    mask = jnp.indices(cells.material.shape).sum(0) % 4 == 1

    def one(c, k, t, mask):
        return move_pass(c, chem, k, t, powders_only=powders_only, blocked=mask if blocked else None)

    args = cells, jax.random.split(jax.random.key(212), 8), jnp.arange(8), mask
    candidate, reference = paired(jax.vmap(one, (None, 0, 0, None)), *args)
    compare(candidate(*args), reference(*args), f"movement seed=212 powders={powders_only} blocked={blocked}")


def test_sparse_overflow(chem):
    from sim.physics.move import sparse_move_batch

    cells = initial_cells(Config(6, 6, 6), chem)
    cells = jax.tree.map(lambda a: jnp.stack([a, a]), cells)

    def many(c, keys, phases):
        return sparse_move_batch(c, chem, keys, phases, capacity=1, skip_idle=True)

    keys = jax.random.split(jax.random.key(535), 2)
    phases = jnp.zeros(2, jnp.int32)
    candidate, reference = paired(many, cells, keys, phases)
    for count in range(3):
        state = cells.replace(material=cells.material.at[:count, 2, 3, 2].set(chem.names.index("water")))
        args = state, keys, phases
        new, fallback = candidate(*args)
        old, expected = reference(*args)
        assert bool(fallback) == bool(expected) == (count > 1)
        compare(new, old, f"sparse seed=535 blocks={count}")
    args = cells, keys, jnp.array([1, 2], jnp.int32)
    new, fallback = candidate(*args)
    assert bool(fallback)
    compare(new, reference(*args)[0], "sparse seed=535 different phases")


@pytest.mark.parametrize("grid", [(34, 8, 38), (8, 36, 6)])
def test_large_support_and_movement(chem, grid):
    cells = world(chem, 47, grid=grid)
    keys = jax.random.split(jax.random.key(77), 8)
    phases = jnp.arange(8, dtype=jnp.int32)

    def one(c, k, t):
        return run_tick(c, chem, k, t, passes=DEFAULT_PASSES[:2])

    inputs = cells, keys, phases
    candidate, reference = paired(jax.vmap(one, (None, 0, 0)), *inputs)
    compare(candidate(*inputs), reference(*inputs), f"seed=77 grid={grid} shifted tiles and columns")


def test_sparse_schedule(chem):
    from sim import native
    from sim.step import movement_passes

    sparse = movement_passes(32)[:2]
    cells = world(chem)
    inputs = cells, jax.random.split(jax.random.key(217), 2), jnp.array([7, 15], jnp.int32)

    def simulate(c, key, tick):
        return run_ticks(c, chem, key, tick, 3, passes=sparse)

    batched = jax.vmap(simulate, (None, 0, 0))
    candidate = jax.jit(batched).lower(*inputs)
    assert "sim_ticks" in candidate.as_text()
    with native.reference():
        expected = jax.jit(lambda *a: batched(*a)).lower(*inputs)
    assert "sim_ticks" not in expected.as_text()
    compare(candidate.compile()(*inputs), expected.compile()(*inputs), "sparse schedule seed=217")


def test_per_world_rates_and_wrapped_ticks(chem):
    phases = jnp.array([-5, 3, 2**31 - 2], jnp.int32)
    rates = jnp.array([[1, 2, 4], [3, 1, 2], [2, 4, 1]], jnp.int32)
    keys = jax.random.split(jax.random.key(133), 3)
    cells = world(chem)
    original = jax.tree.map(lambda x: np.asarray(x).copy(), cells)

    def simulate(c, key, tick, rate):
        return run_ticks(c, chem, key, tick, 4, DEFAULT_PASSES[2:5], rate, rate_tick=tick - 3)

    inputs = cells, keys, phases, rates
    candidate, reference = paired(jax.vmap(simulate, (None, 0, 0, 0)), *inputs)
    compare(candidate(*inputs), reference(*inputs), "dynamic rates seed=133")
    compare(cells, original, "caller retains the original arrays")


def test_empty_batch(chem):
    cells = jax.tree.map(lambda x: jnp.empty((0, *x.shape), x.dtype), world(chem))
    keys = jax.random.split(jax.random.key(12), 0)
    simulate = jax.jit(jax.vmap(lambda c, k: run_ticks(c, chem, k, 3, 2)))
    compare(simulate(cells, keys), cells, "empty batch")


@pytest.mark.parametrize("worlds", [7, 8])
@pytest.mark.parametrize("iterations", [0, 1, 2, 4, 16, None])
def test_pressure_batch_rounding(chem, worlds, iterations):
    """The CPU reference changes its reduction code at 4,096 pressure values in a batch."""
    from sim.fluids.pressure import project_velocity

    grid = (8, 8, 8)
    cells = initial_cells(Config(*grid), chem)
    rng = np.random.default_rng(901)
    velocities = jnp.asarray(rng.uniform(-2, 2, size=(worlds, 3, *grid)), jnp.float32)
    pressures = jnp.asarray(rng.uniform(0, 100, size=(worlds, *grid)), jnp.float32)

    def solve(c, v, p, count):
        return project_velocity(c, chem, v, p, count if iterations is None else iterations)

    counts = jnp.array([0, 1, 2, 4, 16, 7, 8, 3], jnp.int32)[:worlds]
    inputs = cells, velocities, pressures, counts
    candidate, reference = paired(
        jax.vmap(solve, (None, 0, 0, 0)), *inputs, expect_native=iterations is None or iterations > 1
    )
    for a, b in zip(candidate(*inputs), reference(*inputs), strict=True):
        np.testing.assert_array_equal(a.view(jnp.uint32), b.view(jnp.uint32))


@pytest.mark.parametrize("vary_tick", [True, False])
def test_projection_catalog_batch(chem, vary_tick):
    """A different tick changes each pressure solve. An unrelated catalog entry leaves the solve shared."""
    from sim.fluids.pressure import project_velocity

    grid = (8, 8, 8)
    cells = initial_cells(Config(*grid), chem)
    rng = np.random.default_rng(191)
    velocity = jnp.asarray(rng.uniform(-2, 2, size=(3, *grid)), jnp.float32)
    pressure = jnp.asarray(rng.uniform(0, 100, size=grid), jnp.float32)

    def project(c, v, p, value):
        catalog = chem.replace(tick_s=value) if vary_tick else chem.replace(heat_speedup=value)
        return project_velocity(c, catalog, v, p, 16)

    inputs = cells, velocity, pressure, jnp.linspace(0.01, 0.05, num=8, dtype=jnp.float32)
    candidate, reference = paired(jax.vmap(project, (None, None, None, 0)), *inputs)
    for a, b in zip(candidate(*inputs), reference(*inputs), strict=True):
        np.testing.assert_array_equal(a.view(jnp.uint32), b.view(jnp.uint32))
