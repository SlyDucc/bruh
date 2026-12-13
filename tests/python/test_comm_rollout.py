"""Communication-stage rollout, seed-set, and scripted-agent tests."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from comm_helpers import (
    GRID_MIN,
    _assert_food_seq,
    _assert_rerun_equal,
    _assert_rollout_outputs,
    _comm_rollout_jit,
    _counter_setup,
    _fresh_genome,
    _fruit_rgb,
    _make_chem,
    _make_chem_c,
    _matter_obs,
    _mid,
)

from evolutionary_neural_networks.brains.growing import GrowingBrain
from evolutionary_neural_networks.brains.io import BrainObs, matter_brain_config
from evolutionary_neural_networks.matter.bodies import BodyConfig
from evolutionary_neural_networks.matter.chemistry import Chemistry
from evolutionary_neural_networks.matter.scripted_comm import ScriptedListener, ScriptedScout
from evolutionary_neural_networks.matter.world import WorldConfig, init_world
from evolutionary_neural_networks.scenarios.comm import (
    EVAL_SEED_BASE,
    TRAIN_SEED_MOD,
    VAL_SEED_BASE,
    build_comm_cells,
    food_side_draw,
    signal_mutual_info_bits,
)
from evolutionary_neural_networks.scenarios.genome_io import tile_genome

pytestmark = pytest.mark.xdist_group("passes")


@pytest.fixture(scope="module")
def chem() -> Chemistry:
    return _make_chem()


@pytest.fixture(scope="module")
def chem_c(chem: Chemistry) -> Chemistry:
    return _make_chem_c(chem)


def test_signal_mutual_info_bits_bounds() -> None:
    """Perfect code gives one bit; constant or crossed codes give zero."""
    foods = np.array([0, 0, 1, 1], dtype=np.int32)
    perfect = np.asarray([[0.9, -0.9], [0.9, -0.9], [-0.9, 0.9], [-0.9, 0.9]], dtype=np.float32)
    assert signal_mutual_info_bits(perfect, foods) == pytest.approx(1.0, abs=1e-6)
    constant = np.asarray([[0.9, -0.9]] * 4, dtype=np.float32)
    assert signal_mutual_info_bits(constant, foods) == pytest.approx(0.0, abs=1e-6)
    crossed_foods = np.array([0, 1, 0, 1], dtype=np.int32)
    crossed = np.asarray([[0.9, -0.9], [0.9, -0.9], [-0.9, 0.9], [-0.9, 0.9]], dtype=np.float32)
    assert signal_mutual_info_bits(crossed, crossed_foods) == pytest.approx(0.0, abs=1e-6)
    silent = np.zeros((4, 2), dtype=np.float32)
    assert signal_mutual_info_bits(silent, foods) == pytest.approx(0.0, abs=1e-6)
    for sig in (perfect, constant, crossed, silent):
        mi = signal_mutual_info_bits(sig, foods)
        assert 0.0 <= mi <= 1.0


def test_comm_seed_sets_disjoint() -> None:
    """Train, validation, and held-out seed sets never overlap (mail 218.3)."""
    assert EVAL_SEED_BASE == 50000
    assert VAL_SEED_BASE == 51000
    assert TRAIN_SEED_MOD == 10000
    eval_set = {EVAL_SEED_BASE + i for i in range(8)}
    val_set = {VAL_SEED_BASE + i for i in range(8)}
    assert eval_set == set(range(50000, 50008))
    assert val_set == set(range(51000, 51008))
    train_set = {
        (seed + gen * seeds + s) % TRAIN_SEED_MOD
        for seed in (0, 7, 12345)
        for gen in range(60)
        for seeds in (8, 16, 64)
        for s in range(seeds)
    }
    assert train_set <= set(range(TRAIN_SEED_MOD))
    assert train_set.isdisjoint(eval_set)
    assert train_set.isdisjoint(val_set)
    assert eval_set.isdisjoint(val_set)


_SETUPS: dict = {}


def _comm_setup(chem_c, worlds: int):
    """Build stacked comm states, genomes, masks, and keys for rollouts.

    States are built per world through `init_world` with the listener
    `GrowingBrain` (its agent-1 carry seeds the rollout listener) and
    meta facing, then stacked with a leading worlds axis. Scout
    genomes are the tiled scripted defaults (possibly empty). The
    build is deterministic per world count, so setups are cached and
    shared between tests (rollouts never mutate their inputs).
    """
    cache_key = (id(chem_c), worlds)
    if cache_key in _SETUPS:
        return _SETUPS[cache_key]
    brain_listener = GrowingBrain(
        matter_brain_config(scalar_inputs=20, n_outputs=14, GROW_HIDDEN_MAX=8, GROW_INIT_CONNS=6)
    )
    wcfg = WorldConfig(grid=GRID_MIN, body=BodyConfig(signal_channels=2), max_agents=2, physics_ticks=1)
    states_list, west_list, east_list, food_list, init_keys = [], [], [], [], []
    for w in range(worlds):
        cells, spawn, meta = build_comm_cells(GRID_MIN, chem_c, seed=9200 + w, side=w % 4, food_side=w % 2)
        key_w = jax.random.PRNGKey(9300 + w)
        state = init_world(wcfg, chem_c, brain_listener, key_w, spawn_pos=spawn, cells=cells)
        state = state.replace(bodies=state.bodies.replace(facing=jnp.asarray(meta["init_facing"], dtype=jnp.int32)))
        states_list.append(state)
        west_list.append(np.asarray(meta["west_mask"]))
        east_list.append(np.asarray(meta["east_mask"]))
        food_list.append(int(meta["food_side"]))
        init_keys.append(key_w)
    states = jax.tree.map(lambda *xs: jnp.stack(xs), *states_list)
    _brain_d, genome = _fresh_genome(brain_listener.config, seed=3)
    listener_genomes = tile_genome(genome, worlds)
    scout = ScriptedScout()
    scout_genomes = tile_genome(scout.default_params(), worlds)
    rng_keys = jax.random.split(jax.random.PRNGKey(12345), worlds)
    setup = {
        "brain_listener": brain_listener,
        "wcfg": wcfg,
        "states": states,
        "scout_genomes": scout_genomes,
        "listener_genomes": listener_genomes,
        "west": jnp.asarray(np.stack(west_list)),
        "east": jnp.asarray(np.stack(east_list)),
        "food0": jnp.asarray(food_list, dtype=jnp.int32),
        "rng_keys": rng_keys,
        "init_keys": init_keys,
        "worlds": worlds,
    }
    _SETUPS[cache_key] = setup
    return setup


def _run_comm(chem_c, setup, steps_per_trial: int, trials: int):
    """Run one pinned multi-trial comm rollout and return its 9-tuple.

    The jitted rollout comes from the cached `comm_helpers` wrapper,
    so a rerun in the same test reuses the one compiled graph.
    """
    rollout = _comm_rollout_jit(
        chem_c, setup["brain_listener"], setup["wcfg"], steps_per_trial, trials, setup["rng_keys"]
    )
    return rollout(
        setup["states"],
        setup["scout_genomes"],
        setup["listener_genomes"],
        setup["west"],
        setup["east"],
        setup["food0"],
    )


def test_comm_rollout_food_side_sequence_seeded_and_varies() -> None:
    """Food-side draws are seeded per trial and vary (mail 344 SHRINK).

    No rollout: the per-trial draw is `comm.food_side_draw`, the
    same production function `scan_body` calls, applied directly
    here. Trial 0 keeps the passed sides; later trials must vary
    across trials and worlds and reproduce bit-identically on a
    rerun. The rollout wiring (production sequence equals this
    draw) is pinned at tiny size in the carry test below.
    """
    worlds, trials = 8, 6
    rng_keys = jax.random.split(jax.random.PRNGKey(12345), worlds)
    food0 = np.tile(np.asarray([0, 1], dtype=np.int32), worlds // 2)

    def draw_sequence():
        seq = np.zeros((worlds, trials), dtype=np.int32)
        seq[:, 0] = food0
        for w in range(worlds):
            for t in range(1, trials):
                seq[w, t] = int(food_side_draw(rng_keys[w], t))
        return seq

    seq = draw_sequence()
    assert seq.shape == (worlds, trials) and seq.dtype == np.int32
    np.testing.assert_array_equal(seq[:, 0], food0)
    assert set(seq.flatten().tolist()) <= {0, 1}
    assert set(seq.flatten().tolist()) == {0, 1}
    assert not bool(np.all(seq == food0[:, None]))
    assert not bool(np.all(seq == seq[0]))
    np.testing.assert_array_equal(draw_sequence(), seq)


def _fresh_carry_rng(setup, brain, w):
    """Return the fresh init carry `rng` leaf for world `w` in `setup`."""
    carry_key = jax.random.split(setup["init_keys"][w], 2)[0]
    fresh = brain.initialize_carry(jax.random.split(carry_key, 2)[1], None)
    return np.asarray(fresh["rng"])


def test_listener_brain_carry_evolves_across_applies() -> None:
    """Brain-level sibling of the rollout carry tests: carry evolves per apply.

    Two chained jitted `GrowingBrain` applies from a fresh carry move
    the `rng` leaf at each step (mail 369 round 2). The genome is the
    cached `_fresh_genome` build the slow rollout setup also uses,
    so this sibling shares that one build instead of recompiling a
    rollout graph.
    """
    cfg = matter_brain_config(scalar_inputs=20, n_outputs=14, GROW_HIDDEN_MAX=8, GROW_INIT_CONNS=6)
    brain, genome = _fresh_genome(cfg, seed=3)
    obs = _matter_obs(20, seed=21)
    carry0 = brain.initialize_carry(jax.random.PRNGKey(0), None)
    apply_jit = jax.jit(lambda c: brain.apply(genome, c, obs))
    _act1, carry1 = apply_jit(carry0)
    _act2, carry2 = apply_jit(carry1)
    assert not np.array_equal(np.asarray(carry1["rng"]), np.asarray(carry0["rng"]))
    assert not np.array_equal(np.asarray(carry2["rng"]), np.asarray(carry1["rng"]))


def test_comm_rollout_listener_carry_counter_persists(chem_c: Chemistry) -> None:
    """Default tier: listener carry persists across trials (one compile).

    A single `trials=2, steps_per_trial=2` rollout on one world (the
    builder-minimum 14 by 8 by 14 grid; mail 386 round-3 row: 9.0 s,
    12 compiles, at 2 worlds) with the 1-field `_CounterListener`
    (`carry["n"] + 1` per apply): the final count is 4 only if the
    carry survives the trial reset (a per-trial reset would leave
    2). One world keeps the same `n == 4` proof; trials and steps
    are already the minimum that count applies across a reset. All
    9 outputs are pinned by `_assert_rollout_outputs` (mail 353),
    the food sequence pins the production draw wiring, and a rerun
    reproduces every output leaf for leaf. The `GrowingBrain`
    trials=1/trials=2 integration check at 2 worlds stays slow below.
    """
    setup = _counter_setup(chem_c, worlds=1)
    out = _run_comm(chem_c, setup, steps_per_trial=2, trials=2)
    assert "n" in out[8]
    np.testing.assert_array_equal(np.asarray(out[8]["n"]), np.asarray([4], dtype=np.int32))
    _assert_food_seq(setup, out)
    _assert_rollout_outputs(out, worlds=setup["worlds"], steps_per_trial=2, trials=2)
    _assert_rerun_equal(out, _run_comm(chem_c, setup, steps_per_trial=2, trials=2))


@pytest.mark.slow
def test_comm_rollout_listener_carry_persists_across_trials(chem_c: Chemistry) -> None:
    """Slow tier: listener carry persists across trials in the compiled rollout.

    Two rollout graphs on `GRID_MIN` (the builder minimum) through
    the cached `comm_helpers` wrapper: `trials=1` (`out1`) and
    `trials=2` (`out2`), each at 2 steps per trial, plus a rerun
    that reuses the compiled graph. Pins: the one-trial
    and two-trial carry `rng` leaves both differ from the fresh
    init carry seeded into the states, and the two-trial leaf
    differs from the one-trial leaf (4 applies vs 2 from the same
    init; a per-trial reset would leave both at 2 applies, mail
    372 item 1), for every world. The food sequence pins the
    production draw wiring (trial 0 keeps the passed sides,
    trial 1 equals `food_side_draw(rng_keys[w], 1)`), all 9 outputs
    are pinned by `_assert_rollout_outputs` (mail 353 restored
    asserts on `out2`), and a rerun reproduces every output
    leaf for leaf. Fast siblings:
    `test_comm_rollout_listener_carry_counter_persists` (default
    single-compile counter listener, `n == 4`),
    `test_listener_brain_carry_evolves_across_applies` (brain-level
    carry evolution) and `test_comm_rollout_food_side_sequence_seeded_and_varies`
    (draw sequence, no rollout).
    """
    setup = _comm_setup(chem_c, worlds=2)
    brain = setup["brain_listener"]
    out1 = _run_comm(chem_c, setup, steps_per_trial=2, trials=1)
    out2 = _run_comm(chem_c, setup, steps_per_trial=2, trials=2)
    final1, final2 = out1[8], out2[8]
    assert "rng" in final2 and np.asarray(final2["rng"]).shape == (2, 2)
    for w in range(setup["worlds"]):
        fresh = _fresh_carry_rng(setup, brain, w)
        assert not np.array_equal(np.asarray(final1["rng"][w]), fresh)
        assert not np.array_equal(np.asarray(final2["rng"][w]), fresh)
        assert not np.array_equal(np.asarray(final2["rng"][w]), np.asarray(final1["rng"][w]))
    _assert_food_seq(setup, out2)
    _assert_rollout_outputs(out2, worlds=setup["worlds"], steps_per_trial=2, trials=2)
    _assert_rerun_equal(out2, _run_comm(chem_c, setup, steps_per_trial=2, trials=2))


def _scout_obs(chem: Chemistry, side: str) -> BrainObs:
    """Return an obs with pure fruit RGB on one near/far half only.

    Near cells are `(3, 3, 3)` in `(forward, up, right)`; far cells
    are pooled `(3, 3, 3)` blocks. The chosen half gets exact fruit
    colour with a solid state channel; the rest gets air colour
    with a gas state channel, so any red-score comparison sees it.
    """
    spatial = np.zeros((54, 10), dtype=np.float32)
    air_rgb = np.asarray(chem.color[_mid(chem, "air")], dtype=np.float32) / 255.0
    spatial[:, 0:3] = air_rgb
    spatial[:, 3] = 1.0
    fruit_rgb = _fruit_rgb(chem)
    near = np.arange(27).reshape(3, 3, 3)
    far = np.arange(27).reshape(3, 3, 3)
    if side == "left":
        near_idx = near[:, :, 0].flatten()
        far_idx = 27 + far[:, :, 0].flatten()
    else:
        near_idx = near[:, :, 2].flatten()
        far_idx = 27 + far[:, :, 2].flatten()
    for idx in np.concatenate([near_idx, far_idx]):
        spatial[idx, 0:3] = fruit_rgb
        spatial[idx, 3] = 0.0
    return BrainObs(
        spatial=jnp.asarray(spatial),
        scalar=jnp.zeros((20,), dtype=jnp.float32),
        aim_features=jnp.zeros((10,), dtype=jnp.float32),
        reward_delta=jnp.zeros((), dtype=jnp.float32),
        born=jnp.zeros((), dtype=jnp.bool_),
    )


def test_scripted_scout_flip_negates_signal(chem: Chemistry) -> None:
    """Left fruit emits (+0.9, -0.9); flip negates both channels (mail 218.2).

    The scout stands in place, so movement logits stay at zero.
    """
    left = _scout_obs(chem, "left")
    right = _scout_obs(chem, "right")
    for scout, obs, want in (
        (ScriptedScout(), left, (0.9, -0.9)),
        (ScriptedScout(), right, (-0.9, 0.9)),
        (ScriptedScout(flip=True), left, (-0.9, 0.9)),
        (ScriptedScout(flip=True), right, (0.9, -0.9)),
    ):
        carry = scout.initialize_carry(jax.random.PRNGKey(0), None)
        action, _next = scout.apply(scout.default_params(), carry, obs)
        logits = np.asarray(action.logits)
        assert logits.shape == (14,)
        assert float(logits[6]) == pytest.approx(want[0], abs=1e-6)
        assert float(logits[13]) == pytest.approx(want[1], abs=1e-6)
        np.testing.assert_allclose(logits[0:6], 0.0, atol=1e-6)


def test_scripted_listener_reacts_to_heard_sign() -> None:
    """Opposite heard signs steer differently and both move forward."""
    listener = ScriptedListener()
    outs = []
    for heard in (0.5, -0.5):
        scalar = np.zeros((20,), dtype=np.float32)
        scalar[16] = heard
        obs = BrainObs(
            spatial=jnp.zeros((54, 10), dtype=jnp.float32),
            scalar=jnp.asarray(scalar),
            aim_features=jnp.zeros((10,), dtype=jnp.float32),
            reward_delta=jnp.zeros((), dtype=jnp.float32),
            born=jnp.zeros((), dtype=jnp.bool_),
        )
        carry = listener.initialize_carry(jax.random.PRNGKey(0), None)
        action, _next = listener.apply(listener.default_params(), carry, obs)
        logits = np.asarray(action.logits)
        assert logits.shape == (14,)
        assert float(logits[1]) > 0.3
        outs.append(logits)
    assert not np.array_equal(outs[0], outs[1])
